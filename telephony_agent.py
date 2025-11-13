import asyncio
import logging
import json
import os
import re
import inspect
from collections import deque
import time as _time
from dotenv import load_dotenv
from livekit.agents import (
    Agent,
    AgentSession,
    JobContext,
    WorkerOptions,
    RoomInputOptions,
    cli,
    function_tool
)
from livekit.plugins import deepgram, openai, cartesia, silero
from metrics import (start_metrics_server, agent_response_seconds, round_trip_seconds, failed_call_setup_total,
    turn_round_trip_seconds, agent_response_turn_seconds)

from typing import Optional, Any, cast

load_dotenv()
logger = logging.getLogger("telephony-agent")

# Function tools to enhance your agent's capabilities
@function_tool
async def get_current_time() -> str:
    """Get the current time."""
    from datetime import datetime
    return f"The current time is {datetime.now().strftime('%I:%M %p')}"

# --- simple scorer ---
def _score(query: str, patterns: list[str]) -> int:
    q = query.lower()
    return sum(1 for p in patterns if re.search(rf"\b{re.escape(p.lower())}\b", q))

@function_tool
async def kb_lookup(user_text: str) -> Optional[str]:
    """
    Look up a short answer from a mini knowledge base.
    Returns an answer string or None if not found.
    """
    kb_path = os.path.join(os.path.dirname(__file__), "kb.json")
    with open(kb_path, "r", encoding="utf-8") as f:
        items = json.load(f)

    best = None
    best_score = 0
    for it in items:
        s = _score(user_text, it.get("q", []))
        if s > best_score:
            best = it
            best_score = s

    return best["a"] if best_score > 0 and best else None


async def entrypoint(ctx: JobContext):
    """Main entry point for the telephony voice agent."""
    await ctx.connect()
    
    # Wait for participant (caller) to join
    try:
        participant = await ctx.wait_for_participant()
        logger.info(f"Phone call connected from participant: {participant.identity}")

        # --- Rejoin window: if participant disconnects, wait up to 30s for rejoin ---
        REJOIN_WINDOW_SEC = 30
        async def _watch_rejoin():
            try:
                # If your SDK exposes participant events, hook them; else poll room
                last_seen = asyncio.get_event_loop().time()

                while True:
                    await asyncio.sleep(1.0)
                    # participant might be replaced on rejoin; check room participants
                    active = False
                    try:
                        # room.participants might be a dict-like; guard defensively
                        parts = getattr(ctx.room, "participants", None)
                        if parts:
                            # participants could be dict {sid: Participant} or list
                            if isinstance(parts, dict):
                                active = any(p.is_connected for p in parts.values() if getattr(p, "identity", None) == participant.identity)
                            else:
                                active = any(getattr(p, "is_connected", False) and getattr(p, "identity", None) == participant.identity for p in parts)
                    except Exception:
                        pass

                    if active:
                        last_seen = asyncio.get_event_loop().time()
                        continue

                    # not active - check window
                    if (asyncio.get_event_loop().time() - last_seen) > REJOIN_WINDOW_SEC:
                        logger.info("[resilience] rejoin window elapsed; ending session")
                        # gracefully stop agent session; outer app will exit cleanly
                        await session.interrupt(force=True)
                        await asyncio.sleep(0)  # yield
                        break
            except Exception as e:
                logger.warning(f"[resilience] watcher error: {e}")
        # Run watcher in background (don’t await)
        asyncio.create_task(_watch_rejoin())

    except Exception:
        failed_call_setup_total.inc()
        raise
    
    # Initialize the conversational agent
    agent = Agent(
        instructions="""
        You are a friendly phone assistant. Keep answers under 2 sentences.
        If the user asks about policies, pricing, hours, cancellation, or similar,
        FIRST call the kb_lookup tool with their latest utterance. If kb_lookup
        returns an answer, speak it naturally. If kb_lookup returns None, answer yourself.

        Objection handling:
        - If user says variations of “not interested”, “too expensive”, “call later”:
        - Acknowledge briefly, offer one value point, and ask a yes/no follow-up.
        - Example: “Totally fair. Many teams use us to cut wait times by 40%.
            Would you like a 2-minute demo, yes or no?”
        If user asks for a human, say you’ll transfer and end with a handoff sentence.
        """,
        tools=[get_current_time, kb_lookup],
    )

    
    # Configure the voice processing pipeline optimized for telephony
    session = AgentSession(
        # Voice Activity Detection
        vad=silero.VAD.load(),
        
        # Speech-to-Text - Deepgram Nova-3
        stt=deepgram.STT(
            model="nova-3",  # Latest model
            language="en-US",
            interim_results=True,
            punctuate=True,
            smart_format=True,
            filler_words=True,
            # faster endpointer so the agent stops ASAP when caller speaks
            endpointing_ms=10,
            # Optional: force utterance segmentation to avoid overlong user turns
            # vad_events=True,          # emit clear speech-start/stop events
            sample_rate=16000
        ),
        
        # Large Language Model - GPT-4o-mini
        llm=openai.LLM(
            model="gpt-4o-mini",
            temperature=0.7
        ),
        
        # # Text-to-Speech - Cartesia Sonic-2
        # tts=cartesia.TTS(
        #     model="sonic-2",
        #     voice="a0e99841-438c-4a64-b679-ae501e7d6091",  # Professional female voice
        #     language="en",
        #     speed=1.05,
        #     sample_rate=24000
        # )
        tts=openai.TTS(
            # Try the newer mini-tts first; if plugin doesn’t support it, use "tts-1".
            model="gpt-4o-mini-tts",   # fallback: "tts-1"
            voice="alloy",             # common default voice
        ),
    )
    
    # Start the agent session
    await session.start(
        agent=agent,
        room=ctx.room,
        room_input_options=RoomInputOptions(close_on_disconnect=False)
    )

    # ---- Per-turn latency tracker (safe/guarded) ----
    TURN_TIMEOUT_SEC = 30.0

    class _TurnTracker:
        def __init__(self):
            self.active = None  # dict: {"t_start", "t_stt_final", "done"}
            self.history = deque(maxlen=100)

        def start_if_needed(self):
            now = _time.perf_counter()
            if not self.active or self.active.get("done"):
                self.active = {"t_start": now, "t_stt_final": None, "done": False}
            else:
                # refresh if stale
                t0 = self.active.get("t_start", now)
                if (now - t0) > TURN_TIMEOUT_SEC:
                    self.active = {"t_start": now, "t_stt_final": None, "done": False}

        def mark_stt_final(self):
            if self.active and not self.active.get("done"):
                self.active["t_stt_final"] = _time.perf_counter()

        def finish_on_first_tts_frame(self):
            now = _time.perf_counter()
            if not self.active or self.active.get("done"):
                return
            t0 = self.active.get("t_start")
            if t0:
                turn_round_trip_seconds.observe(now - t0)
            t_f = self.active.get("t_stt_final")
            if t_f:
                agent_response_turn_seconds.observe(now - t_f)
            self.active["done"] = True
            self.history.append(self.active)

    _turn = _TurnTracker()

    # (A) STT hook: start turn on first interim, mark final on final transcript
    def _hook_stt(ev):
        try:
            txt = getattr(ev, "text", "")
            if isinstance(txt, str) and txt.strip():
                _turn.start_if_needed()
            is_final = bool(getattr(ev, "is_final", False) or getattr(ev, "final", False))
            if is_final:
                _turn.mark_stt_final()
        except Exception as e:
            logger.warning(f"[metrics] STT hook error: {e}")

    # Attach to STT using the available method
    try:
        stt_obj: Any = getattr(session, "stt", None)
        if stt_obj is not None and hasattr(stt_obj, "on"):
            # We intentionally cast to Any because plugin typings mark event surface as Unknown.
            cast(Any, stt_obj).on(_hook_stt)  # pyright: ignore[reportGeneralTypeIssues, reportUnknownMemberType, reportArgumentType]
            logger.info("[metrics] STT latency hook attached via on")
        else:
            logger.info("[metrics] STT latency hook not available in this SDK")
    except Exception as e:
        logger.warning(f"[metrics] STT attach error: {e}")

    # (B) TTS hook: finish a turn on first audio frame
    def _hook_tts(ev):
        try:
            # We don't rely on exact event types; any audio-like payload counts as first frame.
            has_audio = (
                hasattr(ev, "audio") or hasattr(ev, "frame") or hasattr(ev, "pcm") or hasattr(ev, "samples")
            )
            if has_audio:
                _turn.finish_on_first_tts_frame()
        except Exception as e:
            logger.warning(f"[metrics] TTS hook error: {e}")

    # Attach to TTS stream if exposed
    try:
        tts_obj: Any = getattr(session, "tts", None)
        if tts_obj is not None and hasattr(tts_obj, "on"):
            cast(Any, tts_obj).on(_hook_tts)  # pyright: ignore[reportGeneralTypeIssues, reportUnknownMemberType, reportArgumentType]
            logger.info("[metrics] TTS latency hook attached via on")
        else:
            logger.info("[metrics] TTS latency hook not available in this SDK")
    except Exception as e:
        logger.warning(f"[metrics] TTS attach error: {e}")

    
    # --- BARGE-IN: hard-cancel when any user speech arrives (interim token) ---
    try:
        async def _on_stt_event(ev):
            # ev usually has type/name; we guard for compatibility
            try:
                # if it's an interim/final transcript from the caller, cancel immediately
                is_text = hasattr(ev, "text") and isinstance(getattr(ev, "text"), str)
                is_nonempty = is_text and ev.text.strip() != ""
                if is_nonempty:
                    await session.interrupt(force=True)
            except Exception as e:
                logger.warning(f"[barge] stt hook error: {e}")
    except Exception as e:
        logger.warning(f"[barge] failed to attach STT hook: {e}")


    greet_start = _time.perf_counter()
    
    # Generate personalized greeting based on time of day
    import datetime
    hour = datetime.datetime.now().hour
    if hour < 12:
        time_greeting = "Good morning"
    elif hour < 18:
        time_greeting = "Good afternoon"
    else:
        time_greeting = "Good evening"
    
    # Measure "agent response" = from request to when we enqueue TTS
    resp_t0 = _time.perf_counter()
    await session.generate_reply(
        instructions=f"""Say '{time_greeting}! Thank you for calling. Whats happening?'
        Speak warmly and professionally at a moderate pace."""
    )
    agent_response_seconds.observe(_time.perf_counter() - resp_t0)

    # For round-trip greeting (approx): from greet_start -> after enqueue
    round_trip_seconds.observe(_time.perf_counter() - greet_start)

if __name__ == "__main__":
    # Configure logging for better debugging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )

    start_metrics_server(9108)
    
    # Run the agent with the name that matches your dispatch rule
    cli.run_app(WorkerOptions(
        entrypoint_fnc=entrypoint,
        agent_name="telephony_agent"  # This must match your dispatch rule
    ))