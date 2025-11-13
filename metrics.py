from prometheus_client import Counter, Histogram, start_http_server

turn_round_trip_seconds = Histogram(
    "turn_round_trip_seconds",
    "User speech start -> first audio frame to caller (per turn)"
)

agent_response_turn_seconds = Histogram(
    "agent_response_turn_seconds",
    "STT final -> first TTS audio frame (per turn)"
)

# tune later for sub-second focus
agent_response_seconds = Histogram(
    "agent_response_seconds", "Time from agent prompt to first TTS enqueue"
)
round_trip_seconds = Histogram(
    "round_trip_seconds", "Approx user->STT->LLM->TTS round trip (surrogate for greeting)"
)
failed_call_setup_total = Counter(
    "failed_call_setup_total", "Count of call setup failures"
)

def start_metrics_server(port: int = 9108):
    # Exposes /metrics on http://0.0.0.0:9108/metrics
    start_http_server(port)
