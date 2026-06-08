from dataclasses import dataclass, field

@dataclass
class AppState:
    permission_mode: str = "default"
    plan_file_path: str | None = None
    confirmed_paths: set[str] = field(default_factory=set)
    session_id: str | None = None
    cwd: str | None = None
    model: str = ""
    max_cost_usd: float | None = None
    max_turns: int | None = None
    aborted: bool = False
    context_cleared: bool = False
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    last_input_token_count: int = 0
    current_turns: int = 0
    last_api_call_time: float = 0.0
