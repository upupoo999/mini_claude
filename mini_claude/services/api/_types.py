from dataclasses import dataclass
from typing import Callable

@dataclass
class StreamCallbacks:
    on_retry: Callable[..., None] | None = None      # (attempt, max_retries, reason)
    on_cost: Callable[..., None] | None = None        # (...)
    on_info: Callable[..., None] | None = None        # (msg)
    on_error: Callable[..., None] | None = None       # (msg)
    spinner_start: Callable[[str], None] | None = None
    spinner_stop: Callable[[], None] | None = None