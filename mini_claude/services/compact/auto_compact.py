async def check_and_compact(
    *,
    last_input_token_count: int,
    effective_window: int,
    threshold: float = 0.85,
    compact_fn,  # async callable: the actual compact function
    on_trigger=None,  # optional callback: (message) -> None
) -> bool:
    """Return True if compact was triggered."""
    if last_input_token_count > effective_window * threshold:
        if on_trigger:
            on_trigger("Context window filling up, compacting conversation...")
        await compact_fn()
        return True
    return False
