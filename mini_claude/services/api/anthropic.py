"""Anthropic streaming API client — extracted from Agent._call_anthropic_stream."""
from __future__ import annotations

import json as _json
from typing import Any, Callable

from ._types import StreamCallbacks
from .with_retry import with_retry
from ...context import get_max_output_tokens as _get_max_output_tokens


async def call_anthropic_stream(
    *,
    client: Any,
    model: str,
    messages: list[dict[str, Any]],
    system_prompt: str,
    tools: list[dict[str, Any]],
    thinking_mode: str = "disabled",
    on_tool_block_complete: Callable[[dict], None] | None = None,
    on_text: Callable[[str], None] | None = None,
    callbacks: StreamCallbacks | None = None,
) -> Any:
    """Stream an Anthropic API call.

    When a tool_use content block finishes during streaming,
    on_tool_block_complete fires immediately so the caller can start
    execution before the full response arrives (streaming tool execution
    -- mirrors Claude Code's content_block_stop approach).
    """
    cb = callbacks or StreamCallbacks()

    async def _do() -> Any:
        max_output = _get_max_output_tokens(model)
        create_params: dict[str, Any] = {
            "model": model,
            "max_tokens": max_output if thinking_mode != "disabled" else 16384,
            "system": system_prompt,
            "tools": tools,
            "messages": messages,
        }

        if thinking_mode in ("adaptive", "enabled"):
            create_params["thinking"] = {
                "type": "enabled",
                "budget_tokens": max_output - 1,
            }

        first_text = True
        tool_blocks_by_index: dict[int, dict[str, Any]] = {}
        thinking_content = ""

        async with client.messages.stream(**create_params) as stream:
            async for event in stream:
                if not hasattr(event, 'type'):
                    continue

                if event.type == "content_block_start":
                    cb_obj = getattr(event, 'content_block', None)
                    if cb_obj and getattr(cb_obj, 'type', None) == "tool_use":
                        tool_blocks_by_index[event.index] = {
                            "id": cb_obj.id,
                            "name": cb_obj.name,
                            "input_json": "",
                        }

                elif event.type == "content_block_delta":
                    delta = event.delta
                    if hasattr(delta, 'text'):
                        if first_text:
                            if cb.spinner_stop:
                                cb.spinner_stop()
                            if on_text:
                                on_text("\n")
                            first_text = False
                        if on_text:
                            on_text(delta.text)
                    elif hasattr(delta, 'thinking'):
                        thinking_content += delta.thinking
                    elif hasattr(delta, 'partial_json'):
                        tb = tool_blocks_by_index.get(event.index)
                        if tb:
                            tb["input_json"] += delta.partial_json

                elif event.type == "content_block_stop":
                    tb = tool_blocks_by_index.pop(event.index, None)
                    if tb and on_tool_block_complete:
                        try:
                            parsed = _json.loads(tb["input_json"] or "{}")
                        except Exception:
                            parsed = {}
                        on_tool_block_complete({
                            "type": "tool_use",
                            "id": tb["id"],
                            "name": tb["name"],
                            "input": parsed,
                        })

            final_message = await stream.get_final_message()

        # Filter out thinking blocks from stored message
        final_message.content = [
            b for b in final_message.content if b.type != "thinking"
        ]
        # Attach collected thinking text for collapsible display
        if thinking_content:
            final_message._thinking_content = thinking_content
        return final_message

    return await with_retry(_do, on_retry=cb.on_retry)
