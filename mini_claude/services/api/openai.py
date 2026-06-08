"""OpenAI-compatible streaming API client — extracted from Agent._call_openai_stream."""
from __future__ import annotations

from typing import Any, Callable

from ._types import StreamCallbacks
from .with_retry import with_retry


async def call_openai_stream(
    *,
    client: Any,
    model: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    thinking_mode: str = "disabled",
    on_text: Callable[[str], None] | None = None,
    callbacks: StreamCallbacks | None = None,
) -> dict[str, Any]:
    """Stream an OpenAI-compatible API call.

    Returns a dict with 'choices' (message + tool_calls + reasoning_content),
    'usage', and 'finish_reason' — matching the OpenAI chat completion shape.
    """
    cb = callbacks or StreamCallbacks()

    async def _do() -> dict[str, Any]:
        create_params: dict[str, Any] = {
            "model": model,
            "tools": tools,
            "messages": messages,
            "stream": True,
            "stream_options": {"include_usage": True},
        }

        # Inject thinking/reasoning parameter for supported models
        if thinking_mode != "disabled":
            m = model.lower()
            if "deepseek" in m:
                create_params["reasoning_effort"] = "medium"
            elif any(x in m for x in ("o1", "o3", "o4")):
                effort = "medium" if thinking_mode == "enabled" else "low"
                create_params["reasoning_effort"] = effort
                create_params.pop("stream_options", None)  # o-series: include_usage unsupported

        stream = await client.chat.completions.create(**create_params)

        content = ""
        reasoning_content = ""
        first_text = True
        tool_calls: dict[int, dict[str, Any]] = {}
        finish_reason = ""
        usage: dict[str, int] | None = None

        async for chunk in stream:
            if chunk.usage:
                usage = {
                    "prompt_tokens": chunk.usage.prompt_tokens,
                    "completion_tokens": chunk.usage.completion_tokens,
                }

            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta

            # Reasoning / thinking content (DeepSeek-R1, o1/o3, etc.)
            # Buffered silently; displayed as a collapsible placeholder after the turn.
            if delta and hasattr(delta, 'reasoning_content') and delta.reasoning_content:
                reasoning_content += delta.reasoning_content

            if delta and delta.content:
                if first_text:
                    if cb.spinner_stop:
                        cb.spinner_stop()
                    if on_text:
                        on_text("\n")
                    first_text = False
                if on_text:
                    on_text(delta.content)
                content += delta.content

            if delta and delta.tool_calls:
                for tc in delta.tool_calls:
                    existing = tool_calls.get(tc.index)
                    if existing:
                        if tc.function and tc.function.arguments:
                            existing["arguments"] += tc.function.arguments
                    else:
                        tool_calls[tc.index] = {
                            "id": tc.id or "",
                            "name": (tc.function.name if tc.function else "") or "",
                            "arguments": (tc.function.arguments if tc.function else "") or "",
                        }

            if chunk.choices[0].finish_reason:
                finish_reason = chunk.choices[0].finish_reason

        assembled = None
        if tool_calls:
            assembled = [
                {
                    "id": tc["id"],
                    "type": "function",
                    "function": {"name": tc["name"], "arguments": tc["arguments"]},
                }
                for _, tc in sorted(tool_calls.items())
            ]

        message: dict[str, Any] = {
            "role": "assistant",
            "content": content or None,
        }
        if reasoning_content:
            message["reasoning_content"] = reasoning_content
        if assembled:
            message["tool_calls"] = assembled

        return {
            "choices": [{
                "message": message,
                "finish_reason": finish_reason or "stop",
            }],
            "usage": usage or {"prompt_tokens": 0, "completion_tokens": 0},
        }

    return await with_retry(_do, on_retry=cb.on_retry)
