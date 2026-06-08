"""Conversation compaction — 4-layer compression pipeline + large result persistence.

Extracted from Agent class. All functions are parameterized — no self.xxx references.
"""
from __future__ import annotations

import time as _time
from pathlib import Path
from typing import Any

# ─── Constants ──────────────────────────────────────────────────

SNIPPABLE_TOOLS = {"read_file", "grep_search", "list_files", "run_shell"}
SNIP_PLACEHOLDER = "[Content snipped - re-read if needed]"
SNIP_THRESHOLD = 0.60
MICROCOMPACT_IDLE_S = 5 * 60  # 5 minutes
KEEP_RECENT_RESULTS = 3


# ─── Helper ─────────────────────────────────────────────────────


def _find_tool_use_by_id(messages: list[dict[str, Any]], tool_use_id: str) -> dict[str, Any] | None:
    """Walk Anthropic-format messages to find a tool_use block by id."""
    for msg in messages:
        if msg.get("role") != "assistant" or not isinstance(msg.get("content"), list):
            continue
        for block in msg["content"]:
            if isinstance(block, dict) and block.get("type") == "tool_use" and block.get("id") == tool_use_id:
                return {"name": block["name"], "input": block.get("input", {})}
    return None


# ─── Compression pipeline ───────────────────────────────────────


def run_compression_pipeline(
    *,
    messages: list[dict[str, Any]],
    use_openai: bool,
    last_input_token_count: int,
    effective_window: int,
    last_api_call_time: float,
) -> None:
    """Run budget → snip → microcompact tiers (in-place on messages)."""
    if use_openai:
        _budget_tool_results_openai(messages, last_input_token_count, effective_window)
        _snip_stale_results_openai(messages, last_input_token_count, effective_window)
        _microcompact_openai(messages, last_api_call_time)
    else:
        _budget_tool_results_anthropic(messages, last_input_token_count, effective_window)
        _snip_stale_results_anthropic(messages, last_input_token_count, effective_window)
        _microcompact_anthropic(messages, last_api_call_time)


# ─── Tier 1: Budget tool results ────────────────────────────────


def _budget_tool_results_anthropic(messages: list[dict[str, Any]], last_input_token_count: int, effective_window: int) -> None:
    utilization = last_input_token_count / effective_window if effective_window else 0
    if utilization < 0.5:
        return
    budget = 15000 if utilization > 0.7 else 30000
    for msg in messages:
        if msg.get("role") != "user" or not isinstance(msg.get("content"), list):
            continue
        for block in msg["content"]:
            if isinstance(block, dict) and block.get("type") == "tool_result" and isinstance(block.get("content"), str) and len(block["content"]) > budget:
                keep = (budget - 80) // 2
                block["content"] = block["content"][:keep] + f"\n\n[... budgeted: {len(block['content']) - keep * 2} chars truncated ...]\n\n" + block["content"][-keep:]


def _budget_tool_results_openai(messages: list[dict[str, Any]], last_input_token_count: int, effective_window: int) -> None:
    utilization = last_input_token_count / effective_window if effective_window else 0
    if utilization < 0.5:
        return
    budget = 15000 if utilization > 0.7 else 30000
    for msg in messages:
        if msg.get("role") == "tool" and isinstance(msg.get("content"), str) and len(msg["content"]) > budget:
            keep = (budget - 80) // 2
            msg["content"] = msg["content"][:keep] + f"\n\n[... budgeted: {len(msg['content']) - keep * 2} chars truncated ...]\n\n" + msg["content"][-keep:]


# ─── Tier 2: Snip stale results ─────────────────────────────────


def _snip_stale_results_anthropic(messages: list[dict[str, Any]], last_input_token_count: int, effective_window: int) -> None:
    utilization = last_input_token_count / effective_window if effective_window else 0
    if utilization < SNIP_THRESHOLD:
        return

    results: list[dict[str, Any]] = []
    for mi, msg in enumerate(messages):
        if msg.get("role") != "user" or not isinstance(msg.get("content"), list):
            continue
        for bi, block in enumerate(msg["content"]):
            if isinstance(block, dict) and block.get("type") == "tool_result" and isinstance(block.get("content"), str) and block["content"] != SNIP_PLACEHOLDER:
                tool_use_id = block.get("tool_use_id")
                tool_info = _find_tool_use_by_id(messages, tool_use_id)
                if tool_info and tool_info["name"] in SNIPPABLE_TOOLS:
                    results.append({"mi": mi, "bi": bi, "name": tool_info["name"], "file_path": tool_info.get("input", {}).get("file_path")})

    if len(results) <= KEEP_RECENT_RESULTS:
        return

    to_snip: set[int] = set()
    seen_files: dict[str, list[int]] = {}
    for i, r in enumerate(results):
        if r["name"] == "read_file" and r.get("file_path"):
            seen_files.setdefault(r["file_path"], []).append(i)

    for indices in seen_files.values():
        if len(indices) > 1:
            for j in indices[:-1]:
                to_snip.add(j)

    snip_before = len(results) - KEEP_RECENT_RESULTS
    for i in range(snip_before):
        to_snip.add(i)

    for idx in to_snip:
        r = results[idx]
        messages[r["mi"]]["content"][r["bi"]]["content"] = SNIP_PLACEHOLDER


def _snip_stale_results_openai(messages: list[dict[str, Any]], last_input_token_count: int, effective_window: int) -> None:
    utilization = last_input_token_count / effective_window if effective_window else 0
    if utilization < SNIP_THRESHOLD:
        return
    tool_msgs: list[int] = []
    for i, msg in enumerate(messages):
        if msg.get("role") == "tool" and isinstance(msg.get("content"), str) and msg["content"] != SNIP_PLACEHOLDER:
            tool_msgs.append(i)
    if len(tool_msgs) <= KEEP_RECENT_RESULTS:
        return
    snip_count = len(tool_msgs) - KEEP_RECENT_RESULTS
    for i in range(snip_count):
        messages[tool_msgs[i]]["content"] = SNIP_PLACEHOLDER


# ─── Tier 3: Microcompact ───────────────────────────────────────


def _microcompact_anthropic(messages: list[dict[str, Any]], last_api_call_time: float) -> None:
    if not last_api_call_time or (_time.time() - last_api_call_time) < MICROCOMPACT_IDLE_S:
        return
    all_results: list[tuple[int, int]] = []
    for mi, msg in enumerate(messages):
        if msg.get("role") != "user" or not isinstance(msg.get("content"), list):
            continue
        for bi, block in enumerate(msg["content"]):
            if isinstance(block, dict) and block.get("type") == "tool_result" and isinstance(block.get("content"), str) and block["content"] not in (SNIP_PLACEHOLDER, "[Old result cleared]"):
                all_results.append((mi, bi))
    clear_count = len(all_results) - KEEP_RECENT_RESULTS
    for i in range(max(0, clear_count)):
        mi, bi = all_results[i]
        messages[mi]["content"][bi]["content"] = "[Old result cleared]"


def _microcompact_openai(messages: list[dict[str, Any]], last_api_call_time: float) -> None:
    if not last_api_call_time or (_time.time() - last_api_call_time) < MICROCOMPACT_IDLE_S:
        return
    tool_msgs: list[int] = []
    for i, msg in enumerate(messages):
        if msg.get("role") == "tool" and isinstance(msg.get("content"), str) and msg["content"] not in (SNIP_PLACEHOLDER, "[Old result cleared]"):
            tool_msgs.append(i)
    clear_count = len(tool_msgs) - KEEP_RECENT_RESULTS
    for i in range(max(0, clear_count)):
        messages[tool_msgs[i]]["content"] = "[Old result cleared]"


# ─── Tier 4: Summary-based compaction ───────────────────────────


async def compact_anthropic(
    messages: list[dict[str, Any]],
    model: str,
    client: Any,
) -> list[dict[str, Any]]:
    """Summarize Anthropic-format conversation via API call. Returns new messages list."""
    if len(messages) < 4:
        return messages
    last_user_msg = messages[-1]
    summary_resp = await client.messages.create(
        model=model,
        max_tokens=2048,
        system="You are a conversation summarizer. Be concise but preserve important details.",
        messages=[
            *messages[:-1],
            {"role": "user", "content": "Summarize the conversation so far in a concise paragraph, preserving key decisions, file paths, and context needed to continue the work."},
        ],
    )
    summary_text = summary_resp.content[0].text if summary_resp.content and summary_resp.content[0].type == "text" else "No summary available."
    new_messages: list[dict[str, Any]] = [
        {"role": "user", "content": f"[Previous conversation summary]\n{summary_text}"},
        {"role": "assistant", "content": "Understood. I have the context from our previous conversation. How can I continue helping?"},
    ]
    if last_user_msg.get("role") == "user":
        new_messages.append(last_user_msg)
    return new_messages


async def compact_openai(
    messages: list[dict[str, Any]],
    model: str,
    client: Any,
) -> list[dict[str, Any]]:
    """Summarize OpenAI-format conversation via API call. Returns new messages list."""
    if len(messages) < 5:
        return messages
    system_msg = messages[0]
    last_user_msg = messages[-1]
    summary_resp = await client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "You are a conversation summarizer. Be concise but preserve important details."},
            *messages[1:-1],
            {"role": "user", "content": "Summarize the conversation so far in a concise paragraph, preserving key decisions, file paths, and context needed to continue the work."},
        ],
    )
    summary_text = summary_resp.choices[0].message.content or "No summary available."
    new_messages: list[dict[str, Any]] = [
        system_msg,
        {"role": "user", "content": f"[Previous conversation summary]\n{summary_text}"},
        {"role": "assistant", "content": "Understood. I have the context from our previous conversation. How can I continue helping?"},
    ]
    if last_user_msg.get("role") == "user":
        new_messages.append(last_user_msg)
    return new_messages


async def compact_conversation(
    *,
    messages: list[dict[str, Any]],
    use_openai: bool,
    model: str,
    summary_client: Any,
) -> list[dict[str, Any]]:
    """Dispatch summary compaction to the right backend. Returns new messages list."""
    if use_openai:
        return await compact_openai(messages, model, summary_client)
    else:
        return await compact_anthropic(messages, model, summary_client)


# ─── Large result persistence ───────────────────────────────────


def persist_large_result(tool_name: str, result: str) -> str:
    """If result exceeds 30 KB, write to disk and return a preview snippet.

    The model can use read_file to retrieve the full output later.
    """
    THRESHOLD = 30 * 1024  # 30 KB
    if len(result.encode()) <= THRESHOLD:
        return result
    d = Path.home() / ".mini-claude" / "tool-results"
    d.mkdir(parents=True, exist_ok=True)
    filename = f"{int(_time.time() * 1000)}-{tool_name}.txt"
    filepath = d / filename
    filepath.write_text(result, encoding="utf-8")

    lines = result.split("\n")
    preview = "\n".join(lines[:200])
    size_kb = len(result.encode()) / 1024

    return (
        f"[Result too large ({size_kb:.1f} KB, {len(lines)} lines). "
        f"Full output saved to {filepath}. "
        f"You can use read_file to see the full result.]\n\n"
        f"Preview (first 200 lines):\n{preview}"
    )
