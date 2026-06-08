"""Agent query loop — runs a single user turn with tool execution."""
from __future__ import annotations
import asyncio
import json
import time

from .ui import start_spinner, stop_spinner, print_cost, print_tool_call, print_tool_result, print_info, print_thinking_placeholder
from .hooks.tool_permission.handlers import check_permission

# ─── Anthropic backend ───────────────────────────────────────
async def _run_anthropic_turn(engine, user_message) -> None:
    engine._anthropic_messages.append({"role": "user", "content": user_message})
    engine._truncation_count = 0

    while True:
        if engine._aborted:
            break

        engine._run_compression_pipeline()
        engine._refresh_memory_section()

        start_spinner()

        # ── Streaming tool execution ──────────────────────────────
        early_executions: dict[str, asyncio.Task] = {}

        def _on_tool_block(block: dict):
            tool = engine._tool_registry.get(block["name"])
            if tool and tool.concurrency_safe:
                effective_mode = engine.permission_mode
                perm = check_permission(tool, block["input"], effective_mode, engine._plan_file_path)
                if perm["action"] == "allow":
                    task = asyncio.create_task(engine._execute_tool_call(block["name"], block["input"]))
                    early_executions[block["id"]] = task

        response = await engine._call_anthropic_stream(on_tool_block_complete=_on_tool_block)

        thinking = getattr(response, '_thinking_content', '')
        if thinking:
            engine._last_thinking = thinking

        stop_spinner()
        if thinking:
            print_thinking_placeholder(len(thinking))

        engine.last_api_call_time = time.time()
        engine.total_input_tokens += response.usage.input_tokens
        engine.total_output_tokens += response.usage.output_tokens
        engine.last_input_token_count = response.usage.input_tokens

        tool_uses = [b for b in response.content if b.type == "tool_use"]

        engine._anthropic_messages.append({
            "role": "assistant",
            "content": [engine._block_to_dict(b) for b in response.content],
        })

        if not tool_uses:
            stop_reason = getattr(response, 'stop_reason', '')
            if stop_reason == "max_tokens":
                engine._truncation_count = getattr(engine, '_truncation_count', 0) + 1
                if engine._truncation_count <= 3:
                    engine._anthropic_messages.append({
                        "role": "user",
                        "content": "Your response was cut off due to output length limits. Please continue from where you left off."
                    })
                    print_info("Output truncated, continuing...")
                    continue
            print_cost(engine.total_input_tokens, engine.total_output_tokens)
            break

        engine.current_turns += 1
        budget = engine._check_budget()
        if budget["exceeded"]:
            print_info(f"Budget exceeded: {budget['reason']}")
            break

        # Process tools: early-started ones just await result;
        # others go through permission check + execution.
        tool_results: list[dict] = []
        context_break = False
        for tu in tool_uses:
            if context_break or engine._aborted:
                break
            inp = dict(tu.input) if hasattr(tu.input, 'items') else tu.input
            print_tool_call(tu.name, inp)

            early_task = early_executions.get(tu.id)
            if early_task:
                try:
                    raw = await early_task
                except Exception as e:
                    raw = f"ToolError: {type(e).__name__}: {e}\n\nPlease adjust your approach."
                res = engine._persist_large_result(tu.name, raw)
                print_tool_result(tu.name, res)
                tool_results.append({"type": "tool_result", "tool_use_id": tu.id, "content": res})
                continue

            tool_def = engine._tool_registry.get(tu.name)
            if not tool_def:
                tool_results.append({"type": "tool_result", "tool_use_id": tu.id, "content": f"Unknown tool: {tu.name}"})
                continue
            perm = check_permission(tool_def, inp, engine.permission_mode, engine._plan_file_path)
            if perm["action"] == "deny":
                print_info(f"Denied: {perm.get('message', '')}")
                tool_results.append({"type": "tool_result", "tool_use_id": tu.id, "content": f"Action denied: {perm.get('message', '')}"})
                engine._aborted = True
                break
            if perm["action"] == "confirm" and perm.get("message") and perm["message"] not in engine._confirmed_paths:
                confirmed = await engine._confirm_dangerous(perm["message"])
                if not confirmed:
                    tool_results.append({"type": "tool_result", "tool_use_id": tu.id, "content": "User denied this action."})
                    engine._aborted = True
                    break
                engine._confirmed_paths.add(perm["message"])

            try:
                raw = await engine._execute_tool_call(tu.name, inp)
            except Exception as e:
                raw = f"ToolError: {type(e).__name__}: {e}\n\nPlease adjust your approach."
            res = engine._persist_large_result(tu.name, raw)
            print_tool_result(tu.name, res)

            if engine._context_cleared:
                engine._context_cleared = False
                engine._anthropic_messages.append({"role": "user", "content": res})
                context_break = True
                break
            tool_results.append({"type": "tool_result", "tool_use_id": tu.id, "content": res})

        # If turn was aborted mid-loop, fill denial for remaining unprocessed tool_uses
        if engine._aborted:
            processed_ids = {tr["tool_use_id"] for tr in tool_results}
            for tu in tool_uses:
                if tu.id not in processed_ids:
                    tool_results.append({"type": "tool_result", "tool_use_id": tu.id, "content": "Turn aborted: previous action was denied."})

        if not context_break and tool_results:
            engine._anthropic_messages.append({"role": "user", "content": tool_results})
        engine._context_cleared = False

        await engine._check_and_compact()


# ─── OpenAI-compatible backend ───────────────────────────────

async def _run_openai_turn(engine, user_message: str) -> None:
    engine._openai_messages.append({"role": "user", "content": user_message})
    engine._truncation_count = 0

    while True:
        if engine._aborted:
            break

        engine._run_compression_pipeline()

        start_spinner()

        response = await engine._call_openai_stream()

        # Capture reasoning_content before stripping from message
        reasoning = (response.get("choices", [{}])[0]
                     .get("message", {}).get("reasoning_content", ""))
        if reasoning:
            engine._last_thinking = reasoning

        stop_spinner()
        if reasoning:
            print_thinking_placeholder(len(reasoning))

        engine.last_api_call_time = time.time()

        if response.get("usage"):
            engine.total_input_tokens += response["usage"]["prompt_tokens"]
            engine.total_output_tokens += response["usage"]["completion_tokens"]
            engine.last_input_token_count = response["usage"]["prompt_tokens"]

        choice = response.get("choices", [{}])[0] if response.get("choices") else {}
        message = choice.get("message", {})
        # Some OpenAI-compatible providers require 'content' even when tool_calls present
        if "content" not in message:
            message["content"] = None
        # Strip reasoning_content — already shown during streaming, don't store it
        message.pop("reasoning_content", None)

        engine._openai_messages.append(message)

        tool_calls = message.get("tool_calls")
        if not tool_calls:
            finish_reason = choice.get("finish_reason", "")
            if finish_reason == "length":
                engine._truncation_count = getattr(engine, '_truncation_count', 0) + 1
                if engine._truncation_count <= 3:
                    engine._openai_messages.append({
                        "role": "user",
                        "content": "Your response was cut off due to output length limits. Please continue from where you left off."
                    })
                    print_info("Output truncated, continuing...")
                    continue
            print_cost(engine.total_input_tokens, engine.total_output_tokens)
            break

        engine.current_turns += 1
        budget = engine._check_budget()
        if budget["exceeded"]:
            print_info(f"Budget exceeded: {budget['reason']}")
            break

        # Phase 1: Parse & permission-check (serial)
        oai_checked: list[dict] = []
        for tc in tool_calls:
            if engine._aborted:
                break
            if tc.get("type") != "function":
                continue
            fn_name = tc["function"]["name"]
            try:
                inp = json.loads(tc["function"]["arguments"])
            except Exception:
                inp = {}

            print_tool_call(fn_name, inp)

            tool_def = engine._tool_registry.get(fn_name)
            if not tool_def:
                oai_checked.append({"tc": tc, "fn": fn_name, "inp": inp, "allowed": False, "result": f"Unknown tool: {fn_name}"})
                continue
            perm = check_permission(tool_def, inp, engine.permission_mode, engine._plan_file_path)
            if perm["action"] == "deny":
                print_info(f"Denied: {perm.get('message', '')}")
                oai_checked.append({"tc": tc, "fn": fn_name, "inp": inp, "allowed": False, "result": f"Action denied: {perm.get('message', '')}"})
                engine._aborted = True
                break
            if perm["action"] == "confirm" and perm.get("message") and perm["message"] not in engine._confirmed_paths:
                confirmed = await engine._confirm_dangerous(perm["message"])
                if not confirmed:
                    oai_checked.append({"tc": tc, "fn": fn_name, "inp": inp, "allowed": False, "result": "User denied this action."})
                    engine._aborted = True
                    break
                engine._confirmed_paths.add(perm["message"])
            oai_checked.append({"tc": tc, "fn": fn_name, "inp": inp, "allowed": True})

        # Phase 2: Group & execute (parallel for consecutive safe tools)
        oai_batches: list[dict] = []
        for ct in oai_checked:
            td = engine._tool_registry.get(ct["fn"])
            safe = ct["allowed"] and td is not None and td.concurrency_safe
            if safe and oai_batches and oai_batches[-1]["concurrent"]:
                oai_batches[-1]["items"].append(ct)
            else:
                oai_batches.append({"concurrent": safe, "items": [ct]})

        oai_context_break = False
        for batch in oai_batches:
            if oai_context_break:
                break

            if batch["concurrent"]:
                async def _run_oai_safe(ct_item: dict) -> tuple[dict, str]:
                    try:
                        raw = await engine._execute_tool_call(ct_item["fn"], ct_item["inp"])
                    except Exception as e:
                        raw = f"ToolError: {type(e).__name__}: {e}\n\nPlease adjust your approach."
                    res = engine._persist_large_result(ct_item["fn"], raw)
                    print_tool_result(ct_item["fn"], res)
                    return ct_item, res

                results = await asyncio.gather(*[_run_oai_safe(ct) for ct in batch["items"]])
                for ct_item, res in results:
                    engine._openai_messages.append({"role": "tool", "tool_call_id": ct_item["tc"]["id"], "content": res})
            else:
                for ct in batch["items"]:
                    if not ct["allowed"]:
                        engine._openai_messages.append({"role": "tool", "tool_call_id": ct["tc"]["id"], "content": ct["result"]})
                        continue
                    if engine._aborted:
                        engine._openai_messages.append({"role": "tool", "tool_call_id": ct["tc"]["id"], "content": "Turn aborted before execution."})
                        continue
                    try:
                        raw = await engine._execute_tool_call(ct["fn"], ct["inp"])
                    except Exception as e:
                        raw = f"ToolError: {type(e).__name__}: {e}\n\nPlease adjust your approach."
                    res = engine._persist_large_result(ct["fn"], raw)
                    print_tool_result(ct["fn"], res)

                    if engine._context_cleared:
                        engine._context_cleared = False
                        engine._openai_messages.append({"role": "user", "content": res})
                        oai_context_break = True
                        break
                    engine._openai_messages.append({"role": "tool", "tool_call_id": ct["tc"]["id"], "content": res})

        # If turn was aborted, fill denial for remaining unprocessed tool_calls
        if engine._aborted:
            processed_ids = {ct["tc"]["id"] for ct in oai_checked}
            for tc in tool_calls:
                if tc.get("type") != "function":
                    continue
                if tc["id"] not in processed_ids:
                    engine._openai_messages.append({"role": "tool", "tool_call_id": tc["id"], "content": "Turn aborted: previous action was denied."})

        engine._context_cleared = False

        await engine._check_and_compact()
