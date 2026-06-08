"""QueryEngine — session engine that owns message history, token/cost tracking,
dual-backend streaming, plan mode, compression, and session persistence.

This replaces the old Agent class entirely. The engine is created by
entrypoints/init.py and driven by query.py's turn functions."""

from __future__ import annotations

import asyncio
import time
import uuid
from pathlib import Path
from typing import Callable, Awaitable

from .bootstrap.state import AppState

from .tools import (
    execute_tool,
)
from .ui import (
    print_assistant_text,
    print_confirmation,
    print_divider,
    print_retry,
    print_info,
    start_spinner,
    stop_spinner,
)
from .services.session.store import save_session_data
from .context import build_system_prompt
from .memdir import build_memory_prompt_section
from .services.mcp import McpManager
from .services.cost import compute_cost_usd, check_budget
from .services.plan import PlanManager
from .services.context import ContextManager

from .context import (
    model_supports_thinking as _model_supports_thinking,
    model_supports_adaptive_thinking as _model_supports_adaptive_thinking,
)


# ─── Convert tools to OpenAI format ─────────────────────────


def _to_openai_tools(tools: list[dict]) -> list[dict]:
    return [
        {
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t["description"],
                "parameters": t["input_schema"],
            },
        }
        for t in tools
    ]


class QueryEngine:
    def __init__(
        self,
        *,
        permission_mode: str = "default",
        model: str = "claude-opus-4-6",
        anthropic_client=None,
        openai_client=None,
        thinking: bool = False,
        max_cost_usd: float | None = None,
        max_turns: int | None = None,
        confirm_fn: Callable[[str], Awaitable[bool]] | None = None,
        state: AppState | None = None,
    ):
        self.thinking = thinking
        self.model = model
        self.use_openai = openai_client is not None

        from .tools import create_default_tool_registry
        self._tool_registry = create_default_tool_registry()
        self.tools = self._tool_registry.to_api_format()
        self.max_cost_usd = max_cost_usd
        self.max_turns = max_turns
        self.confirm_fn = confirm_fn


        self.session_id = uuid.uuid4().hex[:8]
        self.session_start_time = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.localtime())
        self._turns_since_save = 0
        self._session_dirty = False

        self._state = state or AppState(permission_mode=permission_mode)
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.last_input_token_count = 0
        self.current_turns = 0
        self.last_api_call_time = 0.0
        self._current_task: asyncio.Task | None = None

        # Clients (pre-created by entrypoints/init.py)
        self._anthropic_client = anthropic_client
        self._openai_client = openai_client

        # Plan mode — delegated to PlanManager
        self._plan = PlanManager(self.session_id, self._state)
        # Thinking mode
        self._thinking_mode = self._resolve_thinking_mode()

        # Thinking / reasoning content from last turn (collapsible display)
        self._last_thinking: str = ""

        # Read-before-edit: track file read timestamps (absolutePath -> mtime)
        self._read_file_state: dict[str, float] = {}

        # MCP integration
        self._mcp_manager = McpManager()
        self._mcp_initialized = False

        # Context management — model-aware window + 4-layer compression
        self._ctx_mgr = ContextManager(model)
        self._ctx_mgr.init_compressor(openai_client is not None)

        # Separate message histories
        self._anthropic_messages: list[dict] = []
        self._openai_messages: list[dict] = []

        # Build system prompt
        self._memory_section = build_memory_prompt_section()
        self._base_system_prompt = build_system_prompt()
        if self.permission_mode == "plan":
            _, addition = self._plan.enter()
            self._system_prompt = self._base_system_prompt + addition
        else:
            self._system_prompt = self._base_system_prompt

        if self.use_openai:
            self._openai_messages.append({"role": "system", "content": self._system_prompt})

    def _refresh_memory_section(self) -> None:
        """Re-read MEMORY.md and update the system prompt if changed."""
        new_section = build_memory_prompt_section()
        if new_section == self._memory_section:
            return
        self._system_prompt = self._system_prompt.replace(
            self._memory_section, new_section)
        self._memory_section = new_section
        if self._openai_messages and self._openai_messages[0].get("role") == "system":
            self._openai_messages[0]["content"] = self._system_prompt

    def _resolve_thinking_mode(self) -> str:
        # Auto-enable for models where reasoning is inherent (DeepSeek-R1, o1/o3/o4).
        # These models always produce reasoning_content regardless of parameters.
        m = self.model.lower()
        if any(x in m for x in ("deepseek-r1", "deepseek-reasoner", "o1", "o3", "o4")):
            return "enabled"
        if not self.thinking:
            return "disabled"
        if not _model_supports_thinking(self.model):
            return "disabled"
        if _model_supports_adaptive_thinking(self.model):
            return "adaptive"
        return "enabled"

    @property
    def is_running(self) -> bool:
        return not self._aborted

    # ─── Lifecycle ───────────────────────────────────────────

    def abort(self) -> None:
        self._aborted = True
        stop_spinner()
        if self._current_task and not self._current_task.done():
            self._current_task.cancel()

    def set_confirm_fn(self, fn: Callable[[str], Awaitable[bool]]) -> None:
        self.confirm_fn = fn

    def set_plan_approval_fn(self, fn: Callable[[str], Awaitable[dict]]) -> None:
        self._plan.set_approval_fn(fn)

    # ─── Plan mode toggle ────────────────────────────────────

    def toggle_plan_mode(self) -> str:
        new_mode, new_prompt, plan_path = self._plan.toggle(self._base_system_prompt)
        self._system_prompt = new_prompt
        if self.use_openai and self._openai_messages:
            self._openai_messages[0]["content"] = new_prompt
        if plan_path:
            self._tool_registry.activate("exit_plan_mode")
            self.tools = self._tool_registry.to_api_format()
            print_info(f"Entered plan mode. Plan file: {plan_path}")
        else:
            self._tool_registry.deactivate("exit_plan_mode")
            self.tools = self._tool_registry.to_api_format()
            print_info(f"Exited plan mode -> {new_mode} mode")
        return new_mode

    # ─── Main entry point ────────────────────────────────────

    async def initialize_mcp(self) -> None:
        """Connect to configured MCP servers and register their tools.
        Safe to call multiple times — subsequent calls are no-ops."""
        if self._mcp_initialized:
            return
        self._mcp_initialized = True
        try:
            await self._mcp_manager.load_and_connect()
            mcp_defs = self._mcp_manager.get_tool_definitions()
            if mcp_defs:
                self._mcp_manager.register_to(self._tool_registry)
                self.tools = self.tools + mcp_defs
        except Exception as e:
            print(f"[mcp] Init failed: {e}", flush=True)

    async def chat(self, user_message: str, *, skill_injection: str = "") -> None:
        # Skill injection: prepend skill prompt to system prompt for this turn.
        # Unlike putting it in user_message, the model treats system-prompt
        # content as instructions to follow, not as reference material to summarize.
        _saved_system = ""
        if skill_injection:
            _saved_system = self._system_prompt
            self._system_prompt = skill_injection + "\n\n" + self._system_prompt
            if self.use_openai and self._openai_messages:
                self._openai_messages[0]["content"] = self._system_prompt

        await self.initialize_mcp()

        self._aborted = False
        coro = self._chat_openai(user_message) if self.use_openai else self._chat_anthropic(user_message)
        self._current_task = asyncio.current_task()
        # Snapshot message counts for rollback on interrupt
        pre_anthro = len(self._anthropic_messages)
        pre_oai = len(self._openai_messages)
        try:
            await coro
        except asyncio.CancelledError:
            self._aborted = True
            # Rollback: remove all messages added during this incomplete turn
            self._anthropic_messages = self._anthropic_messages[:pre_anthro]
            self._openai_messages = self._openai_messages[:pre_oai]
        finally:
            self._current_task = None
            stop_spinner()
            # Restore system prompt if skill was injected this turn
            if _saved_system:
                self._system_prompt = _saved_system
                if self.use_openai and self._openai_messages:
                    self._openai_messages[0]["content"] = self._system_prompt

        print_divider()
        self._session_dirty = True
        self._turns_since_save += 1
        if self._turns_since_save >= 5:
            self._auto_save()
            self._turns_since_save = 0
            self._session_dirty = False

    # ─── Output helper ────────────────────────────────────────

    def _emit_text(self, text: str) -> None:
        print_assistant_text(text)

    # ─── REPL commands ────────────────────────────────────────

    def clear_history(self) -> None:
        self._anthropic_messages = []
        self._openai_messages = []
        if self.use_openai:
            self._openai_messages.append({"role": "system", "content": self._system_prompt})
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.last_input_token_count = 0
        print_info("Conversation cleared.")

    def show_cost(self) -> None:
        total = self._get_current_cost_usd()
        budget_info = f" / ${self.max_cost_usd} budget" if self.max_cost_usd else ""
        turn_info = f" | Turns: {self.current_turns}/{self.max_turns}" if self.max_turns else ""
        print_info(f"Tokens: {self.total_input_tokens} in / {self.total_output_tokens} out\n  Estimated cost: ${total:.4f}{budget_info}{turn_info}")

    def _get_current_cost_usd(self) -> float:
        return compute_cost_usd(self.total_input_tokens, self.total_output_tokens)

    def _check_budget(self) -> dict:
        return check_budget(
            input_tokens=self.total_input_tokens,
            output_tokens=self.total_output_tokens,
            current_turns=self.current_turns,
            max_cost_usd=self.max_cost_usd,
            max_turns=self.max_turns,
        )

    async def compact(self) -> None:
        await self._compact_conversation()

    # ─── Session ──────────────────────────────────────────────

    def restore_session(self, data: dict) -> None:
        if data.get("anthropicMessages"):
            self._anthropic_messages = data["anthropicMessages"]
        if data.get("openaiMessages"):
            self._openai_messages = data["openaiMessages"]

        # Rebuild system prompt with latest CLAUDE.md + skills
        self._memory_section = build_memory_prompt_section()
        self._base_system_prompt = build_system_prompt()
        if self.permission_mode == "plan":
            _, addition = self._plan.enter()
            self._system_prompt = self._base_system_prompt + addition
        else:
            self._system_prompt = self._base_system_prompt

        # Replace messages[0] with fresh system prompt
        if self._openai_messages:
            self._openai_messages[0] = {"role": "system", "content": self._system_prompt}

        print_info(f"Session restored ({self._get_message_count()} messages).")

    def _get_message_count(self) -> int:
        return len(self._openai_messages) if self.use_openai else len(self._anthropic_messages)

    def save_on_exit(self) -> None:
        """Force-save if there are unsaved turns since last checkpoint."""
        if self._session_dirty:
            self._auto_save()

    def _auto_save(self) -> None:
        try:
            save_session_data(self.session_id, {
                "metadata": {
                    "id": self.session_id,
                    "model": self.model,
                    "cwd": str(Path.cwd()),
                    "startTime": self.session_start_time,
                    "lastActivity": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.localtime()),
                    "messageCount": self._get_message_count(),
                    "totalTokensIn": self.total_input_tokens,
                    "totalTokensOut": self.total_output_tokens,
                    "costUSD": round(self._get_current_cost_usd(), 6),
                    "permissionMode": self.permission_mode,
                },
                "anthropicMessages": self._anthropic_messages if not self.use_openai else None,
                "openaiMessages": self._openai_messages if self.use_openai else None,
            })
        except Exception:
            pass

    # ─── Autocompact (delegated to ContextManager) ────────────

    async def _check_and_compact(self) -> None:
        if not self._ctx_mgr.should_compact(self.last_input_token_count):
            return
        print_info("Context window filling up, compacting conversation...")
        await self._compact_conversation()

    async def _compact_conversation(self) -> None:
        msgs = self._openai_messages if self.use_openai else self._anthropic_messages
        client = self._openai_client if self.use_openai else self._anthropic_client
        before_msgs = len(msgs)
        before_tokens = self._ctx_mgr.estimate(msgs)
        start_spinner("Compacting")
        new_msgs = await self._ctx_mgr.compact(msgs, client)
        stop_spinner()
        after_msgs = len(new_msgs)
        after_tokens = self._ctx_mgr.estimate(new_msgs)
        if self.use_openai:
            self._openai_messages = new_msgs
        else:
            self._anthropic_messages = new_msgs
        saved_pct = (1 - after_tokens / before_tokens) * 100 if before_tokens > 0 else 0
        print_info(
            f"Conversation compacted: {before_msgs}→{after_msgs} messages, "
            f"~{before_tokens}→~{after_tokens} tokens ({saved_pct:.0f}% reduced)"
        )
        self.last_input_token_count = 0

    def _run_compression_pipeline(self) -> None:
        msgs = self._openai_messages if self.use_openai else self._anthropic_messages
        self._ctx_mgr.run_compression_pipeline(
            msgs, self.last_input_token_count, self.last_api_call_time,
        )

    # ─── Large result persistence ─────────────────────────────────

    def _persist_large_result(self, tool_name: str, result: str) -> str:
        from .services.compact.compact import persist_large_result
        return persist_large_result(tool_name, result)

    # ─── Execute tool (handles agent/skill/plan mode internally) ─────

    async def _execute_tool_call(self, name: str, inp: dict) -> str:
        if name in ("enter_plan_mode", "exit_plan_mode"):
            return await self._execute_plan_mode_tool(name)
        if name == "skill":
            from .skills import execute_skill
            result = execute_skill(inp.get("skill_name", ""), inp.get("args", ""))
            if result:
                return f'[Skill "{inp["skill_name"]}" activated]\n\n{result["prompt"]}'
            return f"Unknown skill: {inp.get('skill_name', '')}"
        return await execute_tool(self._tool_registry, name, inp, self._read_file_state)

    # ─── Plan mode helpers (delegated to PlanManager) ──────────

    async def _execute_plan_mode_tool(self, name: str) -> str:
        result = await self._plan.execute_plan_tool(name, self._base_system_prompt)

        self._system_prompt = result["system_prompt"]
        self.permission_mode = result["permission_mode"]
        if self.use_openai and self._openai_messages:
            self._openai_messages[0]["content"] = result["system_prompt"]
        if result["clear_context"]:
            self._anthropic_messages, self._openai_messages = PlanManager.clear_history_keep_system(
                self._anthropic_messages, self._openai_messages,
                use_openai=self.use_openai, system_prompt=result["system_prompt"],
            )
            self._state.context_cleared = True
            self.last_input_token_count = 0
        plan_path = result.get("plan_file_path")
        if plan_path:
            self._tool_registry.activate("exit_plan_mode")
            self.tools = self._tool_registry.to_api_format()
            print_info(f"Entered plan mode (read-only). Plan file: {plan_path}")
        elif not self._plan.is_active:
            self._tool_registry.deactivate("exit_plan_mode")
            self.tools = self._tool_registry.to_api_format()
            print_info(f"Exited plan mode. Restored to {result['permission_mode']} mode.")
        return result["result_text"]

    # ─── Anthropic backend ───────────────────────────────────────

    async def _chat_anthropic(self, user_message: str) -> None:
        from .query import _run_anthropic_turn
        await _run_anthropic_turn(self, user_message)

    @staticmethod
    def _block_to_dict(block) -> dict:
        if block.type == "text":
            return {"type": "text", "text": block.text}
        if block.type == "tool_use":
            return {"type": "tool_use", "id": block.id, "name": block.name, "input": dict(block.input) if hasattr(block.input, 'items') else block.input}
        return {"type": block.type}

    async def _call_anthropic_stream(self, on_tool_block_complete=None):
        from .services.api.anthropic import call_anthropic_stream
        from .services.api._types import StreamCallbacks

        return await call_anthropic_stream(
            client=self._anthropic_client,
            model=self.model,
            messages=self._anthropic_messages,
            system_prompt=self._system_prompt,
            tools=self.tools,
            thinking_mode=self._thinking_mode,
            on_tool_block_complete=on_tool_block_complete,
            on_text=self._emit_text,
            callbacks=StreamCallbacks(
                on_retry=print_retry,
                spinner_start=start_spinner,
                spinner_stop=stop_spinner,
            ),
        )

    # ─── OpenAI-compatible backend ───────────────────────────────

    async def _chat_openai(self, user_message: str) -> None:
        from .query import _run_openai_turn
        await _run_openai_turn(self, user_message)

    async def _call_openai_stream(self) -> dict:
        from .services.api.openai import call_openai_stream
        from .services.api._types import StreamCallbacks

        return await call_openai_stream(
            client=self._openai_client,
            model=self.model,
            messages=self._openai_messages,
            tools=_to_openai_tools(self.tools),
            thinking_mode=self._thinking_mode,
            on_text=self._emit_text,
            callbacks=StreamCallbacks(
                on_retry=print_retry,
                spinner_start=start_spinner,
                spinner_stop=stop_spinner,
            ),
        )

    # ─── Shared ──────────────────────────────────────────────────

    async def _confirm_dangerous(self, command: str) -> bool:
        print_confirmation(command)
        if self.confirm_fn:
            return await self.confirm_fn(command)
        try:
            answer = input("  Allow? (y/n): ")
            return answer.lower().startswith("y")
        except EOFError:
            return False

    # ─── Thinking ─────────────────────────────────────────────

    @property
    def last_thinking(self) -> str:
        return self._last_thinking

    # ─── AppState property delegation ──────────────────────────

    @property
    def permission_mode(self) -> str:
        return self._state.permission_mode

    @permission_mode.setter
    def permission_mode(self, value: str) -> None:
        self._state.permission_mode = value

    @property
    def _plan_file_path(self) -> str | None:
        return self._state.plan_file_path

    @_plan_file_path.setter
    def _plan_file_path(self, value: str | None) -> None:
        self._state.plan_file_path = value

    @property
    def _confirmed_paths(self) -> set[str]:
        return self._state.confirmed_paths

    @_confirmed_paths.setter
    def _confirmed_paths(self, value: set[str]) -> None:
        self._state.confirmed_paths = value

    @property
    def _aborted(self) -> bool:
        return self._state.aborted

    @_aborted.setter
    def _aborted(self, value: bool) -> None:
        self._state.aborted = value

    @property
    def _context_cleared(self) -> bool:
        return self._state.context_cleared

    @_context_cleared.setter
    def _context_cleared(self, value: bool) -> None:
        self._state.context_cleared = value

    @property
    def total_input_tokens(self) -> int:
        return self._state.total_input_tokens

    @total_input_tokens.setter
    def total_input_tokens(self, value: int) -> None:
        self._state.total_input_tokens = value

    @property
    def total_output_tokens(self) -> int:
        return self._state.total_output_tokens

    @total_output_tokens.setter
    def total_output_tokens(self, value: int) -> None:
        self._state.total_output_tokens = value

    @property
    def last_input_token_count(self) -> int:
        return self._state.last_input_token_count

    @last_input_token_count.setter
    def last_input_token_count(self, value: int) -> None:
        self._state.last_input_token_count = value

    @property
    def current_turns(self) -> int:
        return self._state.current_turns

    @current_turns.setter
    def current_turns(self, value: int) -> None:
        self._state.current_turns = value

    @property
    def effective_window(self) -> int:
        return self._ctx_mgr.effective_window

    @property
    def last_api_call_time(self) -> float:
        return self._state.last_api_call_time

    @last_api_call_time.setter
    def last_api_call_time(self, value: float) -> None:
        self._state.last_api_call_time = value
