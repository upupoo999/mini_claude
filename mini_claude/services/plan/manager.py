"""Plan mode manager — enter/exit/toggle plan mode, plan file generation,
approval flow, and context clearing."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Awaitable

from ...bootstrap.state import AppState


class PlanManager:
    """Manages plan mode state and logic, decoupled from agent message handling.

    The caller is responsible for applying system-prompt changes to message
    histories — PlanManager only computes what the prompt should be.
    """

    def __init__(self, session_id: str, state: AppState):
        self._session_id = session_id
        self._state = state
        self._pre_plan_mode: str | None = None
        self._approval_fn: Callable[[str], Awaitable[dict]] | None = None

    # ── properties ──────────────────────────────────────────

    @property
    def is_active(self) -> bool:
        return self._state.permission_mode == "plan"

    @property
    def plan_file_path(self) -> str | None:
        return self._state.plan_file_path

    # ── file path ────────────────────────────────────────────

    def generate_plan_file_path(self) -> str:
        import hashlib
        project_hash = hashlib.sha256(str(Path.cwd()).encode()).hexdigest()[:16]
        d = Path.home() / ".mini-claude" / "projects" / project_hash / "plans"
        d.mkdir(parents=True, exist_ok=True)
        return str(d / f"plan-{self._session_id}.md")

    # ── prompt ───────────────────────────────────────────────

    def build_prompt(self, plan_path: str | None = None) -> str:
        path = plan_path or self._state.plan_file_path or self.generate_plan_file_path()
        return f"""

# Plan Mode Active

You are in read-only plan mode. The ONLY file you may edit is the plan file below.
All other write_file / edit_file / run_shell calls will be denied.

## Required Workflow (follow these steps exactly)

Step 1 — Explore: read_file / list_files / grep_search to understand the code.
Step 2 — Write the plan to {path} using write_file. Include: Context, Steps, Verification.
Step 3 — Immediately call exit_plan_mode. Do NOT output the plan as text. Do NOT ask for approval verbally.

CRITICAL RULES:
- Never output your plan content directly in text. Always write it to the plan file first, then call exit_plan_mode.
- Never end your response with questions like "shall I proceed?", "同意吗?", "would you like me to?". The exit_plan_mode tool presents the approval UI.
- Do NOT add YAML frontmatter (---) to the plan file. Write plain markdown.
- Your final message in plan mode MUST be the text result from exit_plan_mode, nothing else."""

    # ── enter / exit / toggle ────────────────────────────────

    def enter(self) -> tuple[str, str]:
        """Enter plan mode. Returns (permission_mode, prompt_addition)."""
        self._pre_plan_mode = self._state.permission_mode
        if self._pre_plan_mode == "plan":
            self._pre_plan_mode = "default"
        self._state.permission_mode = "plan"
        self._state.plan_file_path = self.generate_plan_file_path()
        return "plan", self.build_prompt(self._state.plan_file_path)

    def exit(self, target_mode: str | None = None) -> tuple[str, str]:
        """Exit plan mode. Returns (permission_mode, prompt_addition)."""
        mode = target_mode or self._pre_plan_mode or "default"
        self._state.permission_mode = mode
        self._state.plan_file_path = None
        self._pre_plan_mode = None
        return mode, ""

    def toggle(self, base_prompt: str) -> tuple[str, str, str | None]:
        """Toggle plan mode on/off. Returns (mode, new_system_prompt, plan_file_path_or_none)."""
        if self.is_active:
            mode, _ = self.exit()
            return mode, base_prompt, None
        else:
            mode, addition = self.enter()
            return mode, base_prompt + addition, self._state.plan_file_path

    # ── approval fn ──────────────────────────────────────────

    def set_approval_fn(self, fn: Callable[[str], Awaitable[dict]]) -> None:
        self._approval_fn = fn

    # ── tool execution ───────────────────────────────────────

    async def execute_plan_tool(self, name: str, base_prompt: str) -> dict:
        """Execute enter_plan_mode or exit_plan_mode tool.

        Returns a dict with:
          result_text:       the tool result string the model sees
          system_prompt:     the new system prompt to set
          permission_mode:   the new permission mode
          clear_context:     whether to clear message history (keep system)
          plan_file_path:    current plan file path (or None)
        """
        if name == "enter_plan_mode":
            return self._handle_enter(base_prompt)
        if name == "exit_plan_mode":
            return await self._handle_exit(base_prompt)
        return {
            "result_text": f"Unknown plan mode tool: {name}",
            "system_prompt": base_prompt,
            "permission_mode": self._state.permission_mode,
            "clear_context": False,
            "plan_file_path": self._state.plan_file_path,
        }

    def _handle_enter(self, base_prompt: str) -> dict:
        if self.is_active:
            return {
                "result_text": "Already in plan mode.",
                "system_prompt": base_prompt,
                "permission_mode": "plan",
                "clear_context": False,
                "plan_file_path": self._state.plan_file_path,
            }
        _, addition = self.enter()
        path = self._state.plan_file_path
        return {
            "result_text": (
                f"Entered plan mode. You are now in read-only mode.\n\n"
                f"Your plan file: {path}\n"
                f"Write your plan to this file. This is the only file you can edit.\n\n"
                f"When your plan is complete, call exit_plan_mode."
            ),
            "system_prompt": base_prompt + addition,
            "permission_mode": "plan",
            "clear_context": False,
            "plan_file_path": path,
        }

    async def _handle_exit(self, base_prompt: str) -> dict:
        """Exit plan mode. Blocks on user approval UI, then returns the result.

        The approval function (set by REPL via set_approval_fn) handles all
        interactive I/O. When no approval fn is set (test), defaults
        to auto-approve with "execute".
        """
        if not self.is_active:
            return {
                "result_text": "Not in plan mode.",
                "system_prompt": base_prompt,
                "permission_mode": self._state.permission_mode,
                "clear_context": False,
                "plan_file_path": None,
            }

        plan_content = "(No plan file found)"
        saved_path = self._state.plan_file_path
        if saved_path and Path(saved_path).exists():
            plan_content = Path(saved_path).read_text()

        # Block on user input via approval function (set by REPL).
        # When no approval fn is set (test), auto-approve.
        if self._approval_fn is None:
            choice = "execute"
            feedback = ""
        else:
            approval = await self._approval_fn(plan_content)
            choice = approval.get("choice", "manual-execute")
            feedback = approval.get("feedback", "")

        if choice == "keep-planning":
            fb = feedback or "Please revise the plan."
            return {
                "result_text": (
                    f"User rejected the plan and wants to keep planning.\n\n"
                    f"User feedback: {fb}\n\n"
                    f"Please revise your plan based on this feedback. When done, call exit_plan_mode again."
                ),
                "system_prompt": base_prompt,
                "permission_mode": "plan",
                "clear_context": False,
                "plan_file_path": saved_path,
            }

        # Exit plan mode for execute / clear-and-execute / manual-execute
        target_mode = (
            "acceptEdits" if choice in ("clear-and-execute", "execute")
            else self._pre_plan_mode or "default"
        )
        clear_ctx = choice == "clear-and-execute"
        self.exit(target_mode)

        if choice == "manual-execute":
            return {
                "result_text": f"Exited plan mode. Restored to {target_mode} mode.",
                "system_prompt": base_prompt,
                "permission_mode": target_mode,
                "clear_context": False,
                "plan_file_path": None,
            }

        return {
            "result_text": (
                f"User approved the plan.\n\n"
                f"## Approved Plan:\n{plan_content}\n\n"
                f"Proceed with implementation in {target_mode} mode."
            ),
            "system_prompt": base_prompt,
            "permission_mode": target_mode,
            "clear_context": clear_ctx,
            "plan_file_path": None,
        }

    # ── context clear ────────────────────────────────────────

    @staticmethod
    def clear_history_keep_system(
        anthropic_messages: list[dict],
        openai_messages: list[dict],
        *,
        use_openai: bool,
        system_prompt: str,
    ) -> tuple[list[dict], list[dict]]:
        """Clear message history but preserve system prompt. Returns new message lists."""
        if use_openai:
            return [], [{"role": "system", "content": system_prompt}]
        return [], []
