from __future__ import annotations

import signal
from pathlib import Path

from prompt_toolkit import PromptSession
from prompt_toolkit.history import FileHistory
from prompt_toolkit.completion import WordCompleter
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.styles import Style

from ..ui import print_welcome, print_error, print_info, print_plan_for_approval, print_plan_approval_options, print_thinking_content
from ..memdir import list_memories
from ..skills import discover_skills, resolve_skill_prompt, get_skill_by_name, execute_skill

# ─── Prompt toolkit setup ──────────────────────────────────────

COMMANDS = WordCompleter([
    '/clear', '/plan', '/cost', '/compact', '/memory', '/skills', '/think', '/help',
    'exit', 'quit',
], ignore_case=True)


def _create_bindings():
    kb = KeyBindings()

    @kb.add('escape', 'enter')
    @kb.add('c-j')
    def _(event):
        """Insert newline for multi-line input."""
        event.current_buffer.insert_text('\n')

    return kb


STYLE = Style.from_dict({
    'prompt': '#00ff00 bold',
    'bottom-toolbar': 'bg:#333333 #888888',
})


def _bottom_toolbar():
    return ' Ctrl+Enter: newline | Ctrl+C: interrupt | /help: commands '


HISTORY_DIR = Path.home() / '.mini-claude'


def _get_or_create_session() -> PromptSession:
    HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    return PromptSession(
        history=FileHistory(str(HISTORY_DIR / 'history')),
        completer=COMMANDS,
        key_bindings=_create_bindings(),
        style=STYLE,
        bottom_toolbar=_bottom_toolbar,
        multiline=False,
    )


# ─── REPL loop ─────────────────────────────────────────────────


async def run_repl(query_engine) -> None:
    """Interactive REPL loop with readline editing and history."""

    session = _get_or_create_session()

    async def confirm_fn(message: str) -> bool:
        try:
            answer = input("  Allow? (y/n): ")
            return answer.lower().startswith("y")
        except EOFError:
            return False

    query_engine.set_confirm_fn(confirm_fn)

    async def plan_approval_ui(plan_content: str) -> dict:
        """Show plan and collect user choice. Called by REPL after chat() returns."""
        print_plan_for_approval(plan_content)
        print_plan_approval_options()
        while True:
            try:
                choice = (await session.prompt_async(
                    [('class:prompt', '  Enter choice (1-4): ')],
                )).strip()
            except (KeyboardInterrupt, EOFError):
                return {"choice": "manual-execute"}
            if choice == "1":
                return {"choice": "clear-and-execute"}
            elif choice == "2":
                return {"choice": "execute"}
            elif choice == "3":
                return {"choice": "manual-execute"}
            elif choice == "4":
                try:
                    feedback = (await session.prompt_async(
                        [('class:prompt', '  Feedback (what to change): ')],
                    )).strip()
                except (KeyboardInterrupt, EOFError):
                    feedback = ""
                return {"choice": "keep-planning", "feedback": feedback or None}
            else:
                print("  Invalid choice. Enter 1, 2, 3, or 4.")

    query_engine.set_plan_approval_fn(plan_approval_ui)

    sigint_count = 0
    last_input = ""

    def handle_sigint(sig, frame):
        """Only handle agent-running interrupts. prompt_toolkit handles input phase."""
        nonlocal sigint_count
        if query_engine.is_running:
            query_engine.abort()
            print("\n  (interrupted)")
            sigint_count = 0
        # When not running, prompt_toolkit handles Ctrl+C → KeyboardInterrupt

    signal.signal(signal.SIGINT, handle_sigint)
    print_welcome()

    while True:
        try:
            line = await session.prompt_async(
                [('class:prompt', '> ')],
                default=last_input,
            )
        except KeyboardInterrupt:
            sigint_count += 1
            if sigint_count >= 2:
                print("\nBye!\n")
                break
            print("  Press Ctrl+C again to exit or type exit/quit.")
            continue
        except EOFError:
            print("\nBye!\n")
            break

        inp = line.strip()
        sigint_count = 0

        if not inp:
            continue
        if inp in ("exit", "quit"):
            print("\nBye!\n")
            break

        # REPL commands
        if inp == "/help":
            print_info("Commands: /clear /plan /cost /compact /memory /skills /think /help  |  exit quit  |  /<skill-name> [args]")
            continue
        if inp == "/clear":
            query_engine.clear_history()
            continue
        if inp == "/plan":
            query_engine.toggle_plan_mode()
            continue
        if inp == "/cost":
            query_engine.show_cost()
            continue
        if inp == "/compact":
            try:
                await query_engine.compact()
            except Exception as e:
                print_error(str(e))
            continue
        if inp == "/memory":
            memories = list_memories()
            if not memories:
                print_info("No memories saved yet.")
            else:
                print_info(f"{len(memories)} memories:")
                for m in memories:
                    print(f"    [{m.type}] {m.name} — {m.description}")
            continue
        if inp == "/skills":
            skills = discover_skills()
            if not skills:
                print_info("No skills found. Add skills to .mini-claude/skills/<name>/SKILL.md")
            else:
                print_info(f"{len(skills)} skills:")
                for s in skills:
                    tag = f"/{s.name}" if s.user_invocable else s.name
                    print(f"    {tag} ({s.source}) — {s.description}")
            continue
        if inp == "/think":
            print_thinking_content(query_engine.last_thinking)
            continue

        # Skill invocation: /<skill-name> [args]
        if inp.startswith("/"):
            space_idx = inp.find(" ")
            cmd_name = inp[1:space_idx] if space_idx > 0 else inp[1:]
            cmd_args = inp[space_idx + 1:] if space_idx > 0 else ""
            skill = get_skill_by_name(cmd_name)
            if skill and skill.user_invocable:
                print_info(f"Invoking skill: {skill.name}")
                try:
                    if skill.context == "fork":
                        result = execute_skill(skill.name, cmd_args)
                        if result:
                            await query_engine.chat(f'Use the skill tool to invoke "{skill.name}" with args: {cmd_args or "(none)"}')
                    else:
                        resolved = resolve_skill_prompt(skill, cmd_args)
                        await query_engine.chat(cmd_args, skill_injection=resolved)
                except Exception as e:
                    if "abort" not in str(e).lower():
                        print_error(str(e))
                continue
            else:
                print_info(f"Unknown command or skill: {inp}")
                continue

        # Normal chat
        last_input = inp
        try:
            await query_engine.chat(inp)
        except Exception as e:
            if "abort" not in str(e).lower():
                print_error(str(e))
        if not query_engine._aborted:
            last_input = ""
