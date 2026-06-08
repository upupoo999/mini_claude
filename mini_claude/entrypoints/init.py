from __future__ import annotations

from dataclasses import dataclass
import os
import sys
from pathlib import Path

import anthropic
import openai

from ..bootstrap.state import AppState
from ..services.session.store import load_session, list_sessions, get_latest_session_id
from ..ui import print_error, print_info
from ..QueryEngine import QueryEngine

@dataclass
class AppRuntime:
    query_engine: QueryEngine
    prompt: str | None = None


def _resume_interactive(engine) -> None:
    sessions = list_sessions()
    if not sessions:
        print_info("No previous sessions found.")
        return

    print("\nRecent sessions:")
    for i, s in enumerate(sessions[:10]):
        t = s.get("startTime", "?")[:16].replace("T", " ")
        model = s.get("model", "?")
        msgs = s.get("messageCount", 0)
        cost = s.get("costUSD", 0)
        mode = s.get("permissionMode", "?")
        cwd = s.get("cwd", "?")
        print(f"  [{i + 1}] {t}  {model:20s}  {msgs:4d} msgs  ${cost:.4f}  {mode:12s}  {cwd}")

    print(f"\n  [Enter] = latest ({sessions[0].get('id', '?')})")
    choice = input("Select session [1-{}, or Enter]: ".format(min(len(sessions), 10))).strip()

    if not choice:
        session_id = sessions[0].get("id")
    else:
        try:
            idx = int(choice) - 1
            if 0 <= idx < min(len(sessions), 10):
                session_id = sessions[idx].get("id")
            else:
                print_info("Invalid selection.")
                return
        except ValueError:
            print_info("Invalid input.")
            return

    if session_id:
        session = load_session(session_id)
        if session:
            engine.restore_session({
                "anthropicMessages": session.get("anthropicMessages"),
                "openaiMessages": session.get("openaiMessages"),
            })


def create_runtime(args, *, permission_mode: str) -> AppRuntime:
    model = args.model or os.environ.get("MINI_CLAUDE_MODEL", "claude-opus-4-6")
    api_base = args.api_base

    resolved_api_base = api_base
    resolved_api_key: str | None = None
    resolved_use_openai = bool(api_base)

    if os.environ.get("OPENAI_API_KEY") and os.environ.get("OPENAI_BASE_URL"):
        resolved_api_key = os.environ["OPENAI_API_KEY"]
        resolved_api_base = resolved_api_base or os.environ.get("OPENAI_BASE_URL")
        resolved_use_openai = True
    elif os.environ.get("ANTHROPIC_API_KEY"):
        resolved_api_key = os.environ["ANTHROPIC_API_KEY"]
        resolved_api_base = resolved_api_base or os.environ.get("ANTHROPIC_BASE_URL")
        resolved_use_openai = False
    elif os.environ.get("OPENAI_API_KEY"):
        resolved_api_key = os.environ["OPENAI_API_KEY"]
        resolved_api_base = resolved_api_base or os.environ.get("OPENAI_BASE_URL")
        resolved_use_openai = True

    if not resolved_api_key and api_base:
        resolved_api_key = os.environ.get("OPENAI_API_KEY") or os.environ.get("ANTHROPIC_API_KEY")
        resolved_use_openai = True

    if not resolved_api_key:
        print_error(
            "API key is required.\n"
            "  Set ANTHROPIC_API_KEY (+ optional ANTHROPIC_BASE_URL) for Anthropic format,\n"
            "  or OPENAI_API_KEY + OPENAI_BASE_URL for OpenAI-compatible format."
        )
        sys.exit(1)

    # Create API clients in create_runtime, not in Agent.__init__
    if resolved_use_openai:
        anthropic_client = None
        openai_client = openai.AsyncOpenAI(base_url=resolved_api_base, api_key=resolved_api_key)
    else:
        kwargs = {}
        if resolved_api_key:
            kwargs["api_key"] = resolved_api_key
        if resolved_api_base:
            kwargs["base_url"] = resolved_api_base
        anthropic_client = anthropic.AsyncAnthropic(**kwargs)
        openai_client = None

    state = AppState(permission_mode=permission_mode, model=model, cwd=str(Path.cwd()), max_cost_usd=args.max_cost, max_turns=args.max_turns)
    engine = QueryEngine(
        permission_mode=permission_mode,
        model=model,
        thinking=args.thinking,
        max_cost_usd=args.max_cost,
        max_turns=args.max_turns,
        anthropic_client=anthropic_client,
        openai_client=openai_client,
        state=state,
    )
    
    if args.resume:
        if args.resume == "latest":
            _resume_interactive(engine)
        else:
            session = load_session(args.resume)
            if session:
                engine.restore_session({
                    "anthropicMessages": session.get("anthropicMessages"),
                    "openaiMessages": session.get("openaiMessages"),
                })
            else:
                print_info(f"Session '{args.resume}' not found.")

    prompt = " ".join(args.prompt) if args.prompt else None
    return AppRuntime(query_engine=engine, prompt=prompt)
