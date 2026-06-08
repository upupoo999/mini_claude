# Mini-Claude: A Lightweight Code Agent CLI

A minimal Python coding agent CLI built from scratch — no LangChain, ~5K lines of pure Python.

Supports the full agent workflow: understand requirements → explore code → plan → execute → debug.

## Features

- **ReAct autonomous loop** — Agent decides which files to read, edit, or commands to run
- **10 built-in tools** — file I/O, grep/glob search, shell execution, web fetch/search, skill invocation
- **5-level permission model** — default / plan / acceptEdits / bypassPermissions / dontAsk, with dangerous command interception, sensitive path protection, and workspace boundary checks
- **Plan Mode** — Read-only planning phase with user approval before execution
- **4-tier context compression** — Graduated strategy: budget truncation → stale result snipping → idle gap cleanup → model summarization, with circuit breaker
- **Session persistence** — Project-isolated storage, atomic writes, interactive resume
- **MCP protocol support** — Extend tools via external MCP servers (stdio transport)
- **Dual backend** — Anthropic and OpenAI-compatible APIs

## Quick Start

```bash
pip install -e .
```

Set your API key:

```bash
export ANTHROPIC_API_KEY=sk-ant-...
# or
export OPENAI_API_KEY=sk-...
export OPENAI_BASE_URL=https://api.openai.com/v1
```

Run:

```bash
python -m mini_claude              # Interactive REPL
python -m mini_claude "fix a bug"  # One-shot
python -m mini_claude --yolo       # Skip permission prompts
python -m mini_claude --plan       # Start in plan mode
```

## Architecture

```
mini_claude/
├── main.py                  # CLI entry point
├── QueryEngine.py           # Session engine: message history, token/cost, dual backend
├── query.py                 # Single-turn query loop (streaming + tool execution)
├── Tool.py                  # Tool protocol: ToolDefinition / ToolRegistry / ToolResult
├── tools.py                 # Tool registration & permission callbacks
├── context.py               # System prompt builder + token estimation
├── ui.py                    # Rich TUI: spinner, diff coloring, panels
├── bootstrap/state.py       # Centralized AppState
├── entrypoints/
│   ├── init.py              # Runtime assembly: client creation, model resolution, session restore
│   └── cli.py               # Argument parsing, resume/list/help
├── screens/repl.py          # Interactive REPL with commands
├── builtin_tools/           # Tool implementations
│   ├── file_read.py / file_edit.py / bash.py
│   ├── grep.py / glob.py / web_fetch.py / web_search.py
├── services/
│   ├── api/                 # Anthropic + OpenAI clients, side query
│   ├── compact/             # 4-tier compression pipeline
│   ├── context/             # ContextManager, token estimator, stats
│   ├── cost/budget.py       # Token budget & USD estimation
│   ├── mcp/                 # MCP integration (connection + manager)
│   ├── plan/manager.py      # Plan mode: enter/exit/toggle/approval
│   └── session/store.py     # JSON file session persistence
├── hooks/tool_permission/
│   └── handlers.py          # 9-step decision chain for 5 permission modes
├── memdir/                  # Memory system: CRUD + MEMORY.md index
├── skills/                  # Skill system: discovery + parsing + execution
└── schemas/ + utils/        # Shared types + frontmatter parsing
```

## Key Design Decisions

**Permission model**: 9-step decision chain. Settings.json rules (user's explicit intent) > tool-specific callbacks > declarative fields (`read_only`/`plan_safe`/`is_destructive`) > fail-closed fallback. Three detection layers: dangerous commands (17 patterns), system-modifying commands (12 patterns), sensitive paths (11 patterns).

**Plan Mode**: Two entry paths (`/plan` command + `enter_plan_mode` tool) share a unified `activate`/`deactivate` lifecycle for `exit_plan_mode` to prevent state leakage across sessions.

**4-tier compression**: Free → cheap → expensive. Truncate individual oversized results → replace stale read-only results with placeholders → collapse idle gaps → model summarization. Ladder threshold (95%→65%) prevents repeated triggering. Circuit breaker after 3 consecutive failures.

**Interrupt recovery**: Ctrl+C uses dual-path handling — `KeyboardInterrupt` during input (prompt_toolkit owns the terminal) vs signal→`CancelledError` during execution (asyncio owns the loop). Message history rolls back to pre-interrupt snapshot, user input auto-restores.

**Dual backend**: Two parallel message lists (`_anthropic_messages` / `_openai_messages`) rather than a unified intermediate format — Anthropic's nested content blocks and OpenAI's flat role-based messages are fundamentally lossy to convert between.

## License

MIT
