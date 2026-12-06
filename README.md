# spindle

Minimal Go coding-agent harness inspired by Pi (codemode-only) and Hermes (persistent memory + dark GUI).

## Features
- **Codemode only**: single `codemode` JS sandbox tool (`goja`, pure Go, zero CGo) with file/shell helpers (`read`, `write`, `edit`, `ls`, `find`, `grep`, `bash`, `parallel`), memory, history search, MCP (`mcp.servers`, `mcp.tools`, `mcp.call`), and subagent orchestration.
- **MCP support (stdio + Streamable HTTP)**: configure servers under `mcp_servers` in `~/.spindle/config.json`; servers connect lazily and tool schemas are queried on demand inside `codemode` instead of bloating the LLM prompt.
- **Steerable forked background subagents**: fork the main agent's conversation history, compaction boundary, and active provider/model so they don't have to rediscover context, and run in background goroutines while you keep talking to the main agent (`subagents.spawn`, `steer`, `list`, `read`, `wait`, `stop`).
- **Prompt-cache friendly**: frozen byte-identical system prompt and tool schema shared across turns, compaction, and forked subagents, with explicit Anthropic `cache_control: {"type": "ephemeral"}` breakpoints and automatic OpenAI prefix caching.
- **Hermes-style memory**: persistent `~/.spindle/memories/MEMORY.md` (2200 chars) and `USER.md` (1375 chars) with file locking, frozen session-start prompt snapshots, and `memory.*` codemode API.
- **Truncation compaction + full history search**: older turns are truncated out of the active LLM context window (aligned to user boundaries with a `[COMPACTION NOTICE]` so the agent knows it may be lacking earlier context), while 100% of the append-only JSONL log remains searchable via `history.search(query)` and `history.get(start, end)`.
- **Dual LLM providers**: Anthropic Messages API (`ANTHROPIC_API_KEY`) and OpenAI-compatible Chat API (`OPENAI_API_KEY` / `OPENROUTER_API_KEY` / local `OPENAI_BASE_URL`).
- **CLI + Hermes-style Desktop App**: interactive streaming REPL, one-shot/piped mode (`-p`), and a native GTK3/WebKitGTK desktop app (`spindle gui`, or `--web` for browser mode).

## Usage

```bash
# Build
go build -o spindle ./cmd/spindle

# Interactive CLI
./spindle
./spindle -model anthropic/claude-sonnet-4-20250514
./spindle -model openai/gpt-4.1

# One-shot / piped
./spindle -p "summarize the Go packages in this repo"

# Native desktop app (GTK3 + WebKitGTK)
./spindle gui

# Or headless HTTP server mode
./spindle gui --web --open
```

Config file (optional): `~/.spindle/config.json` (or set `SPINDLE_HOME`).
