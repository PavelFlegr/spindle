package codemode

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"
	"sync"
	"time"

	"github.com/dop251/goja"
	"github.com/PavelFlegr/spindle/internal/llm"
	"github.com/PavelFlegr/spindle/internal/mcp"
	"github.com/PavelFlegr/spindle/internal/memory"
	"github.com/PavelFlegr/spindle/internal/session"
)

const (
	ToolName          = "codemode"
	DefaultTimeout    = 60 * time.Second
	MaxOutputBytes    = 16384
)

// SubagentSummary is returned by subagents.list() / spawn().
type SubagentSummary struct {
	ID         string `json:"id"`
	Name       string `json:"name"`
	Status     string `json:"status"` // "running", "idle", "error", "stopped"
	Turns      int    `json:"turns"`
	LastOutput string `json:"lastOutput,omitempty"`
	LastError  string `json:"lastError,omitempty"`
	UpdatedAt  string `json:"updatedAt"`
}

// SubagentAPI bridges codemode to the background subagent manager.
type SubagentAPI interface {
	Spawn(name, prompt string) (SubagentSummary, error)
	Steer(idOrName, message string) (SubagentSummary, error)
	List() []SubagentSummary
	Read(idOrName string, tail int) ([]session.Entry, error)
	Wait(ctx context.Context, idOrName string, timeout time.Duration) (SubagentSummary, error)
	Stop(idOrName string) error
}

// Env wires a codemode sandbox to the workspace, memory, session history, MCP, and optional subagents.
type Env struct {
	WorkDir   string
	Memory    *memory.Store
	Session   *session.Session
	Subagents SubagentAPI  // nil for subagents themselves to prevent unbounded recursion
	MCP       *mcp.Manager // optional MCP server manager
}

// ToolSpec returns the single tool schema exposed to the LLM.
func ToolSpec(withSubagents bool) llm.ToolSpec {
	subagentDocs := ""
	if withSubagents {
		subagentDocs = `
- subagents.spawn(name, prompt) -> {id, name, status} (forks the main agent's conversation history & model into a background session; returns immediately so you can keep talking to the user)
- subagents.steer(idOrName, message) -> {id, name, status} (injects a steering message mid-run or wakes an idle subagent)
- subagents.list() -> [{id, name, status, turns, lastOutput, lastError, updatedAt}]
- subagents.read(idOrName, {tail?}) -> recent transcript entries
- subagents.wait(idOrName, {timeoutMs?}) -> waits until the subagent finishes its current turn
- subagents.stop(idOrName) -> cancels a running subagent`
	}

	desc := fmt.Sprintf(`Execute a JavaScript snippet in a sandboxed JS runtime (top-level return supported; all host calls are synchronous).
Use this single tool to chain multiple file reads/edits, searches, shell commands, history queries, memory updates, MCP calls, and subagent operations in ONE turn.
Filter and aggregate verbose outputs inside JS and return only the compact structured result needed. Avoid one-by-one bash() turns when you can batch with read/grep/find/parallel.

Example (batching in one call):
  const files = find("*.go", "internal");
  const [hits, status] = parallel([
    { fn: "grep", args: ["SwitchSession", "internal"] },
    { fn: "bash", args: ["git status --short"] }
  ]);
  const snippet = read("internal/agent/agent.go", { offset: 1, limit: 80 });
  return { fileCount: files.length, hits: hits.slice(0, 15), status: status.stdout, snippet: snippet.content };

Available globals:
- read(path, {offset?, limit?}) -> {path, content, startLine, endLine, totalLines, truncated}
- write(path, content) -> {path, bytes}
- edit(path, oldText, newText, {all?}) -> {path, replacements}
- ls(path?) -> [{name, isDir, size}]
- find(pattern, path?, {maxResults?}) -> string[]
- grep(pattern, path?, {glob?, maxResults?}) -> [{file, line, text}]
- bash(command, {timeoutMs?, cwd?}) -> {stdout, stderr, exitCode}
- parallel([{fn: "read"|"grep"|"find"|"bash", args: [...]}]) -> results[] (runs I/O concurrently)
- memory.read(target?) -> snapshot ("memory" | "user" | omitted for both)
- memory.add(target, text) -> snapshot
- memory.replace(target, oldText, newText) -> snapshot
- memory.remove(target, oldText) -> snapshot
- history.search(query, {role?, limit?}) -> [{index, role, timestamp, snippet, archived}] (searches FULL uncompacted session)
- history.get(startIndex, endIndex) -> full entries from uncompacted session
- history.stats() -> {total_messages, compacted_before, active_messages, estimated_tokens}
- mcp.servers() -> [{name, transport, connected}]
- mcp.tools(serverName?) -> [{server, name, description, inputSchema}] (discovers MCP tools on demand)
- mcp.call(serverName, toolName, args?) -> {text, content, isError}%s
- console.log(...) -> captured in output`, subagentDocs)

	return llm.ToolSpec{
		Name:        ToolName,
		Description: desc,
		Parameters: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"code": map[string]any{
					"type":        "string",
					"description": "JavaScript code to execute in the sandbox. Use `return <value>;` to return a structured result.",
				},
				"timeout_ms": map[string]any{
					"type":        "integer",
					"description": "Optional execution timeout in milliseconds (default 60000).",
				},
			},
			"required": []string{"code"},
		},
	}
}

// Run executes a JavaScript snippet inside an isolated goja VM with only the injected harness APIs.
func (e *Env) Run(ctx context.Context, code string, timeout time.Duration) (string, error) {
	if timeout <= 0 {
		timeout = DefaultTimeout
	}
	runCtx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()

	vm := goja.New()
	vm.SetFieldNameMapper(goja.TagFieldNameMapper("json", true))

	// Watch context cancellation/timeout and interrupt the VM cleanly.
	done := make(chan struct{})
	defer close(done)
	go func() {
		select {
		case <-runCtx.Done():
			vm.Interrupt(runCtx.Err())
		case <-done:
		}
	}()

	var logBuf strings.Builder
	var logMu sync.Mutex
	appendLog := func(prefix string, args ...any) {
		logMu.Lock()
		defer logMu.Unlock()
		if logBuf.Len() > MaxOutputBytes {
			return
		}
		if prefix != "" {
			logBuf.WriteString(prefix)
			logBuf.WriteByte(' ')
		}
		for i, a := range args {
			if i > 0 {
				logBuf.WriteByte(' ')
			}
			logBuf.WriteString(formatJSValue(a))
		}
		logBuf.WriteByte('\n')
	}

	e.installBindings(runCtx, vm, appendLog)

	wrapped := "(function() {\n" + code + "\n})()"
	val, err := vm.RunString(wrapped)
	if err != nil {
		var out strings.Builder
		if logBuf.Len() > 0 {
			out.WriteString("console:\n")
			out.WriteString(logBuf.String())
			out.WriteByte('\n')
		}
		out.WriteString("error: ")
		out.WriteString(err.Error())
		return truncateStr(out.String(), MaxOutputBytes), err
	}

	var out strings.Builder
	if logBuf.Len() > 0 {
		out.WriteString(logBuf.String())
	}
	if val != nil && !goja.IsUndefined(val) {
		exported := val.Export()
		formatted := formatJSValue(exported)
		if out.Len() > 0 && formatted != "" {
			out.WriteString("\n=> ")
		}
		out.WriteString(formatted)
	}
	if out.Len() == 0 {
		return "(ok, no output)", nil
	}
	return truncateStr(out.String(), MaxOutputBytes), nil
}

func (e *Env) installBindings(ctx context.Context, vm *goja.Runtime, logFn func(string, ...any)) {
	throw := func(err error) {
		panic(vm.NewGoError(err))
	}

	_ = vm.Set("console", map[string]any{
		"log":   func(args ...any) { logFn("", args...) },
		"warn":  func(args ...any) { logFn("[warn]", args...) },
		"error": func(args ...any) { logFn("[error]", args...) },
	})

	_ = vm.Set("read", func(path string, opts ...map[string]any) ReadResult {
		offset, limit := 1, 400
		if len(opts) > 0 && opts[0] != nil {
			offset = optInt(opts[0], "offset", 1)
			limit = optInt(opts[0], "limit", 400)
		}
		res, err := readFileTool(e.WorkDir, path, offset, limit)
		if err != nil {
			throw(err)
		}
		return res
	})

	_ = vm.Set("write", func(path, content string) map[string]any {
		res, err := writeFileTool(e.WorkDir, path, content)
		if err != nil {
			throw(err)
		}
		return res
	})

	_ = vm.Set("edit", func(path, oldText, newText string, opts ...map[string]any) map[string]any {
		all := false
		if len(opts) > 0 && opts[0] != nil {
			all = optBool(opts[0], "all", false)
		}
		res, err := editFileTool(e.WorkDir, path, oldText, newText, all)
		if err != nil {
			throw(err)
		}
		return res
	})

	_ = vm.Set("ls", func(args ...string) []DirEntry {
		p := ""
		if len(args) > 0 {
			p = args[0]
		}
		res, err := lsTool(e.WorkDir, p)
		if err != nil {
			throw(err)
		}
		return res
	})

	_ = vm.Set("find", func(pattern string, args ...any) []string {
		root := ""
		maxResults := 200
		if len(args) > 0 {
			if s, ok := args[0].(string); ok {
				root = s
			}
		}
		if len(args) > 1 {
			if m, ok := args[1].(map[string]any); ok {
				maxResults = optInt(m, "maxResults", 200)
			}
		}
		res, err := findTool(ctx, e.WorkDir, pattern, root, maxResults)
		if err != nil {
			throw(err)
		}
		return res
	})

	_ = vm.Set("grep", func(pattern string, args ...any) []GrepMatch {
		root := ""
		glob := ""
		maxResults := 100
		if len(args) > 0 {
			if s, ok := args[0].(string); ok {
				root = s
			}
		}
		if len(args) > 1 {
			if m, ok := args[1].(map[string]any); ok {
				glob = optString(m, "glob", "")
				maxResults = optInt(m, "maxResults", 100)
			}
		}
		res, err := grepTool(ctx, e.WorkDir, pattern, root, glob, maxResults)
		if err != nil {
			throw(err)
		}
		return res
	})

	_ = vm.Set("bash", func(command string, opts ...map[string]any) BashResult {
		timeoutMs := 30000
		cwd := ""
		if len(opts) > 0 && opts[0] != nil {
			timeoutMs = optInt(opts[0], "timeoutMs", 30000)
			cwd = optString(opts[0], "cwd", "")
		}
		res, err := bashTool(ctx, e.WorkDir, command, cwd, timeoutMs)
		if err != nil {
			throw(err)
		}
		return res
	})

	_ = vm.Set("parallel", func(tasks []map[string]any) []any {
		results := make([]any, len(tasks))
		var wg sync.WaitGroup
		for i, task := range tasks {
			wg.Add(1)
			go func(idx int, t map[string]any) {
				defer wg.Done()
				fnName := optString(t, "fn", "")
				rawArgs, _ := t["args"].([]any)
				res, err := e.runParallelTask(ctx, fnName, rawArgs)
				if err != nil {
					results[idx] = map[string]any{"error": err.Error()}
					return
				}
				results[idx] = res
			}(i, task)
		}
		wg.Wait()
		return results
	})

	if e.Memory != nil {
		_ = vm.Set("memory", map[string]any{
			"read": func(targets ...string) any {
				if len(targets) == 0 || strings.TrimSpace(targets[0]) == "" {
					m, err1 := e.Memory.Read(memory.TargetMemory)
					u, err2 := e.Memory.Read(memory.TargetUser)
					if err1 != nil {
						throw(err1)
					}
					if err2 != nil {
						throw(err2)
					}
					return map[string]any{"memory": m, "user": u}
				}
				snap, err := e.Memory.Read(targets[0])
				if err != nil {
					throw(err)
				}
				return snap
			},
			"add": func(target, text string) memory.Snapshot {
				snap, err := e.Memory.Add(target, text)
				if err != nil {
					throw(err)
				}
				return snap
			},
			"replace": func(target, oldText, newText string) memory.Snapshot {
				snap, err := e.Memory.Replace(target, oldText, newText)
				if err != nil {
					throw(err)
				}
				return snap
			},
			"remove": func(target, oldText string) memory.Snapshot {
				snap, err := e.Memory.Remove(target, oldText)
				if err != nil {
					throw(err)
				}
				return snap
			},
		})
	}

	if e.Session != nil {
		_ = vm.Set("history", map[string]any{
			"search": func(query string, opts ...map[string]any) []session.SearchHit {
				role := ""
				limit := 20
				if len(opts) > 0 && opts[0] != nil {
					role = optString(opts[0], "role", "")
					limit = optInt(opts[0], "limit", 20)
				}
				return e.Session.Search(query, role, limit)
			},
			"get": func(start, end int) []session.Entry {
				return e.Session.GetRange(start, end)
			},
			"stats": func() session.Stats {
				return e.Session.Stats()
			},
		})
	}

	if e.MCP != nil {
		_ = vm.Set("mcp", map[string]any{
			"servers": func() []mcp.ServerInfo {
				return e.MCP.Servers()
			},
			"tools": func(args ...string) []mcp.ToolInfo {
				serverName := ""
				if len(args) > 0 {
					serverName = args[0]
				}
				tools, err := e.MCP.ListTools(ctx, serverName)
				if err != nil {
					throw(err)
				}
				return tools
			},
			"call": func(serverName, toolName string, args ...map[string]any) mcp.CallResult {
				var params map[string]any
				if len(args) > 0 {
					params = args[0]
				}
				res, err := e.MCP.Call(ctx, serverName, toolName, params)
				if err != nil {
					throw(err)
				}
				return res
			},
		})
	}

	if e.Subagents != nil {
		_ = vm.Set("subagents", map[string]any{
			"spawn": func(name, prompt string) SubagentSummary {
				res, err := e.Subagents.Spawn(name, prompt)
				if err != nil {
					throw(err)
				}
				return res
			},
			"steer": func(idOrName, message string) SubagentSummary {
				res, err := e.Subagents.Steer(idOrName, message)
				if err != nil {
					throw(err)
				}
				return res
			},
			"list": func() []SubagentSummary {
				return e.Subagents.List()
			},
			"read": func(idOrName string, opts ...map[string]any) []session.Entry {
				tail := 20
				if len(opts) > 0 && opts[0] != nil {
					tail = optInt(opts[0], "tail", 20)
				}
				entries, err := e.Subagents.Read(idOrName, tail)
				if err != nil {
					throw(err)
				}
				return entries
			},
			"wait": func(idOrName string, opts ...map[string]any) SubagentSummary {
				timeoutMs := 60000
				if len(opts) > 0 && opts[0] != nil {
					timeoutMs = optInt(opts[0], "timeoutMs", 60000)
				}
				res, err := e.Subagents.Wait(ctx, idOrName, time.Duration(timeoutMs)*time.Millisecond)
				if err != nil {
					throw(err)
				}
				return res
			},
			"stop": func(idOrName string) map[string]any {
				if err := e.Subagents.Stop(idOrName); err != nil {
					throw(err)
				}
				return map[string]any{"stopped": idOrName}
			},
		})
	}
}

func (e *Env) runParallelTask(ctx context.Context, fnName string, args []any) (any, error) {
	strArg := func(i int) string {
		if i < len(args) {
			if s, ok := args[i].(string); ok {
				return s
			}
		}
		return ""
	}
	mapArg := func(i int) map[string]any {
		if i < len(args) {
			if m, ok := args[i].(map[string]any); ok {
				return m
			}
		}
		return nil
	}

	switch fnName {
	case "read":
		opts := mapArg(1)
		return readFileTool(e.WorkDir, strArg(0), optInt(opts, "offset", 1), optInt(opts, "limit", 400))
	case "ls":
		return lsTool(e.WorkDir, strArg(0))
	case "find":
		opts := mapArg(2)
		return findTool(ctx, e.WorkDir, strArg(0), strArg(1), optInt(opts, "maxResults", 200))
	case "grep":
		opts := mapArg(2)
		return grepTool(ctx, e.WorkDir, strArg(0), strArg(1), optString(opts, "glob", ""), optInt(opts, "maxResults", 100))
	case "bash":
		opts := mapArg(1)
		return bashTool(ctx, e.WorkDir, strArg(0), optString(opts, "cwd", ""), optInt(opts, "timeoutMs", 30000))
	default:
		return nil, fmt.Errorf("parallel: unsupported fn %q", fnName)
	}
}

func formatJSValue(v any) string {
	if v == nil {
		return "null"
	}
	switch x := v.(type) {
	case string:
		return x
	case error:
		return x.Error()
	default:
		b, err := json.MarshalIndent(x, "", "  ")
		if err != nil {
			return fmt.Sprintf("%v", x)
		}
		return string(b)
	}
}

func optInt(m map[string]any, key string, def int) int {
	if m == nil {
		return def
	}
	v, ok := m[key]
	if !ok || v == nil {
		return def
	}
	switch n := v.(type) {
	case int:
		return n
	case int64:
		return int(n)
	case float64:
		return int(n)
	default:
		return def
	}
}

func optString(m map[string]any, key, def string) string {
	if m == nil {
		return def
	}
	if s, ok := m[key].(string); ok {
		return s
	}
	return def
}

func optBool(m map[string]any, key string, def bool) bool {
	if m == nil {
		return def
	}
	if b, ok := m[key].(bool); ok {
		return b
	}
	return def
}
