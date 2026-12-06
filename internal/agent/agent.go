package agent

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"
	"sync"
	"time"

	"github.com/PavelFlegr/spindle/internal/codemode"
	"github.com/PavelFlegr/spindle/internal/config"
	"github.com/PavelFlegr/spindle/internal/llm"
	"github.com/PavelFlegr/spindle/internal/mcp"
	"github.com/PavelFlegr/spindle/internal/memory"
	"github.com/PavelFlegr/spindle/internal/session"
)

// EventType identifies live updates emitted by an Agent during a turn.
type EventType string

const (
	EventTextDelta      EventType = "text_delta"
	EventToolStart      EventType = "tool_start"
	EventToolEnd        EventType = "tool_end"
	EventCompacted      EventType = "compacted"
	EventTurnDone       EventType = "turn_done"
	EventSubagentUpdate EventType = "subagent_update"
	EventError          EventType = "error"
)

// Event is pushed to CLI/GUI subscribers.
type Event struct {
	Type       EventType                 `json:"type"`
	SessionID  string                    `json:"session_id,omitempty"`
	Text       string                    `json:"text,omitempty"`
	ToolCallID string                    `json:"tool_call_id,omitempty"`
	Code       string                    `json:"code,omitempty"`
	Output     string                    `json:"output,omitempty"`
	IsError    bool                      `json:"is_error,omitempty"`
	Archived   int                       `json:"archived,omitempty"`
	Compacted  int                       `json:"compacted_before,omitempty"`
	Usage      *llm.Usage                `json:"usage,omitempty"`
	Subagent   *codemode.SubagentSummary `json:"subagent,omitempty"`
}

// Agent runs the main (or subagent) codemode conversation loop.
type Agent struct {
	mu             sync.Mutex
	cfg            config.Config
	provider       llm.Provider
	sessions       *session.Store
	sess           *session.Session
	memory         *memory.Store
	memorySnapshot string
	mcpMgr         *mcp.Manager
	subagents      *SubagentManager
	isSubagent     bool
	subagentName   string

	// Steering queue (used for mid-turn steering of subagents or main agent).
	steerMu    sync.Mutex
	steerQueue []string

	// Subagent completion notices queued for the main agent's next turn.
	noticeMu sync.Mutex
	notices  []string

	// Optional broadcast listener for asynchronous subagent events.
	eventMu sync.RWMutex
	onAsync func(Event)
}

// New creates a main Agent bound to a session, memory store, MCP manager, and subagent manager.
func New(cfg config.Config, provider llm.Provider, sessions *session.Store, sess *session.Session, mem *memory.Store) *Agent {
	a := &Agent{
		cfg:            cfg,
		provider:       provider,
		sessions:       sessions,
		sess:           sess,
		memory:         mem,
		memorySnapshot: mem.RenderSystemPrompt(),
		mcpMgr:         mcp.NewManager(cfg.MCPServers),
	}
	a.subagents = NewSubagentManager(a)
	return a
}

// Close releases background subagents and MCP server connections.
func (a *Agent) Close() {
	if a.subagents != nil {
		a.subagents.StopAll()
	}
	if a.mcpMgr != nil {
		a.mcpMgr.Close()
	}
}

// SetAsyncHandler registers a callback for background subagent events.
func (a *Agent) SetAsyncHandler(fn func(Event)) {
	a.eventMu.Lock()
	a.onAsync = fn
	a.eventMu.Unlock()
}

func (a *Agent) emitAsync(ev Event) {
	a.eventMu.RLock()
	fn := a.onAsync
	a.eventMu.RUnlock()
	if fn != nil {
		fn(ev)
	}
}

func (a *Agent) Config() config.Config {
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.cfg
}

func (a *Agent) Session() *session.Session {
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.sess
}

func (a *Agent) Memory() *memory.Store {
	return a.memory
}

func (a *Agent) Subagents() *SubagentManager {
	return a.subagents
}

// SwitchSession swaps the active session (e.g. /new or /resume).
func (a *Agent) SwitchSession(sess *session.Session) {
	a.mu.Lock()
	defer a.mu.Unlock()
	a.sess = sess
	a.memorySnapshot = a.memory.RenderSystemPrompt()
}

// SetModel updates the active provider/model for the main agent and future subagents.
func (a *Agent) SetModel(spec string) error {
	a.mu.Lock()
	defer a.mu.Unlock()
	nextCfg := a.cfg
	nextCfg.ApplyModelSpec(spec)
	prov, err := llm.NewProvider(nextCfg)
	if err != nil {
		return err
	}
	a.cfg = nextCfg
	a.provider = prov
	if a.sess != nil {
		_ = a.sess.SetModel(nextCfg.Provider, nextCfg.Model)
	}
	return nil
}

// UpdateConfig applies new settings live (provider, model, keys, compaction, workdir, MCP servers).
func (a *Agent) UpdateConfig(next config.Config) error {
	next.ResolveDefaults()
	prov, err := llm.NewProvider(next)
	if err != nil {
		return err
	}

	a.mu.Lock()
	oldMCP := a.mcpMgr
	a.cfg = next
	a.provider = prov
	a.mcpMgr = mcp.NewManager(next.MCPServers)
	if a.sess != nil {
		_ = a.sess.SetModel(next.Provider, next.Model)
	}
	a.mu.Unlock()

	if oldMCP != nil {
		oldMCP.Close()
	}
	return nil
}

// QueueSteering enqueues a steering message to be injected at the next step boundary.
func (a *Agent) QueueSteering(msg string) {
	a.steerMu.Lock()
	a.steerQueue = append(a.steerQueue, msg)
	a.steerMu.Unlock()
}

func (a *Agent) drainSteering() []string {
	a.steerMu.Lock()
	defer a.steerMu.Unlock()
	if len(a.steerQueue) == 0 {
		return nil
	}
	out := a.steerQueue
	a.steerQueue = nil
	return out
}

func (a *Agent) queueNotice(note string) {
	a.noticeMu.Lock()
	a.notices = append(a.notices, note)
	a.noticeMu.Unlock()
}

func (a *Agent) drainNotices() []string {
	a.noticeMu.Lock()
	defer a.noticeMu.Unlock()
	if len(a.notices) == 0 {
		return nil
	}
	out := a.notices
	a.notices = nil
	return out
}

// Compact manually triggers truncation-based compaction on the active session.
func (a *Agent) Compact() (int, int, error) {
	a.mu.Lock()
	sess := a.sess
	keep := a.cfg.KeepRecentMessages
	a.mu.Unlock()
	return sess.Compact(keep)
}

// buildSystemPrompt returns a deterministic, session-static system prompt so
// Anthropic and OpenAI prompt caches remain warm across turns, compaction, and
// forked subagents. Dynamic notices (like compaction or subagent framing) are
// placed in messages rather than mutating this prefix.
func (a *Agent) buildSystemPrompt() string {
	var b strings.Builder
	fmt.Fprintf(&b, "You are a concise, capable coding agent working in %s.\n", a.cfg.WorkDir)
	b.WriteString("All actions go through the single `codemode` JavaScript tool (files, bash, memory, full-history search, MCP, and background subagents).\n")
	b.WriteString("Prefer batching multiple reads/searches inside one `codemode` snippet and returning only the filtered result.\n")
	b.WriteString("For parallel or long-running work, spawn a background subagent with `subagents.spawn(name, prompt)` so you can keep talking to the user, and steer it anytime with `subagents.steer(name, msg)`.\n")
	b.WriteString("When older session turns are truncated, a `[COMPACTION NOTICE]` appears at the start of the active transcript — use `history.search(query)` or `history.get(start, end)` to inspect the full uncompacted log before assuming prior details.\n\n")
	if a.mcpMgr != nil {
		if names := a.mcpMgr.ServerNames(); len(names) > 0 {
			fmt.Fprintf(&b, "Configured MCP servers (query on demand via `mcp.tools(server)` / `mcp.call(server, tool, args)`): %s.\n\n", strings.Join(names, ", "))
		}
	}
	b.WriteString(a.memorySnapshot)
	return b.String()
}

// Send runs a full assistant turn (streaming text + executing codemode tool calls until done).
func (a *Agent) Send(ctx context.Context, userText string, onEvent func(Event)) (string, error) {
	emit := func(ev Event) {
		ev.SessionID = a.sess.Meta().ID
		if onEvent != nil {
			onEvent(ev)
		}
	}

	// Prepend any background subagent updates for the main agent.
	if !a.isSubagent {
		if notes := a.drainNotices(); len(notes) > 0 {
			userText = "[Background subagent updates]\n" + strings.Join(notes, "\n") + "\n\n" + userText
		}
	}

	if _, err := a.sess.Append(llm.Message{
		Role:    llm.RoleUser,
		Content: userText,
	}); err != nil {
		return "", err
	}

	return a.runLoop(ctx, emit)
}

func (a *Agent) runLoop(ctx context.Context, emit func(Event)) (string, error) {
	a.mu.Lock()
	cfg := a.cfg
	prov := a.provider
	sess := a.sess
	a.mu.Unlock()

	var subAPI codemode.SubagentAPI
	if !a.isSubagent && a.subagents != nil {
		subAPI = a.subagents
	}
	env := &codemode.Env{
		WorkDir:   cfg.WorkDir,
		Memory:    a.memory,
		Session:   sess,
		Subagents: subAPI,
		MCP:       a.mcpMgr,
	}
	// Keep the tool schema byte-identical between main agent and forked subagents
	// so forked subagents share the parent's prompt cache prefix.
	tools := []llm.ToolSpec{codemode.ToolSpec(true)}
	systemPrompt := a.buildSystemPrompt()

	var lastAssistantText string
	var totalUsage llm.Usage

	for step := 0; step < cfg.MaxStepsPerTurn; step++ {
		if err := ctx.Err(); err != nil {
			return lastAssistantText, err
		}

		// Auto-compact via truncation when active window approaches context limit.
		stats := sess.Stats()
		threshold := (cfg.ContextLimit * 3) / 4
		if threshold > 0 && stats.EstimatedTokens >= threshold {
			if compactedBefore, archived, err := sess.Compact(cfg.KeepRecentMessages); err == nil && archived > 0 {
				emit(Event{
					Type:      EventCompacted,
					Archived:  archived,
					Compacted: compactedBefore,
				})
			}
		}

		req := llm.Request{
			Model:     cfg.Model,
			System:    systemPrompt,
			Messages:  sess.ActiveMessages(),
			Tools:     tools,
			MaxTokens: cfg.MaxTokens,
		}

		resp, err := prov.Stream(ctx, req, func(se llm.StreamEvent) {
			if se.TextDelta != "" {
				emit(Event{Type: EventTextDelta, Text: se.TextDelta})
			}
		})
		if err != nil {
			emit(Event{Type: EventError, Text: err.Error(), IsError: true})
			return lastAssistantText, err
		}

		totalUsage.InputTokens += resp.Usage.InputTokens
		totalUsage.OutputTokens += resp.Usage.OutputTokens
		totalUsage.CacheWriteTokens += resp.Usage.CacheWriteTokens
		totalUsage.CacheReadTokens += resp.Usage.CacheReadTokens

		if _, err := sess.Append(resp.Message); err != nil {
			return lastAssistantText, err
		}
		if resp.Message.Content != "" {
			lastAssistantText = resp.Message.Content
		}

		if len(resp.Message.ToolCalls) == 0 {
			// Check if any steering arrived while we were generating the final message.
			if steered := a.drainSteering(); len(steered) > 0 {
				for _, s := range steered {
					_, _ = sess.Append(llm.Message{
						Role:    llm.RoleUser,
						Content: "[Steering] " + s,
					})
				}
				continue
			}
			u := totalUsage
			emit(Event{Type: EventTurnDone, Text: lastAssistantText, Usage: &u})
			return lastAssistantText, nil
		}

		for _, tc := range resp.Message.ToolCalls {
			var args struct {
				Code      string `json:"code"`
				TimeoutMs int    `json:"timeout_ms"`
			}
			_ = json.Unmarshal(tc.Arguments, &args)

			emit(Event{
				Type:       EventToolStart,
				ToolCallID: tc.ID,
				Code:       args.Code,
			})

			var output string
			var isErr bool
			if tc.Name != codemode.ToolName {
				output = fmt.Sprintf("error: unknown tool %q; only %q is available", tc.Name, codemode.ToolName)
				isErr = true
			} else {
				timeout := time.Duration(args.TimeoutMs) * time.Millisecond
				res, runErr := env.Run(ctx, args.Code, timeout)
				output = res
				if runErr != nil {
					isErr = true
				}
			}

			emit(Event{
				Type:       EventToolEnd,
				ToolCallID: tc.ID,
				Code:       args.Code,
				Output:     output,
				IsError:    isErr,
			})

			if _, err := sess.Append(llm.Message{
				Role:       llm.RoleTool,
				ToolCallID: tc.ID,
				ToolName:   tc.Name,
				Content:    output,
				IsError:    isErr,
			}); err != nil {
				return lastAssistantText, err
			}
		}

		// Inject any steering messages right after tool results so mid-run steering takes effect immediately.
		if steered := a.drainSteering(); len(steered) > 0 {
			for _, s := range steered {
				_, _ = sess.Append(llm.Message{
					Role:    llm.RoleUser,
					Content: "[Steering] " + s,
				})
			}
		}
	}

	u := totalUsage
	emit(Event{Type: EventTurnDone, Text: lastAssistantText, Usage: &u})
	return lastAssistantText, fmt.Errorf("reached max steps per turn (%d)", cfg.MaxStepsPerTurn)
}
