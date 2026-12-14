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
	EventThinkingDelta  EventType = "thinking_delta"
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
	notices  map[string][]string

	// Optional broadcast listener for asynchronous subagent events.
	eventMu sync.RWMutex
	onAsync func(Event)
}

// New creates a main Agent bound to a session, memory store, MCP manager, and subagent manager.
func New(cfg config.Config, provider llm.Provider, sessions *session.Store, sess *session.Session, mem *memory.Store) *Agent {
	a := &Agent{
		cfg:            cfg,
		notices:        make(map[string][]string),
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
	a.mu.Lock()
	mgr := a.mcpMgr
	a.mu.Unlock()
	if mgr != nil {
		mgr.Close()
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
	return a.cfg.Clone()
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

// SessionConfig restores saved model selection without carrying credentials
// or an endpoint override across providers.
func SessionConfig(cfg config.Config, meta session.Meta) config.Config {
	if meta.Provider != "" && meta.Provider != cfg.Provider {
		cfg.Provider = meta.Provider
		cfg.APIKey = ""
		cfg.BaseURL = ""
	}
	if meta.Model != "" {
		cfg.Model = meta.Model
	}
	return cfg
}

// SwitchSession swaps the active session (e.g. /new or /resume).
func (a *Agent) SwitchSession(sess *session.Session) error {
	a.mu.Lock()
	defer a.mu.Unlock()
	next := SessionConfig(a.cfg, sess.Meta())
	if next.Provider != a.cfg.Provider {
		prov, err := llm.NewProvider(next)
		if err != nil {
			return err
		}
		a.provider = prov
	}
	a.cfg = next
	a.sess = sess
	a.memorySnapshot = a.memory.RenderSystemPrompt()
	return nil
}

// SetModel updates the active provider/model for the main agent and future subagents.
func (a *Agent) SetModel(spec string) error {
	a.mu.Lock()
	defer a.mu.Unlock()
	nextCfg := a.cfg.Clone()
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
	next = next.Clone()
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

func (a *Agent) queueNotice(sessionID, note string) {
	a.noticeMu.Lock()
	a.notices[sessionID] = append(a.notices[sessionID], note)
	a.noticeMu.Unlock()
}

func (a *Agent) drainNotices(sessionID string) []string {
	a.noticeMu.Lock()
	defer a.noticeMu.Unlock()
	out := a.notices[sessionID]
	delete(a.notices, sessionID)
	return out
}

// ContextUsage returns (currentContextTokens, maxContextTokens) for the active session.
func (a *Agent) ContextUsage() (int, int) {
	a.mu.Lock()
	sess := a.sess
	maxCtx := a.cfg.EffectiveContextLimit()
	sysOverhead := (len(a.buildSystemPrompt()) + len(codemode.ToolSpec(true).Description)) / 4
	a.mu.Unlock()
	if sess == nil {
		return 0, maxCtx
	}
	return sess.CurrentContextTokens(sysOverhead), maxCtx
}

// RevertTo rewinds the active session to just before the user prompt at index
// and returns that prompt's text so the user can edit and rerun from that point.
func (a *Agent) RevertTo(index int) (string, error) {
	a.mu.Lock()
	sess := a.sess
	a.mu.Unlock()
	if sess == nil {
		return "", fmt.Errorf("no active session")
	}
	prompt, err := sess.RevertTo(index)
	if err != nil {
		return "", err
	}
	a.drainNotices(sess.Meta().ID)
	return prompt, nil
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
	b.WriteString("IMPORTANT — use `codemode` as a programmable batch runtime, NOT as a one-command-per-turn bash wrapper:\n")
	b.WriteString("- Chain multiple `find`, `grep`, `read`, `edit`, and `bash` calls in a SINGLE JS snippet, filter/aggregate outputs in JS, and `return` only the compact summary you need.\n")
	b.WriteString("- Use `read`/`ls`/`find`/`grep`/`edit` for file inspection and edits instead of shelling out to `cat`/`ls`/`grep`/`sed`; reserve `bash` for builds, tests, git, and external CLIs.\n")
	b.WriteString("- Use `parallel([...])` to run independent reads, greps, or commands concurrently in one turn.\n")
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

// A turn and any workers it spawns stay bound to the session that started it.
type turnSnapshot struct {
	sess           *session.Session
	cfg            config.Config
	prov           llm.Provider
	mcpMgr         *mcp.Manager
	systemPrompt   string
	memorySnapshot string
}

func (a *Agent) snapshot() turnSnapshot {
	a.mu.Lock()
	defer a.mu.Unlock()
	return turnSnapshot{
		sess:           a.sess,
		cfg:            a.cfg,
		prov:           a.provider,
		mcpMgr:         a.mcpMgr,
		systemPrompt:   a.buildSystemPrompt(),
		memorySnapshot: a.memorySnapshot,
	}
}

// Send runs a full assistant turn (streaming text + executing codemode tool calls until done).
func (a *Agent) Send(ctx context.Context, userText string, onEvent func(Event)) (string, error) {
	turn := a.snapshot()
	sessionID := turn.sess.Meta().ID
	emit := func(ev Event) {
		ev.SessionID = sessionID
		if onEvent != nil {
			onEvent(ev)
		}
	}

	// Prepend any background subagent updates for the main agent.
	if !a.isSubagent {
		if notes := a.drainNotices(sessionID); len(notes) > 0 {
			userText = "[Background subagent updates]\n" + strings.Join(notes, "\n") + "\n\n" + userText
		}
	}

	if _, err := turn.sess.Append(llm.Message{
		Role:    llm.RoleUser,
		Content: userText,
	}); err != nil {
		return "", err
	}

	return a.runLoop(ctx, turn, emit)
}

func (a *Agent) runLoop(ctx context.Context, turn turnSnapshot, emit func(Event)) (string, error) {
	sess, cfg, prov := turn.sess, turn.cfg, turn.prov
	var subAPI codemode.SubagentAPI
	if !a.isSubagent && a.subagents != nil {
		subAPI = &SubagentManager{workerRegistry: a.subagents.workerRegistry, turn: &turn}
	}
	env := &codemode.Env{
		WorkDir:   cfg.WorkDir,
		Memory:    a.memory,
		Session:   sess,
		Subagents: subAPI,
		MCP:       turn.mcpMgr,
	}
	// Keep the tool schema byte-identical between main agent and forked subagents
	// so forked subagents share the parent's prompt cache prefix.
	tools := []llm.ToolSpec{codemode.ToolSpec(true)}
	systemPrompt := turn.systemPrompt
	baseOverheadTokens := (len(systemPrompt) + len(tools[0].Description)) / 4

	var lastAssistantText string
	var totalUsage llm.Usage

	for step := 0; step < cfg.MaxStepsPerTurn; step++ {
		if err := ctx.Err(); err != nil {
			return lastAssistantText, err
		}

		// Automatic compaction based on current context vs active model's max context:
		// trigger at 80% of EffectiveContextLimit and compact down to ~50%.
		maxCtx := cfg.EffectiveContextLimit()
		if maxCtx > 0 {
			currentCtx := sess.CurrentContextTokens(baseOverheadTokens)
			triggerAt := (maxCtx * 4) / 5
			if currentCtx >= triggerAt {
				targetTokens := maxCtx/2 - baseOverheadTokens
				if targetTokens < 2048 {
					targetTokens = 2048
				}
				minKeep := cfg.KeepRecentMessages
				if minKeep < 2 {
					minKeep = 2
				}
				if compactedBefore, archived, err := sess.CompactToTarget(targetTokens, minKeep); err == nil && archived > 0 {
					emit(Event{
						Type:      EventCompacted,
						Archived:  archived,
						Compacted: compactedBefore,
					})
				}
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
			if se.ThinkingDelta != "" {
				emit(Event{Type: EventThinkingDelta, Text: se.ThinkingDelta})
			}
			if se.TextDelta != "" {
				emit(Event{Type: EventTextDelta, Text: se.TextDelta})
			}
		})
		if err != nil {
			// Defensive fallback: if the provider rejected the prompt for exceeding
			// context length, compact once and retry this step automatically.
			if isContextLengthError(err) {
				targetTokens := cfg.EffectiveContextLimit() / 3
				if compactedBefore, archived, cErr := sess.CompactToTarget(targetTokens, 2); cErr == nil && archived > 0 {
					emit(Event{
						Type:      EventCompacted,
						Archived:  archived,
						Compacted: compactedBefore,
					})
					continue
				}
			}
			emit(Event{Type: EventError, Text: err.Error(), IsError: true})
			return lastAssistantText, err
		}

		promptTokens := resp.Usage.TotalPromptTokens()
		if promptTokens > 0 {
			sess.RecordPromptTokens(promptTokens)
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

func isContextLengthError(err error) bool {
	if err == nil {
		return false
	}
	msg := strings.ToLower(err.Error())
	return strings.Contains(msg, "context_length_exceeded") ||
		strings.Contains(msg, "maximum context length") ||
		strings.Contains(msg, "prompt is too long") ||
		strings.Contains(msg, "too many tokens")
}
