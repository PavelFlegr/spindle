package agent

import (
	"context"
	"encoding/json"
	"strings"
	"sync"
	"testing"

	"github.com/PavelFlegr/spindle/internal/codemode"
	"github.com/PavelFlegr/spindle/internal/config"
	"github.com/PavelFlegr/spindle/internal/llm"
	"github.com/PavelFlegr/spindle/internal/memory"
	"github.com/PavelFlegr/spindle/internal/session"
)

type scriptProvider struct {
	mu      sync.Mutex
	handler func(req llm.Request) llm.Response
}

func (p *scriptProvider) Name() string { return "mock" }

func (p *scriptProvider) Stream(ctx context.Context, req llm.Request, onEvent func(llm.StreamEvent)) (llm.Response, error) {
	p.mu.Lock()
	h := p.handler
	p.mu.Unlock()
	resp := h(req)
	if onEvent != nil && resp.Message.Content != "" {
		onEvent(llm.StreamEvent{TextDelta: resp.Message.Content})
	}
	return resp, nil
}

func TestMainAgentSpawnsAndSteersBackgroundSubagent(t *testing.T) {
	mem, _ := memory.NewStore(t.TempDir())
	sessStore, _ := session.NewStore(t.TempDir())
	cfg := config.Config{
		WorkDir:            t.TempDir(),
		Provider:           "mock",
		Model:              "test-model-v1",
		ContextLimit:       128000,
		KeepRecentMessages: 8,
		MaxStepsPerTurn:    10,
	}
	sess, _ := sessStore.Create(cfg.Provider, cfg.Model, "", "", "")

	var mainSystem string
	var subagentSystem string
	var subagentSawModel string
	var subagentSawSteer bool
	var subagentSawParentContext bool
	var subagentClosedParentToolCall bool
	mainCalls := 0

	// Seed prior context in the main session before spawning.
	_, _ = sess.Append(llm.Message{Role: llm.RoleUser, Content: "Project codename is ORION-9."})
	_, _ = sess.Append(llm.Message{Role: llm.RoleAssistant, Content: "Noted, ORION-9."})

	prov := &scriptProvider{
		handler: func(req llm.Request) llm.Response {
			// Verify codemode is the ONLY tool exposed.
			if len(req.Tools) != 1 || req.Tools[0].Name != codemode.ToolName {
				t.Errorf("expected only codemode tool, got %+v", req.Tools)
			}

			// Subagent requests carry the forked-subagent framing in messages, NOT in System
			// (so System + Tools + forked history stay byte-identical for prompt caching).
			isSub := false
			for _, m := range req.Messages {
				if strings.Contains(m.Content, `[Subagent "researcher" forked`) {
					isSub = true
					break
				}
			}
			if isSub {
				subagentSystem = req.System
				subagentSawModel = req.Model
				for _, m := range req.Messages {
					if strings.Contains(m.Content, "ORION-9") {
						subagentSawParentContext = true
					}
					if m.Role == llm.RoleTool && m.ToolCallID == "call_1" {
						subagentClosedParentToolCall = true
					}
				}
				last := req.Messages[len(req.Messages)-1].Content
				if strings.Contains(last, "pivot to json") {
					subagentSawSteer = true
					return llm.Response{Message: llm.Message{Role: llm.RoleAssistant, Content: "Steered: switched to JSON output."}}
				}
				return llm.Response{Message: llm.Message{Role: llm.RoleAssistant, Content: "Initial analysis complete."}}
			}

			// Main agent turn 1: spawn subagent, wait, steer, wait, return summary.
			mainSystem = req.System
			mainCalls++
			if mainCalls == 1 {
				code := `
					const w = subagents.spawn("researcher", "inspect repo");
					subagents.wait("researcher", {timeoutMs: 5000});
					subagents.steer("researcher", "pivot to json");
					const done = subagents.wait("researcher", {timeoutMs: 5000});
					return {id: w.id, status: done.status, turns: done.turns, out: done.lastOutput};
				`
				raw, _ := json.Marshal(map[string]any{"code": code})
				return llm.Response{
					Message: llm.Message{
						Role: llm.RoleAssistant,
						ToolCalls: []llm.ToolCall{{
							ID:        "call_1",
							Name:      codemode.ToolName,
							Arguments: raw,
						}},
					},
				}
			}
			return llm.Response{Message: llm.Message{Role: llm.RoleAssistant, Content: "Subagent finished and accepted steering."}}
		},
	}

	ag := New(cfg, prov, sessStore, sess, mem)
	defer ag.Subagents().StopAll()

	reply, err := ag.Send(context.Background(), "kick off background research", nil)
	if err != nil {
		t.Fatalf("Send: %v", err)
	}
	if !strings.Contains(reply, "accepted steering") {
		t.Fatalf("unexpected reply: %q", reply)
	}
	if subagentSawModel != "test-model-v1" {
		t.Fatalf("expected subagent to inherit model test-model-v1, got %q", subagentSawModel)
	}
	if !subagentSawSteer {
		t.Fatalf("expected subagent to receive steering message")
	}
	if !subagentSawParentContext {
		t.Fatalf("expected forked subagent to inherit prior main-agent conversation context")
	}
	if !subagentClosedParentToolCall {
		t.Fatalf("expected forked subagent transcript to close in-flight parent tool_call call_1")
	}
	if mainSystem == "" || mainSystem != subagentSystem {
		t.Fatalf("expected byte-identical system prompt between main agent and forked subagent for prompt caching")
	}
}

func TestAutoCompactionBasedOnContextUsage(t *testing.T) {
	mem, _ := memory.NewStore(t.TempDir())
	sessStore, _ := session.NewStore(t.TempDir())
	cfg := config.Config{
		WorkDir:            t.TempDir(),
		Provider:           "mock",
		Model:              "test-model-v1",
		ContextLimit:       10000, // auto-compact triggers at 80% (8000 tokens)
		KeepRecentMessages: 4,
		MaxStepsPerTurn:    10,
	}
	sess, _ := sessStore.Create(cfg.Provider, cfg.Model, "", "", "")

	// Seed several earlier turns.
	for i := 0; i < 6; i++ {
		_, _ = sess.Append(llm.Message{Role: llm.RoleUser, Content: strings.Repeat("earlier context ", 80)})
		_, _ = sess.Append(llm.Message{Role: llm.RoleAssistant, Content: strings.Repeat("earlier reply ", 80)})
	}
	// Simulate provider reporting 8500 prompt tokens (>= 80% of 10000 max context).
	sess.RecordPromptTokens(8500)

	var sawCompactionNotice bool
	prov := &scriptProvider{
		handler: func(req llm.Request) llm.Response {
			if len(req.Messages) > 0 && strings.Contains(req.Messages[0].Content, "COMPACTION NOTICE") {
				sawCompactionNotice = true
			}
			return llm.Response{
				Message: llm.Message{Role: llm.RoleAssistant, Content: "ok"},
				Usage:   llm.Usage{InputTokens: 3200, OutputTokens: 10},
			}
		},
	}

	ag := New(cfg, prov, sessStore, sess, mem)
	defer ag.Close()

	var compactedEvent bool
	_, err := ag.Send(context.Background(), "next question", func(ev Event) {
		if ev.Type == EventCompacted && ev.Archived > 0 {
			compactedEvent = true
		}
	})
	if err != nil {
		t.Fatalf("Send: %v", err)
	}
	if !compactedEvent {
		t.Fatalf("expected automatic compaction event when current context (8500) >= 80%% of max context (10000)")
	}
	if !sawCompactionNotice {
		t.Fatalf("expected [COMPACTION NOTICE] in messages after automatic compaction")
	}
}
