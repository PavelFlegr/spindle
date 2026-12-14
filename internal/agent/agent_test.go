package agent

import (
	"context"
	"encoding/json"
	"strings"
	"sync"
	"testing"
	"testing/synctest"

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

	// Keep the transcript itself above the 5,000-token target after the trigger fires.
	for i := 0; i < 6; i++ {
		_, _ = sess.Append(llm.Message{Role: llm.RoleUser, Content: strings.Repeat("earlier context ", 160)})
		_, _ = sess.Append(llm.Message{Role: llm.RoleAssistant, Content: strings.Repeat("earlier reply ", 160)})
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

func newScriptAgent(t *testing.T, prov *scriptProvider) *Agent {
	t.Helper()
	mem, err := memory.NewStore(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	store, err := session.NewStore(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	cfg := config.Config{Provider: "mock", Model: "first", WorkDir: t.TempDir(), MaxStepsPerTurn: 5}
	sess, err := store.Create(cfg.Provider, cfg.Model, "", "", "")
	if err != nil {
		t.Fatal(err)
	}
	return New(cfg, prov, store, sess, mem)
}

func TestMidTurnSteeringDoesNotReplayPrompt(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		prov := &scriptProvider{}
		ag := newScriptAgent(t, prov)
		defer ag.Close()
		var prompts []string
		prov.handler = func(req llm.Request) llm.Response {
			prompts = append(prompts, req.Messages[len(req.Messages)-1].Content)
			if len(prompts) == 1 {
				if _, err := ag.Subagents().Steer("worker", "use JSON"); err != nil {
					t.Error(err)
				}
			}
			return llm.Response{Message: llm.Message{Role: llm.RoleAssistant, Content: "ok"}}
		}
		if _, err := ag.Subagents().Spawn("worker", "inspect files"); err != nil {
			t.Fatal(err)
		}
		// Wait until the worker has handled even the stale wake notification.
		synctest.Wait()
		if len(prompts) != 2 || !strings.HasSuffix(prompts[0], "inspect files") || prompts[1] != "[Steering] use JSON" {
			t.Fatalf("unexpected requests: %q", prompts)
		}
		if w := ag.Subagents().List()[0]; w.Turns != 1 || w.Status != "idle" {
			t.Fatalf("unexpected worker: %+v", w)
		}
		if _, err := ag.Subagents().Steer("worker", "next task"); err != nil {
			t.Fatal(err)
		}
		synctest.Wait()
		if len(prompts) != 3 || prompts[2] != "next task" {
			t.Fatalf("unexpected follow-up: %q", prompts)
		}
	})
}

func TestSwitchDuringTurnKeepsWorkersAndEventsInOriginalSession(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		prov := &scriptProvider{}
		ag := newScriptAgent(t, prov)
		defer ag.Close()
		original := ag.Session()
		other, err := ag.sessions.Create("mock", "second", "", "", "")
		if err != nil {
			t.Fatal(err)
		}
		checkEvent := func(ev Event) {
			if ev.SessionID != original.Meta().ID {
				t.Errorf("misdirected event: %+v", ev)
			}
		}
		ag.SetAsyncHandler(checkEvent)
		prov.handler = func(req llm.Request) llm.Response {
			if req.Model != "first" {
				t.Errorf("wrong model: %s", req.Model)
			}
			if req.Messages[len(req.Messages)-1].Content == "start" {
				return llm.Response{Message: llm.Message{Role: llm.RoleAssistant, ToolCalls: []llm.ToolCall{{
					ID: "spawn", Name: codemode.ToolName, Arguments: json.RawMessage(`{"code":"return subagents.spawn('worker', 'inspect')" }`),
				}}}}
			}
			return llm.Response{Message: llm.Message{Role: llm.RoleAssistant, Content: "done"}}
		}
		_, err = ag.Send(t.Context(), "start", func(ev Event) {
			checkEvent(ev)
			if ev.Type == EventToolStart {
				if err := ag.SwitchSession(other); err != nil {
					t.Fatal(err)
				}
			}
		})
		if err != nil {
			t.Fatal(err)
		}
		synctest.Wait()
		if ag.Config().Model != "second" || len(other.Entries()) != 0 || len(ag.Subagents().List()) != 0 || len(ag.drainNotices(other.Meta().ID)) != 0 {
			t.Fatal("switched session inherited original turn state or lost its saved model")
		}
		if _, err := ag.Subagents().Read("worker", 1); err == nil {
			t.Fatal("worker visible by name from other session")
		}
		if err := ag.SwitchSession(original); err != nil {
			t.Fatal(err)
		}
		workers := ag.Subagents().List()
		if len(workers) != 1 || workers[0].LastOutput != "done" || len(ag.drainNotices(original.Meta().ID)) != 1 {
			t.Fatalf("expected worker and notice in original session, got %+v", workers)
		}
	})
}

func TestSwitchRestoresSavedProviderAndModel(t *testing.T) {
	ag := newScriptAgent(t, &scriptProvider{})
	defer ag.Close()
	saved, err := ag.sessions.Create("anthropic", "claude-test", "", "", "")
	if err != nil {
		t.Fatal(err)
	}
	if err := ag.SwitchSession(saved); err != nil {
		t.Fatal(err)
	}
	turn := ag.snapshot()
	if turn.cfg.Provider != "anthropic" || turn.prov.Name() != "anthropic" || turn.cfg.Model != "claude-test" {
		t.Fatalf("restored %s/%s with %s client", turn.cfg.Provider, turn.cfg.Model, turn.prov.Name())
	}
}
