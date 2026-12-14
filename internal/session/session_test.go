package session

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/PavelFlegr/spindle/internal/llm"
)

func TestCompactionTruncatesAndPreservesFullSearch(t *testing.T) {
	store, err := NewStore(t.TempDir())
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	s, err := store.Create("openai", "gpt-4.1", "", "", "")
	if err != nil {
		t.Fatalf("Create: %v", err)
	}

	// Turn 0: user + assistant tool_call + tool result + assistant answer
	_, _ = s.Append(llm.Message{Role: llm.RoleUser, Content: "Check the secret_codeword_alpha in config"})
	_, _ = s.Append(llm.Message{
		Role: llm.RoleAssistant,
		ToolCalls: []llm.ToolCall{{
			ID:        "tc1",
			Name:      "codemode",
			Arguments: json.RawMessage(`{"code":"return read('cfg')"}`),
		}},
	})
	_, _ = s.Append(llm.Message{Role: llm.RoleTool, ToolCallID: "tc1", ToolName: "codemode", Content: "secret_codeword_alpha=42"})
	_, _ = s.Append(llm.Message{Role: llm.RoleAssistant, Content: "Found it: 42."})

	// Later turns
	for i := 0; i < 6; i++ {
		_, _ = s.Append(llm.Message{Role: llm.RoleUser, Content: "Follow-up question"})
		_, _ = s.Append(llm.Message{Role: llm.RoleAssistant, Content: "Follow-up answer"})
	}

	boundary, archived, err := s.Compact(4)
	if err != nil {
		t.Fatalf("Compact: %v", err)
	}
	if archived == 0 || boundary == 0 {
		t.Fatalf("expected compaction to archive older turns, got boundary=%d archived=%d", boundary, archived)
	}

	active := s.ActiveMessages()
	// First active message is the compaction notice; second must be a user message (never an orphan tool result).
	if len(active) < 2 || !strings.Contains(active[0].Content, "COMPACTION NOTICE") {
		t.Fatalf("expected compaction notice at active[0], got %+v", active)
	}
	if active[1].Role != llm.RoleUser {
		t.Fatalf("expected cut aligned to user message, got role=%s", active[1].Role)
	}

	// Full history search still finds the archived codeword.
	hits := s.Search("secret_codeword_alpha", "", 10)
	if len(hits) < 2 {
		t.Fatalf("expected at least 2 archived hits, got %+v", hits)
	}
	if !hits[0].Archived {
		t.Fatalf("expected hit to be marked archived: %+v", hits[0])
	}

	// Reload from disk preserves compaction boundary and full entries.
	reloaded, err := store.Load(s.Meta().ID)
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	if reloaded.Meta().CompactedBefore != boundary || len(reloaded.Entries()) != len(s.Entries()) {
		t.Fatalf("reload mismatch: meta=%+v entries=%d", reloaded.Meta(), len(reloaded.Entries()))
	}
}

func TestCompactToTargetRespectsBudgetAndMinimum(t *testing.T) {
	store, err := NewStore(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	s, err := store.Create("openai", "test", "", "", "")
	if err != nil {
		t.Fatal(err)
	}
	for i := 0; i < 6; i++ {
		role := llm.RoleUser
		if i%2 != 0 {
			role = llm.RoleAssistant
		}
		if _, err := s.Append(llm.Message{Role: role, Content: "abcd"}); err != nil {
			t.Fatal(err)
		}
	}
	for _, target := range []int{100, 6} {
		if cut, n, err := s.CompactToTarget(target, 3); err != nil || cut != 0 || n != 0 {
			t.Fatalf("target %d should fit, got cut=%d archived=%d err=%v", target, cut, n, err)
		}
	}
	// Index 3 is an assistant reply. Aligning forward to 4 would leave only two messages.
	if cut, n, err := s.CompactToTarget(1, 3); err != nil || cut != 2 || n != 2 {
		t.Fatalf("expected two complete turns retained, got cut=%d archived=%d err=%v", cut, n, err)
	}
}

func TestRevertPersistsAcrossReload(t *testing.T) {
	store, err := NewStore(t.TempDir())
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}
	s, err := store.Create("openai", "gpt-4.1", "", "", "")
	if err != nil {
		t.Fatalf("Create: %v", err)
	}
	_, _ = s.Append(llm.Message{Role: llm.RoleUser, Content: "first prompt"})
	_, _ = s.Append(llm.Message{Role: llm.RoleAssistant, Content: "first answer"})
	_, _ = s.Append(llm.Message{Role: llm.RoleUser, Content: "second prompt"})
	_, _ = s.Append(llm.Message{Role: llm.RoleAssistant, Content: "second answer"})

	prompt, err := s.RevertTo(2)
	if err != nil {
		t.Fatalf("RevertTo: %v", err)
	}
	if prompt != "second prompt" {
		t.Fatalf("got prompt %q, want %q", prompt, "second prompt")
	}
	if len(s.Entries()) != 2 {
		t.Fatalf("expected 2 remaining entries, got %d", len(s.Entries()))
	}

	reloaded, err := store.Load(s.Meta().ID)
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	if len(reloaded.Entries()) != 2 || reloaded.Entries()[1].Message.Content != "first answer" {
		t.Fatalf("unexpected reloaded entries after revert: %+v", reloaded.Entries())
	}
}
