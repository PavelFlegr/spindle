package codemode

import (
	"context"
	"strings"
	"testing"
	"time"

	"github.com/PavelFlegr/spindle/internal/llm"
	"github.com/PavelFlegr/spindle/internal/memory"
	"github.com/PavelFlegr/spindle/internal/session"
)

func TestSandboxToolsMemoryHistoryAndTimeout(t *testing.T) {
	workDir := t.TempDir()
	mem, err := memory.NewStore(t.TempDir())
	if err != nil {
		t.Fatalf("memory.NewStore: %v", err)
	}
	sessStore, err := session.NewStore(t.TempDir())
	if err != nil {
		t.Fatalf("session.NewStore: %v", err)
	}
	sess, err := sessStore.Create("openai", "gpt-4.1", "", "", "")
	if err != nil {
		t.Fatalf("sessStore.Create: %v", err)
	}
	_, _ = sess.Append(llm.Message{Role: llm.RoleUser, Content: "remember needle_in_history"})

	env := &Env{
		WorkDir: workDir,
		Memory:  mem,
		Session: sess,
	}

	out, err := env.Run(context.Background(), `
		write("hello.txt", "line one\nline two\n");
		edit("hello.txt", "line two", "line TWO");
		const r = read("hello.txt");
		const g = grep("TWO", ".");
		memory.add("memory", "uses goja sandbox");
		const h = history.search("needle_in_history");
		const p = parallel([
			{fn: "read", args: ["hello.txt"]},
			{fn: "bash", args: ["echo hi"]}
		]);
		return {
			hasTwo: r.content.includes("line TWO"),
			grepCount: g.length,
			memEntries: memory.read("memory").entries.length,
			historyHits: h.length,
			bashOut: p[1].stdout.trim()
		};
	`, 5*time.Second)
	if err != nil {
		t.Fatalf("env.Run failed: %v\nout=%s", err, out)
	}
	for _, want := range []string{`"hasTwo": true`, `"grepCount": 1`, `"memEntries": 1`, `"historyHits": 1`, `"bashOut": "hi"`} {
		if !strings.Contains(out, want) {
			t.Fatalf("expected %s in output:\n%s", want, out)
		}
	}

	// Infinite loop must be interrupted by timeout.
	_, err = env.Run(context.Background(), `while (true) {}`, 100*time.Millisecond)
	if err == nil {
		t.Fatalf("expected timeout error on infinite loop")
	}
}
