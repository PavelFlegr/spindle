package memory

import (
	"strings"
	"testing"
)

func TestStoreLifecycleAndBudget(t *testing.T) {
	st, err := NewStore(t.TempDir())
	if err != nil {
		t.Fatalf("NewStore: %v", err)
	}

	snap, err := st.Add(TargetMemory, "Workstation has RTX 5070 Ti")
	if err != nil {
		t.Fatalf("Add: %v", err)
	}
	if len(snap.Entries) != 1 || snap.Chars == 0 {
		t.Fatalf("unexpected snapshot: %+v", snap)
	}

	snap, err = st.Replace(TargetMemory, "RTX 5070", "Workstation has RTX 5070 Ti (16GB)")
	if err != nil {
		t.Fatalf("Replace: %v", err)
	}
	if !strings.Contains(snap.Raw, "16GB") {
		t.Fatalf("expected updated entry, got %q", snap.Raw)
	}

	// Budget enforcement
	huge := strings.Repeat("x", DefaultUserLimit+50)
	if _, err := st.Add(TargetUser, huge); err == nil {
		t.Fatalf("expected budget error for oversized user memory")
	}

	prompt := st.RenderSystemPrompt()
	if !strings.Contains(prompt, "RTX 5070 Ti (16GB)") || !strings.Contains(prompt, "USER PROFILE") {
		t.Fatalf("unexpected system prompt: %s", prompt)
	}

	snap, err = st.Remove(TargetMemory, "16GB")
	if err != nil {
		t.Fatalf("Remove: %v", err)
	}
	if len(snap.Entries) != 0 {
		t.Fatalf("expected empty entries after remove, got %+v", snap.Entries)
	}
}
