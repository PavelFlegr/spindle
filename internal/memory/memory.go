package memory

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"syscall"
	"unicode/utf8"
)

const (
	TargetMemory = "memory"
	TargetUser   = "user"

	DefaultMemoryLimit = 2200
	DefaultUserLimit   = 1375
)

// Store manages Hermes-equivalent persistent MEMORY.md and USER.md files
// with character budgets and file locking.
type Store struct {
	dir         string
	memoryLimit int
	userLimit   int
	mu          sync.Mutex
}

// Snapshot summarizes one memory file's state.
type Snapshot struct {
	Target  string   `json:"target"`
	Entries []string `json:"entries"`
	Raw     string   `json:"raw"`
	Chars   int      `json:"chars"`
	Limit   int      `json:"limit"`
	Percent int      `json:"percent"`
}

func NewStore(dir string) (*Store, error) {
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return nil, fmt.Errorf("memory: create dir: %w", err)
	}
	return &Store{
		dir:         dir,
		memoryLimit: DefaultMemoryLimit,
		userLimit:   DefaultUserLimit,
	}, nil
}

func (s *Store) filePath(target string) (string, int, error) {
	switch strings.ToLower(strings.TrimSpace(target)) {
	case TargetMemory:
		return filepath.Join(s.dir, "MEMORY.md"), s.memoryLimit, nil
	case TargetUser:
		return filepath.Join(s.dir, "USER.md"), s.userLimit, nil
	default:
		return "", 0, fmt.Errorf("unknown memory target %q (expected %q or %q)", target, TargetMemory, TargetUser)
	}
}

func (s *Store) withLock(path string, fn func() error) error {
	s.mu.Lock()
	defer s.mu.Unlock()

	lockPath := path + ".lock"
	f, err := os.OpenFile(lockPath, os.O_CREATE|os.O_RDWR, 0o600)
	if err != nil {
		return err
	}
	defer f.Close()

	if err := syscall.Flock(int(f.Fd()), syscall.LOCK_EX); err != nil {
		return err
	}
	defer syscall.Flock(int(f.Fd()), syscall.LOCK_UN)

	return fn()
}

func parseEntries(raw string) []string {
	var entries []string
	for _, line := range strings.Split(raw, "\n") {
		trimmed := strings.TrimSpace(line)
		if trimmed == "" {
			continue
		}
		trimmed = strings.TrimPrefix(trimmed, "- ")
		entries = append(entries, strings.TrimSpace(trimmed))
	}
	return entries
}

func formatEntries(entries []string) string {
	if len(entries) == 0 {
		return ""
	}
	var b strings.Builder
	for _, e := range entries {
		clean := strings.ReplaceAll(strings.TrimSpace(e), "\n", " ")
		if clean == "" {
			continue
		}
		b.WriteString("- ")
		b.WriteString(clean)
		b.WriteByte('\n')
	}
	return b.String()
}

func buildSnapshot(target string, entries []string, limit int) Snapshot {
	raw := formatEntries(entries)
	chars := utf8.RuneCountInString(raw)
	pct := 0
	if limit > 0 {
		pct = (chars * 100) / limit
	}
	return Snapshot{
		Target:  target,
		Entries: entries,
		Raw:     raw,
		Chars:   chars,
		Limit:   limit,
		Percent: pct,
	}
}

// Read returns the current snapshot for "memory" or "user".
func (s *Store) Read(target string) (Snapshot, error) {
	path, limit, err := s.filePath(target)
	if err != nil {
		return Snapshot{}, err
	}
	var snap Snapshot
	err = s.withLock(path, func() error {
		entries, err := readEntriesUnlocked(path)
		if err != nil {
			return err
		}
		snap = buildSnapshot(target, entries, limit)
		return nil
	})
	return snap, err
}

// Add appends a new entry to the target memory file if it fits within the char budget.
func (s *Store) Add(target, content string) (Snapshot, error) {
	content = strings.TrimSpace(content)
	if content == "" {
		return Snapshot{}, fmt.Errorf("memory content cannot be empty")
	}
	path, limit, err := s.filePath(target)
	if err != nil {
		return Snapshot{}, err
	}
	var snap Snapshot
	err = s.withLock(path, func() error {
		entries, err := readEntriesUnlocked(path)
		if err != nil {
			return err
		}
		entries = append(entries, content)
		raw := formatEntries(entries)
		if chars := utf8.RuneCountInString(raw); chars > limit {
			return fmt.Errorf("memory %s budget exceeded (%d/%d chars); use replace or remove to consolidate", target, chars, limit)
		}
		if err := writeAtomic(path, raw); err != nil {
			return err
		}
		snap = buildSnapshot(target, entries, limit)
		return nil
	})
	return snap, err
}

// Replace finds the unique entry containing oldText and replaces it with newText.
func (s *Store) Replace(target, oldText, newText string) (Snapshot, error) {
	oldText = strings.TrimSpace(oldText)
	newText = strings.TrimSpace(newText)
	if oldText == "" || newText == "" {
		return Snapshot{}, fmt.Errorf("oldText and newText must be non-empty")
	}
	path, limit, err := s.filePath(target)
	if err != nil {
		return Snapshot{}, err
	}
	var snap Snapshot
	err = s.withLock(path, func() error {
		entries, err := readEntriesUnlocked(path)
		if err != nil {
			return err
		}
		idx, err := findUniqueEntry(entries, oldText)
		if err != nil {
			return err
		}
		entries[idx] = newText
		raw := formatEntries(entries)
		if chars := utf8.RuneCountInString(raw); chars > limit {
			return fmt.Errorf("memory %s budget exceeded (%d/%d chars); shorten replacement", target, chars, limit)
		}
		if err := writeAtomic(path, raw); err != nil {
			return err
		}
		snap = buildSnapshot(target, entries, limit)
		return nil
	})
	return snap, err
}

// Remove deletes the unique entry containing oldText.
func (s *Store) Remove(target, oldText string) (Snapshot, error) {
	oldText = strings.TrimSpace(oldText)
	if oldText == "" {
		return Snapshot{}, fmt.Errorf("oldText must be non-empty")
	}
	path, limit, err := s.filePath(target)
	if err != nil {
		return Snapshot{}, err
	}
	var snap Snapshot
	err = s.withLock(path, func() error {
		entries, err := readEntriesUnlocked(path)
		if err != nil {
			return err
		}
		idx, err := findUniqueEntry(entries, oldText)
		if err != nil {
			return err
		}
		entries = append(entries[:idx], entries[idx+1:]...)
		raw := formatEntries(entries)
		if err := writeAtomic(path, raw); err != nil {
			return err
		}
		snap = buildSnapshot(target, entries, limit)
		return nil
	})
	return snap, err
}

// SetRaw replaces the full contents of a memory file (used by GUI editor).
func (s *Store) SetRaw(target, rawText string) (Snapshot, error) {
	path, limit, err := s.filePath(target)
	if err != nil {
		return Snapshot{}, err
	}
	var snap Snapshot
	err = s.withLock(path, func() error {
		entries := parseEntries(rawText)
		raw := formatEntries(entries)
		if chars := utf8.RuneCountInString(raw); chars > limit {
			return fmt.Errorf("memory %s budget exceeded (%d/%d chars)", target, chars, limit)
		}
		if err := writeAtomic(path, raw); err != nil {
			return err
		}
		snap = buildSnapshot(target, entries, limit)
		return nil
	})
	return snap, err
}

// RenderSystemPrompt produces a Hermes-style frozen snapshot for the system prompt.
func (s *Store) RenderSystemPrompt() string {
	memSnap, _ := s.Read(TargetMemory)
	userSnap, _ := s.Read(TargetUser)

	var b strings.Builder
	b.WriteString("## Persistent Memory\n\n")
	fmt.Fprintf(&b, "### MEMORY (%d%% — %d/%d chars)\n", memSnap.Percent, memSnap.Chars, memSnap.Limit)
	if memSnap.Raw == "" {
		b.WriteString("(empty)\n")
	} else {
		b.WriteString(memSnap.Raw)
	}
	fmt.Fprintf(&b, "\n### USER PROFILE (%d%% — %d/%d chars)\n", userSnap.Percent, userSnap.Chars, userSnap.Limit)
	if userSnap.Raw == "" {
		b.WriteString("(empty)\n")
	} else {
		b.WriteString(userSnap.Raw)
	}
	b.WriteString("\nUse `memory.add(target, text)`, `memory.replace(target, oldText, newText)`, `memory.remove(target, oldText)`, or `memory.read(target)` inside codemode to maintain durable facts (`target`: `\"memory\"` for environment/project facts, `\"user\"` for user preferences).\n")
	return b.String()
}

func readEntriesUnlocked(path string) ([]string, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		if os.IsNotExist(err) {
			return nil, nil
		}
		return nil, err
	}
	return parseEntries(string(data)), nil
}

func findUniqueEntry(entries []string, needle string) (int, error) {
	match := -1
	count := 0
	for i, e := range entries {
		if strings.Contains(e, needle) {
			match = i
			count++
		}
	}
	if count == 0 {
		return -1, fmt.Errorf("no memory entry matches %q", needle)
	}
	if count > 1 {
		return -1, fmt.Errorf("%d memory entries match %q; provide a more specific substring", count, needle)
	}
	return match, nil
}

func writeAtomic(path, content string) error {
	tmp := path + ".tmp"
	if err := os.WriteFile(tmp, []byte(content), 0o600); err != nil {
		return err
	}
	return os.Rename(tmp, path)
}
