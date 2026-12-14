package session

import (
	"bufio"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/PavelFlegr/spindle/internal/llm"
)

// Meta stores session header information.
type Meta struct {
	ID              string    `json:"id"`
	Title           string    `json:"title"`
	Provider        string    `json:"provider"`
	Model           string    `json:"model"`
	ParentID        string    `json:"parent_id,omitempty"`
	SubagentName    string    `json:"subagent_name,omitempty"`
	CompactedBefore int       `json:"compacted_before"`
	CreatedAt       time.Time `json:"created_at"`
	UpdatedAt       time.Time `json:"updated_at"`
	MessageCount    int       `json:"message_count,omitempty"`
}

// Entry is a single persisted message in the full uncompacted session log.
type Entry struct {
	Index     int         `json:"index"`
	Timestamp time.Time   `json:"timestamp"`
	Message   llm.Message `json:"message"`
}

// SearchHit is returned by history.search over the full uncompacted session log.
type SearchHit struct {
	Index     int       `json:"index"`
	Role      llm.Role  `json:"role"`
	Timestamp time.Time `json:"timestamp"`
	Snippet   string    `json:"snippet"`
	Archived  bool      `json:"archived"`
}

// Stats summarizes full vs active session window.
type Stats struct {
	TotalMessages    int `json:"total_messages"`
	CompactedBefore  int `json:"compacted_before"`
	ActiveMessages   int `json:"active_messages"`
	EstimatedTokens  int `json:"estimated_tokens"`
	LastPromptTokens int `json:"last_prompt_tokens,omitempty"`
}

type record struct {
	Type            string    `json:"type"` // "meta", "entry", "compact", "revert"
	Meta            *Meta     `json:"meta,omitempty"`
	Entry           *Entry    `json:"entry,omitempty"`
	CompactedBefore int       `json:"compacted_before,omitempty"`
	RevertTo        int       `json:"revert_to,omitempty"`
	Timestamp       time.Time `json:"timestamp,omitempty"`
}

// Session holds the full append-only transcript and the active truncation boundary.
type Session struct {
	mu                     sync.RWMutex
	path                   string
	meta                   Meta
	entries                []Entry
	lastPromptTokens       int
	lastPromptMessageCount int
}

// Store manages sessions on disk under ~/.harness/sessions/.
type Store struct {
	dir string
}

func NewStore(dir string) (*Store, error) {
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return nil, fmt.Errorf("session: create dir: %w", err)
	}
	return &Store{dir: dir}, nil
}

func newID() string {
	var b [6]byte
	_, _ = rand.Read(b[:])
	return fmt.Sprintf("%s-%s", time.Now().Format("20060102-150405"), hex.EncodeToString(b[:]))
}

// Create starts a new persisted session.
func (st *Store) Create(provider, model, title, parentID, subagentName string) (*Session, error) {
	now := time.Now().UTC()
	id := newID()
	if title == "" {
		title = "New session"
	}
	meta := Meta{
		ID:           id,
		Title:        title,
		Provider:     provider,
		Model:        model,
		ParentID:     parentID,
		SubagentName: subagentName,
		CreatedAt:    now,
		UpdatedAt:    now,
	}
	path := filepath.Join(st.dir, id+".jsonl")
	s := &Session{
		path: path,
		meta: meta,
	}
	if err := s.appendRecord(record{Type: "meta", Meta: &meta, Timestamp: now}); err != nil {
		return nil, err
	}
	return s, nil
}

// Fork creates a new persisted session pre-populated with a snapshot of src's
// full history and compaction boundary. Any in-flight assistant tool_calls at
// the tail (e.g., when Fork is called from inside codemode) are closed with a
// placeholder tool result so the forked transcript stays valid for LLM APIs.
func (st *Store) Fork(src *Session, provider, model, title, subagentName string) (*Session, error) {
	src.mu.RLock()
	parentID := src.meta.ID
	compactedBefore := src.meta.CompactedBefore
	srcEntries := make([]Entry, len(src.entries))
	copy(srcEntries, src.entries)
	src.mu.RUnlock()

	forked, err := st.Create(provider, model, title, parentID, subagentName)
	if err != nil {
		return nil, err
	}

	now := time.Now().UTC()
	for _, e := range srcEntries {
		entry := Entry{
			Index:     len(forked.entries),
			Timestamp: e.Timestamp,
			Message:   e.Message,
		}
		forked.entries = append(forked.entries, entry)
		if err := forked.appendRecord(record{Type: "entry", Entry: &entry, Timestamp: e.Timestamp}); err != nil {
			return nil, err
		}
	}

	// Close any unresolved tool_calls from the most recent assistant message.
	for _, tc := range unresolvedTailToolCalls(forked.entries) {
		entry := Entry{
			Index:     len(forked.entries),
			Timestamp: now,
			Message: llm.Message{
				Role:       llm.RoleTool,
				ToolCallID: tc.ID,
				ToolName:   tc.Name,
				Content:    "[forked into subagent while parent tool call was in progress]",
			},
		}
		forked.entries = append(forked.entries, entry)
		if err := forked.appendRecord(record{Type: "entry", Entry: &entry, Timestamp: now}); err != nil {
			return nil, err
		}
	}

	if compactedBefore > 0 && compactedBefore <= len(forked.entries) {
		forked.meta.CompactedBefore = compactedBefore
		if err := forked.appendRecord(record{
			Type:            "compact",
			CompactedBefore: compactedBefore,
			Timestamp:       now,
		}); err != nil {
			return nil, err
		}
	}
	forked.meta.MessageCount = len(forked.entries)
	forked.meta.UpdatedAt = now
	return forked, nil
}

func unresolvedTailToolCalls(entries []Entry) []llm.ToolCall {
	// Walk backwards over any trailing RoleTool messages to find the last assistant message.
	resolved := make(map[string]bool)
	i := len(entries) - 1
	for i >= 0 && entries[i].Message.Role == llm.RoleTool {
		resolved[entries[i].Message.ToolCallID] = true
		i--
	}
	if i < 0 || entries[i].Message.Role != llm.RoleAssistant || len(entries[i].Message.ToolCalls) == 0 {
		return nil
	}
	var open []llm.ToolCall
	for _, tc := range entries[i].Message.ToolCalls {
		if !resolved[tc.ID] {
			open = append(open, tc)
		}
	}
	return open
}

// Load reads a full session from disk.
func (st *Store) Load(id string) (*Session, error) {
	path := filepath.Join(st.dir, id+".jsonl")
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()

	s := &Session{path: path}
	scanner := bufio.NewScanner(f)
	scanner.Buffer(make([]byte, 0, 64*1024), 16*1024*1024)
	for scanner.Scan() {
		line := strings.TrimSpace(scanner.Text())
		if line == "" {
			continue
		}
		var rec record
		if err := json.Unmarshal([]byte(line), &rec); err != nil {
			continue
		}
		switch rec.Type {
		case "meta":
			if rec.Meta != nil {
				s.meta = *rec.Meta
			}
		case "entry":
			if rec.Entry != nil {
				s.entries = append(s.entries, *rec.Entry)
				s.meta.UpdatedAt = rec.Entry.Timestamp
			}
		case "compact":
			s.meta.CompactedBefore = rec.CompactedBefore
			s.meta.UpdatedAt = rec.Timestamp
		case "revert":
			if rec.RevertTo >= 0 && rec.RevertTo <= len(s.entries) {
				s.entries = s.entries[:rec.RevertTo]
			}
			if s.meta.CompactedBefore > len(s.entries) {
				s.meta.CompactedBefore = len(s.entries)
			}
			s.meta.UpdatedAt = rec.Timestamp
		}
	}
	if err := scanner.Err(); err != nil {
		return nil, err
	}
	if s.meta.ID == "" {
		s.meta.ID = id
	}
	s.meta.MessageCount = len(s.entries)
	return s, nil
}

// List returns metadata for top-level sessions (excluding subagents unless includeSubagents is true), newest first.
func (st *Store) List(includeSubagents bool) ([]Meta, error) {
	dirEntries, err := os.ReadDir(st.dir)
	if err != nil {
		return nil, err
	}
	var out []Meta
	for _, de := range dirEntries {
		if de.IsDir() || !strings.HasSuffix(de.Name(), ".jsonl") {
			continue
		}
		id := strings.TrimSuffix(de.Name(), ".jsonl")
		s, err := st.Load(id)
		if err != nil {
			continue
		}
		meta := s.Meta()
		if !includeSubagents && meta.ParentID != "" {
			continue
		}
		out = append(out, meta)
	}
	sort.Slice(out, func(i, j int) bool {
		return out[i].UpdatedAt.After(out[j].UpdatedAt)
	})
	return out, nil
}

func (s *Session) Meta() Meta {
	s.mu.RLock()
	defer s.mu.RUnlock()
	m := s.meta
	m.MessageCount = len(s.entries)
	return m
}

func (s *Session) SetTitle(title string) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.meta.Title = title
	s.meta.UpdatedAt = time.Now().UTC()
	m := s.meta
	return s.appendRecord(record{Type: "meta", Meta: &m, Timestamp: s.meta.UpdatedAt})
}

func (s *Session) SetModel(provider, model string) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.meta.Provider = provider
	s.meta.Model = model
	s.meta.UpdatedAt = time.Now().UTC()
	m := s.meta
	return s.appendRecord(record{Type: "meta", Meta: &m, Timestamp: s.meta.UpdatedAt})
}

// Append adds a message to the full uncompacted log and persists it.
func (s *Session) Append(msg llm.Message) (Entry, error) {
	s.mu.Lock()
	defer s.mu.Unlock()

	now := time.Now().UTC()
	entry := Entry{
		Index:     len(s.entries),
		Timestamp: now,
		Message:   msg,
	}
	s.entries = append(s.entries, entry)
	s.meta.UpdatedAt = now
	s.meta.MessageCount = len(s.entries)

	// Auto-title from first user message.
	if s.meta.Title == "New session" && msg.Role == llm.RoleUser && strings.TrimSpace(msg.Content) != "" {
		title := strings.TrimSpace(strings.Split(msg.Content, "\n")[0])
		if len(title) > 60 {
			title = title[:57] + "..."
		}
		s.meta.Title = title
		m := s.meta
		_ = s.appendRecord(record{Type: "meta", Meta: &m, Timestamp: now})
	}

	if err := s.appendRecord(record{Type: "entry", Entry: &entry, Timestamp: now}); err != nil {
		return entry, err
	}
	return entry, nil
}

// Entries returns a copy of the full uncompacted transcript.
func (s *Session) Entries() []Entry {
	s.mu.RLock()
	defer s.mu.RUnlock()
	cp := make([]Entry, len(s.entries))
	copy(cp, s.entries)
	return cp
}

// ActiveMessages returns the truncated window sent to the LLM, prepended with a notice
// pointing to history.search / history.get whenever earlier turns were compacted.
func (s *Session) ActiveMessages() []llm.Message {
	s.mu.RLock()
	defer s.mu.RUnlock()

	start := s.meta.CompactedBefore
	if start < 0 {
		start = 0
	}
	if start > len(s.entries) {
		start = len(s.entries)
	}

	out := make([]llm.Message, 0, len(s.entries)-start+1)
	if start > 0 {
		notice := fmt.Sprintf(
			"[COMPACTION NOTICE: This session was compacted — earlier messages 0..%d (%d messages) were truncated from your active context window. "+
				"You may be lacking earlier decisions, constraints, file paths, or tool outputs. "+
				"Before making assumptions about prior discussion, call `history.search(query)` or `history.get(start, end)` in codemode to inspect the full uncompacted log.]",
			start-1, start,
		)
		out = append(out, llm.Message{
			Role:    llm.RoleUser,
			Content: notice,
		})
	}
	for i := start; i < len(s.entries); i++ {
		out = append(out, s.entries[i].Message)
	}
	return out
}

// RecordPromptTokens records the actual prompt token count reported by the LLM provider
// (including cache read/write tokens) so auto-compaction tracks real current context size.
func (s *Session) RecordPromptTokens(totalPromptTokens int) {
	if totalPromptTokens <= 0 {
		return
	}
	s.mu.Lock()
	s.lastPromptTokens = totalPromptTokens
	s.lastPromptMessageCount = len(s.entries)
	s.mu.Unlock()
}

// CurrentContextTokens returns the best available current context token count:
// provider-reported prompt tokens plus estimated tokens for any messages added since,
// falling back to baseOverheadTokens + active message estimate when no usage is recorded yet.
func (s *Session) CurrentContextTokens(baseOverheadTokens int) int {
	s.mu.RLock()
	defer s.mu.RUnlock()

	start := s.meta.CompactedBefore
	if start > len(s.entries) {
		start = len(s.entries)
	}
	if s.lastPromptTokens > 0 && s.lastPromptMessageCount >= start && s.lastPromptMessageCount <= len(s.entries) {
		deltaChars := 0
		for i := s.lastPromptMessageCount; i < len(s.entries); i++ {
			deltaChars += messageChars(s.entries[i].Message)
		}
		return s.lastPromptTokens + deltaChars/4
	}
	chars := 0
	for i := start; i < len(s.entries); i++ {
		chars += messageChars(s.entries[i].Message)
	}
	return baseOverheadTokens + chars/4
}

// CompactToTarget truncates older messages (aligned to user-message boundaries) until
// estimated active tokens fit within targetTokens while keeping at least minKeep messages.
func (s *Session) CompactToTarget(targetTokens, minKeep int) (int, int, error) {
	s.mu.Lock()
	defer s.mu.Unlock()

	if minKeep < 2 {
		minKeep = 2
	}
	total := len(s.entries)
	if total <= minKeep {
		return s.meta.CompactedBefore, 0, nil
	}

	// Walk backwards from the end accumulating token size to find the earliest cut
	// that brings active tokens under targetTokens while keeping at least minKeep messages.
	accChars := 0
	maxChars := targetTokens * 4
	cut := s.meta.CompactedBefore
	for i := total - 1; i >= s.meta.CompactedBefore; i-- {
		accChars += messageChars(s.entries[i].Message)
		kept := total - i
		if kept >= minKeep && maxChars > 0 && accChars > maxChars {
			cut = i + 1
			break
		}
	}
	if cut > total-minKeep {
		cut = total - minKeep
	}
	if cut <= s.meta.CompactedBefore {
		return s.meta.CompactedBefore, 0, nil
	}

	aligned := s.alignUserBoundaryLocked(cut, minKeep)
	if aligned <= s.meta.CompactedBefore {
		return s.meta.CompactedBefore, 0, nil
	}

	newlyArchived := aligned - s.meta.CompactedBefore
	s.meta.CompactedBefore = aligned
	// Reset cached provider prompt tokens so CurrentContextTokens recalculates on the compacted window.
	s.lastPromptTokens = 0
	s.lastPromptMessageCount = 0
	now := time.Now().UTC()
	s.meta.UpdatedAt = now
	if err := s.appendRecord(record{
		Type:            "compact",
		CompactedBefore: aligned,
		Timestamp:       now,
	}); err != nil {
		return s.meta.CompactedBefore, 0, err
	}
	return aligned, newlyArchived, nil
}

func (s *Session) alignUserBoundaryLocked(candidate, minKeep int) int {
	for i := candidate; i <= len(s.entries)-minKeep; i++ {
		if s.entries[i].Message.Role == llm.RoleUser {
			return i
		}
	}
	for i := candidate; i > s.meta.CompactedBefore; i-- {
		if s.entries[i].Message.Role == llm.RoleUser {
			return i
		}
	}
	return -1
}

func messageChars(m llm.Message) int {
	n := len(m.Content)
	for _, tc := range m.ToolCalls {
		n += len(tc.Name) + len(tc.Arguments)
	}
	return n
}

// RevertTo rewinds the session to just before the user message at index,
// returning that user message's content so the caller can edit and rerun it.
func (s *Session) RevertTo(index int) (string, error) {
	s.mu.Lock()
	defer s.mu.Unlock()

	if index < 0 || index >= len(s.entries) {
		return "", fmt.Errorf("invalid message index %d", index)
	}
	if s.entries[index].Message.Role != llm.RoleUser {
		return "", fmt.Errorf("can only revert to a user prompt (index %d is %s)", index, s.entries[index].Message.Role)
	}

	prompt := s.entries[index].Message.Content
	s.entries = s.entries[:index]
	if s.meta.CompactedBefore > index {
		s.meta.CompactedBefore = index
	}
	s.lastPromptTokens = 0
	s.lastPromptMessageCount = 0
	now := time.Now().UTC()
	s.meta.UpdatedAt = now
	s.meta.MessageCount = len(s.entries)

	if err := s.appendRecord(record{
		Type:      "revert",
		RevertTo:  index,
		Timestamp: now,
	}); err != nil {
		return "", err
	}
	return prompt, nil
}

// LastUserIndex returns the index of the most recent user message, or -1 if none exists.
func (s *Session) LastUserIndex() int {
	s.mu.RLock()
	defer s.mu.RUnlock()
	for i := len(s.entries) - 1; i >= 0; i-- {
		if s.entries[i].Message.Role == llm.RoleUser {
			return i
		}
	}
	return -1
}

// Compact truncates older messages from the active context window while preserving
// the complete transcript on disk for tool-based search.
// Returns the new compactedBefore index and how many messages were newly archived.
func (s *Session) Compact(keepRecent int) (int, int, error) {
	s.mu.Lock()
	defer s.mu.Unlock()

	if keepRecent < 2 {
		keepRecent = 2
	}
	total := len(s.entries)
	if total <= keepRecent {
		return s.meta.CompactedBefore, 0, nil
	}

	candidate := total - keepRecent
	if candidate <= s.meta.CompactedBefore {
		return s.meta.CompactedBefore, 0, nil
	}

	aligned := s.alignUserBoundaryLocked(candidate, keepRecent)
	if aligned <= s.meta.CompactedBefore {
		return s.meta.CompactedBefore, 0, nil
	}

	newlyArchived := aligned - s.meta.CompactedBefore
	s.meta.CompactedBefore = aligned
	s.lastPromptTokens = 0
	s.lastPromptMessageCount = 0
	now := time.Now().UTC()
	s.meta.UpdatedAt = now
	if err := s.appendRecord(record{
		Type:            "compact",
		CompactedBefore: aligned,
		Timestamp:       now,
	}); err != nil {
		return s.meta.CompactedBefore, 0, err
	}
	return aligned, newlyArchived, nil
}

// Stats returns counts and estimated active token usage (~4 chars per token).
func (s *Session) Stats() Stats {
	s.mu.RLock()
	defer s.mu.RUnlock()

	start := s.meta.CompactedBefore
	if start > len(s.entries) {
		start = len(s.entries)
	}
	chars := 0
	for i := start; i < len(s.entries); i++ {
		chars += messageChars(s.entries[i].Message)
	}
	return Stats{
		TotalMessages:    len(s.entries),
		CompactedBefore:  start,
		ActiveMessages:   len(s.entries) - start,
		EstimatedTokens:  chars / 4,
		LastPromptTokens: s.lastPromptTokens,
	}
}

// Search searches the FULL uncompacted session history (both archived and active messages).
func (s *Session) Search(query, role string, limit int) []SearchHit {
	s.mu.RLock()
	defer s.mu.RUnlock()

	if limit <= 0 {
		limit = 20
	}
	query = strings.TrimSpace(query)
	if query == "" {
		return nil
	}
	role = strings.ToLower(strings.TrimSpace(role))

	re, err := regexp.Compile("(?i)" + query)
	lowerQuery := strings.ToLower(query)

	var hits []SearchHit
	for _, e := range s.entries {
		if role != "" && string(e.Message.Role) != role {
			continue
		}
		haystack := searchableText(e.Message)
		matchIdx := -1
		if err == nil {
			if loc := re.FindStringIndex(haystack); loc != nil {
				matchIdx = loc[0]
			}
		} else {
			matchIdx = strings.Index(strings.ToLower(haystack), lowerQuery)
		}
		if matchIdx < 0 {
			continue
		}
		hits = append(hits, SearchHit{
			Index:     e.Index,
			Role:      e.Message.Role,
			Timestamp: e.Timestamp,
			Snippet:   extractSnippet(haystack, matchIdx, 220),
			Archived:  e.Index < s.meta.CompactedBefore,
		})
		if len(hits) >= limit {
			break
		}
	}
	return hits
}

// GetRange returns full messages from [start, end] inclusive from the uncompacted history.
func (s *Session) GetRange(start, end int) []Entry {
	s.mu.RLock()
	defer s.mu.RUnlock()

	if len(s.entries) == 0 {
		return nil
	}
	if start < 0 {
		start = 0
	}
	if end < start {
		end = start
	}
	if end >= len(s.entries) {
		end = len(s.entries) - 1
	}
	if start >= len(s.entries) {
		return nil
	}
	out := make([]Entry, 0, end-start+1)
	for i := start; i <= end; i++ {
		out = append(out, s.entries[i])
	}
	return out
}

func searchableText(m llm.Message) string {
	if len(m.ToolCalls) == 0 {
		return m.Content
	}
	var b strings.Builder
	if m.Content != "" {
		b.WriteString(m.Content)
		b.WriteByte('\n')
	}
	for _, tc := range m.ToolCalls {
		b.WriteString(tc.Name)
		b.WriteByte(' ')
		b.Write(tc.Arguments)
		b.WriteByte('\n')
	}
	return b.String()
}

func extractSnippet(text string, matchIdx, maxLen int) string {
	start := matchIdx - maxLen/3
	if start < 0 {
		start = 0
	}
	end := start + maxLen
	if end > len(text) {
		end = len(text)
	}
	snippet := strings.ReplaceAll(text[start:end], "\n", " ")
	if start > 0 {
		snippet = "..." + snippet
	}
	if end < len(text) {
		snippet += "..."
	}
	return snippet
}

func (s *Session) appendRecord(rec record) error {
	data, err := json.Marshal(rec)
	if err != nil {
		return err
	}
	data = append(data, '\n')
	f, err := os.OpenFile(s.path, os.O_CREATE|os.O_APPEND|os.O_WRONLY, 0o600)
	if err != nil {
		return err
	}
	defer f.Close()
	_, err = f.Write(data)
	return err
}
