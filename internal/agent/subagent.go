package agent

import (
	"context"
	"fmt"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/PavelFlegr/spindle/internal/codemode"
	"github.com/PavelFlegr/spindle/internal/session"
)

type subagentWorker struct {
	parentID string
	id       string
	name     string
	agent    *Agent
	wakeCh   chan struct{}
	stopCh   chan struct{}
	doneCh   chan struct{} // closed when current turn finishes; replaced on next turn

	mu         sync.Mutex
	status     string // "running", "idle", "error", "stopped"
	turns      int
	lastOutput string
	lastError  string
	updatedAt  time.Time
	cancelTurn context.CancelFunc
	stopped    bool
}

func (w *subagentWorker) summary() codemode.SubagentSummary {
	w.mu.Lock()
	defer w.mu.Unlock()
	return w.summaryLocked()
}

func (w *subagentWorker) summaryLocked() codemode.SubagentSummary {
	out := w.lastOutput
	if len(out) > 400 {
		out = out[:400] + "..."
	}
	return codemode.SubagentSummary{
		ID:         w.id,
		Name:       w.name,
		Status:     w.status,
		Turns:      w.turns,
		LastOutput: out,
		LastError:  w.lastError,
		UpdatedAt:  w.updatedAt.Format(time.RFC3339),
	}
}

// SubagentManager owns background subagent sessions that inherit the main agent's current model
// and can be steered while the user talks to the main agent.
type SubagentManager struct {
	*workerRegistry
	turn *turnSnapshot // nil for callers following the active session
}

type workerName struct {
	parentID string
	name     string
}

type workerRegistry struct {
	parent  *Agent
	mu      sync.RWMutex
	workers map[string]*subagentWorker
	byName  map[workerName]*subagentWorker
}

func NewSubagentManager(parent *Agent) *SubagentManager {
	return &SubagentManager{workerRegistry: &workerRegistry{
		parent:  parent,
		workers: make(map[string]*subagentWorker),
		byName:  make(map[workerName]*subagentWorker),
	}}
}

func (m *SubagentManager) parentID() string {
	if m.turn != nil {
		return m.turn.sess.Meta().ID
	}
	if sess := m.parent.Session(); sess != nil {
		return sess.Meta().ID
	}
	return ""
}

func (m *SubagentManager) find(idOrName string) (*subagentWorker, error) {
	parentID := m.parentID()
	m.mu.RLock()
	defer m.mu.RUnlock()
	if w, ok := m.workers[idOrName]; ok && w.parentID == parentID {
		return w, nil
	}
	if w, ok := m.byName[workerName{parentID, strings.ToLower(strings.TrimSpace(idOrName))}]; ok {
		return w, nil
	}
	return nil, fmt.Errorf("subagent %q not found", idOrName)
}

// Spawn creates a background subagent inheriting the parent's current model and starts it immediately.
func (m *SubagentManager) Spawn(name, prompt string) (codemode.SubagentSummary, error) {
	name = strings.TrimSpace(name)
	if name == "" {
		name = fmt.Sprintf("worker-%d", time.Now().Unix()%10000)
	}
	prompt = strings.TrimSpace(prompt)
	if prompt == "" {
		return codemode.SubagentSummary{}, fmt.Errorf("subagent prompt cannot be empty")
	}

	turn := m.turn
	if turn == nil {
		snapshot := m.parent.snapshot()
		turn = &snapshot
	}
	cfg, parentSess := turn.cfg, turn.sess

	var subSess *session.Session
	var err error
	if parentSess != nil {
		subSess, err = m.parent.sessions.Fork(parentSess, cfg.Provider, cfg.Model, "subagent: "+name, name)
	} else {
		subSess, err = m.parent.sessions.Create(cfg.Provider, cfg.Model, "subagent: "+name, "", name)
	}
	if err != nil {
		return codemode.SubagentSummary{}, err
	}

	subAgent := &Agent{
		cfg:            cfg,
		provider:       turn.prov,
		sessions:       m.parent.sessions,
		sess:           subSess,
		memory:         m.parent.memory,
		memorySnapshot: turn.memorySnapshot,
		mcpMgr:         turn.mcpMgr,
		isSubagent:     true,
		subagentName:   name,
	}

	w := &subagentWorker{
		id:        subSess.Meta().ID,
		parentID:  subSess.Meta().ParentID,
		name:      name,
		agent:     subAgent,
		wakeCh:    make(chan struct{}, 1),
		stopCh:    make(chan struct{}),
		doneCh:    make(chan struct{}),
		status:    "running",
		updatedAt: time.Now().UTC(),
	}

	m.mu.Lock()
	m.workers[w.id] = w
	m.byName[workerName{w.parentID, strings.ToLower(name)}] = w
	m.mu.Unlock()

	summary := w.summary()
	m.parent.emitAsync(Event{SessionID: w.parentID, Type: EventSubagentUpdate, Subagent: &summary})

	go m.runWorker(w, prompt)
	return summary, nil
}

func (m *SubagentManager) runWorker(w *subagentWorker, initialPrompt string) {
	// Put subagent role framing in the first user message after the fork point
	// so the system prompt + tool schema + forked history stay byte-identical
	// to the parent's prompt cache prefix.
	pending := fmt.Sprintf("[Subagent %q forked from main session. Complete this task concisely using codemode; you may receive steering messages mid-task.]\n\n%s", w.name, initialPrompt)
	for {
		w.mu.Lock()
		if w.stopped {
			w.mu.Unlock()
			return
		}
		ctx, cancel := context.WithCancel(context.Background())
		w.cancelTurn = cancel
		w.status = "running"
		w.lastError = ""
		w.updatedAt = time.Now().UTC()
		doneCh := w.doneCh
		w.mu.Unlock()

		sumStart := w.summary()
		m.parent.emitAsync(Event{SessionID: w.parentID, Type: EventSubagentUpdate, Subagent: &sumStart})

		reply, err := w.agent.Send(ctx, pending, nil)
		cancel()

		w.mu.Lock()
		w.cancelTurn = nil
		w.turns++
		w.updatedAt = time.Now().UTC()
		if err != nil {
			if w.stopped {
				w.status = "stopped"
			} else {
				w.status = "error"
				w.lastError = err.Error()
			}
		} else {
			w.status = "idle"
			w.lastOutput = reply
		}
		// Publish the result before Wait returns and a new steer can change status.
		sumDone := w.summaryLocked()
		if sumDone.Status == "error" {
			m.parent.queueNotice(w.parentID, fmt.Sprintf("- Subagent %q errored: %s", w.name, sumDone.LastError))
		} else if sumDone.Status == "idle" {
			m.parent.queueNotice(w.parentID, fmt.Sprintf("- Subagent %q finished turn %d: %s", w.name, sumDone.Turns, sumDone.LastOutput))
		}

		close(doneCh)
		w.doneCh = make(chan struct{})
		w.mu.Unlock()

		m.parent.emitAsync(Event{SessionID: w.parentID, Type: EventSubagentUpdate, Subagent: &sumDone})

		// A mid-turn steer may already have been consumed by Send.
		pending = ""
		for pending == "" {
			select {
			case <-w.stopCh:
				return
			case <-w.wakeCh:
				w.mu.Lock()
				pending = strings.Join(w.agent.drainSteering(), "\n\n")
				if pending == "" && w.status == "running" && !w.stopped {
					w.status = "idle"
				}
				w.mu.Unlock()
			}
		}
	}
}

// Steer injects a steering message into a running or idle subagent.
// If running, it is picked up immediately at the next step boundary; if idle, it wakes the subagent.
func (m *SubagentManager) Steer(idOrName, message string) (codemode.SubagentSummary, error) {
	message = strings.TrimSpace(message)
	if message == "" {
		return codemode.SubagentSummary{}, fmt.Errorf("steering message cannot be empty")
	}
	w, err := m.find(idOrName)
	if err != nil {
		return codemode.SubagentSummary{}, err
	}
	w.mu.Lock()
	if w.stopped {
		w.mu.Unlock()
		return codemode.SubagentSummary{}, fmt.Errorf("subagent %q is stopped", w.name)
	}
	w.agent.QueueSteering(message)
	if w.status != "running" {
		w.status = "running"
		w.updatedAt = time.Now().UTC()
	}
	w.mu.Unlock()

	select {
	case w.wakeCh <- struct{}{}:
	default:
	}
	return w.summary(), nil
}

func (m *SubagentManager) List() []codemode.SubagentSummary {
	parentID := m.parentID()
	m.mu.RLock()
	defer m.mu.RUnlock()
	out := make([]codemode.SubagentSummary, 0, len(m.workers))
	for _, w := range m.workers {
		if w.parentID == parentID {
			out = append(out, w.summary())
		}
	}
	sort.Slice(out, func(i, j int) bool {
		return out[i].UpdatedAt > out[j].UpdatedAt
	})
	return out
}

func (m *SubagentManager) Read(idOrName string, tail int) ([]session.Entry, error) {
	w, err := m.find(idOrName)
	if err != nil {
		return nil, err
	}
	entries := w.agent.Session().Entries()
	if tail > 0 && len(entries) > tail {
		entries = entries[len(entries)-tail:]
	}
	return entries, nil
}

func (m *SubagentManager) Wait(ctx context.Context, idOrName string, timeout time.Duration) (codemode.SubagentSummary, error) {
	w, err := m.find(idOrName)
	if err != nil {
		return codemode.SubagentSummary{}, err
	}
	w.mu.Lock()
	if w.status != "running" {
		w.mu.Unlock()
		return w.summary(), nil
	}
	doneCh := w.doneCh
	w.mu.Unlock()

	if timeout <= 0 {
		timeout = 60 * time.Second
	}
	timer := time.NewTimer(timeout)
	defer timer.Stop()

	select {
	case <-doneCh:
		return w.summary(), nil
	case <-timer.C:
		return w.summary(), fmt.Errorf("timed out waiting for subagent %q", w.name)
	case <-ctx.Done():
		return w.summary(), ctx.Err()
	}
}

func (m *SubagentManager) Stop(idOrName string) error {
	w, err := m.find(idOrName)
	if err != nil {
		return err
	}
	m.stopWorker(w)
	return nil
}

func (m *SubagentManager) stopWorker(w *subagentWorker) {
	w.mu.Lock()
	if !w.stopped {
		w.stopped = true
		w.status = "stopped"
		w.updatedAt = time.Now().UTC()
		if w.cancelTurn != nil {
			w.cancelTurn()
		}
		close(w.stopCh)
	}
	w.mu.Unlock()

	sum := w.summary()
	m.parent.emitAsync(Event{SessionID: w.parentID, Type: EventSubagentUpdate, Subagent: &sum})
}

// StopAll cancels all running subagents on shutdown.
func (m *SubagentManager) StopAll() {
	m.mu.RLock()
	workers := make([]*subagentWorker, 0, len(m.workers))
	for _, w := range m.workers {
		workers = append(workers, w)
	}
	m.mu.RUnlock()
	for _, w := range workers {
		m.stopWorker(w)
	}
}
