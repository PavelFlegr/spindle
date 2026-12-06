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
	id        string
	name      string
	agent     *Agent
	wakeCh    chan struct{}
	stopCh    chan struct{}
	doneCh    chan struct{} // closed when current turn finishes; replaced on next turn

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
	parent  *Agent
	mu      sync.RWMutex
	workers map[string]*subagentWorker
	byName  map[string]*subagentWorker
}

func NewSubagentManager(parent *Agent) *SubagentManager {
	return &SubagentManager{
		parent:  parent,
		workers: make(map[string]*subagentWorker),
		byName:  make(map[string]*subagentWorker),
	}
}

func (m *SubagentManager) find(idOrName string) (*subagentWorker, error) {
	m.mu.RLock()
	defer m.mu.RUnlock()
	if w, ok := m.workers[idOrName]; ok {
		return w, nil
	}
	if w, ok := m.byName[strings.ToLower(strings.TrimSpace(idOrName))]; ok {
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

	m.parent.mu.Lock()
	cfg := m.parent.cfg
	prov := m.parent.provider
	parentSess := m.parent.sess
	memSnap := m.parent.memorySnapshot
	m.parent.mu.Unlock()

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
		provider:       prov,
		sessions:       m.parent.sessions,
		sess:           subSess,
		memory:         m.parent.memory,
		memorySnapshot: memSnap,
		mcpMgr:         m.parent.mcpMgr,
		isSubagent:     true,
		subagentName:   name,
	}

	w := &subagentWorker{
		id:        subSess.Meta().ID,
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
	m.byName[strings.ToLower(name)] = w
	m.mu.Unlock()

	summary := w.summary()
	m.parent.emitAsync(Event{Type: EventSubagentUpdate, Subagent: &summary})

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
		m.parent.emitAsync(Event{Type: EventSubagentUpdate, Subagent: &sumStart})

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
		close(doneCh)
		w.doneCh = make(chan struct{})
		w.mu.Unlock()

		sumDone := w.summary()
		m.parent.emitAsync(Event{Type: EventSubagentUpdate, Subagent: &sumDone})

		if sumDone.Status == "error" {
			m.parent.queueNotice(fmt.Sprintf("- Subagent %q errored: %s", w.name, sumDone.LastError))
		} else if sumDone.Status == "idle" {
			m.parent.queueNotice(fmt.Sprintf("- Subagent %q finished turn %d: %s", w.name, sumDone.Turns, sumDone.LastOutput))
		}

		// Wait for either a steering message (waking it for another turn) or stop.
		select {
		case <-w.stopCh:
			return
		case <-w.wakeCh:
			steered := w.agent.drainSteering()
			if len(steered) == 0 {
				continue
			}
			pending = strings.Join(steered, "\n\n")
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
	m.mu.RLock()
	defer m.mu.RUnlock()
	out := make([]codemode.SubagentSummary, 0, len(m.workers))
	for _, w := range m.workers {
		out = append(out, w.summary())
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
	m.parent.emitAsync(Event{Type: EventSubagentUpdate, Subagent: &sum})
	return nil
}

// StopAll cancels all running subagents on shutdown.
func (m *SubagentManager) StopAll() {
	m.mu.RLock()
	ids := make([]string, 0, len(m.workers))
	for id := range m.workers {
		ids = append(ids, id)
	}
	m.mu.RUnlock()
	for _, id := range ids {
		_ = m.Stop(id)
	}
}
