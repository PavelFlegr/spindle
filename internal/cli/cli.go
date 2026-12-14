package cli

import (
	"bufio"
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"os/signal"
	"strings"
	"sync"
	"syscall"

	"github.com/PavelFlegr/spindle/internal/agent"
	"github.com/PavelFlegr/spindle/internal/memory"
	"github.com/PavelFlegr/spindle/internal/session"
)

const (
	colorReset  = "\033[0m"
	colorDim    = "\033[2m"
	colorCyan   = "\033[36m"
	colorGreen  = "\033[32m"
	colorYellow = "\033[33m"
	colorRed    = "\033[31m"
	colorBold   = "\033[1m"
)

// RunOneShot executes a single prompt and streams the output to stdout.
func RunOneShot(ctx context.Context, ag *agent.Agent, prompt string) error {
	defer ag.Subagents().StopAll()
	_, err := ag.Send(ctx, prompt, func(ev agent.Event) {
		switch ev.Type {
		case agent.EventTextDelta:
			fmt.Print(ev.Text)
		case agent.EventToolStart:
			fmt.Fprintf(os.Stderr, "\n%s[codemode]%s %s\n", colorDim, colorReset, firstLine(ev.Code))
		case agent.EventToolEnd:
			if ev.IsError {
				fmt.Fprintf(os.Stderr, "%s[codemode error]%s %s\n", colorRed, colorReset, firstLine(ev.Output))
			}
		case agent.EventCompacted:
			fmt.Fprintf(os.Stderr, "\n%s[compacted: archived %d messages]%s\n", colorYellow, ev.Archived, colorReset)
		}
	})
	fmt.Println()
	return err
}

// RunREPL runs the interactive streaming terminal session.
func RunREPL(ag *agent.Agent, sessions *session.Store) error {
	defer ag.Subagents().StopAll()

	var printMu sync.Mutex
	ag.SetAsyncHandler(func(ev agent.Event) {
		if ev.Type == agent.EventSubagentUpdate && ev.Subagent != nil {
			s := ev.Subagent
			if s.Status == "idle" || s.Status == "error" {
				printMu.Lock()
				fmt.Fprintf(os.Stderr, "\n%s[subagent %s: %s (turn %d)]%s %s\n",
					colorCyan, s.Name, s.Status, s.Turns, colorReset, firstLine(coalesce(s.LastError, s.LastOutput)))
				printMu.Unlock()
			}
		}
	})

	cfg := ag.Config()
	fmt.Printf("%sspindle%s %s(%s/%s · codemode · session %s)%s\n",
		colorBold, colorReset, colorDim, cfg.Provider, cfg.Model, ag.Session().Meta().ID, colorReset)
	fmt.Printf("%sType a message, or /help for commands. Ctrl+C cancels a running turn.%s\n\n", colorDim, colorReset)

	reader := bufio.NewReader(os.Stdin)
	sigCh := make(chan os.Signal, 1)
	signal.Notify(sigCh, os.Interrupt, syscall.SIGTERM)
	defer signal.Stop(sigCh)

	for {
		fmt.Printf("%s>%s ", colorGreen, colorReset)
		line, err := reader.ReadString('\n')
		if err != nil {
			if errors.Is(err, io.EOF) {
				fmt.Println()
				return nil
			}
			return err
		}
		input := strings.TrimSpace(line)
		if input == "" {
			continue
		}
		if strings.HasPrefix(input, "/") {
			if quit := handleSlashCommand(input, ag, sessions); quit {
				return nil
			}
			continue
		}

		turnCtx, cancelTurn := context.WithCancel(context.Background())
		doneSig := make(chan struct{})
		go func() {
			select {
			case <-sigCh:
				cancelTurn()
			case <-doneSig:
			}
		}()

		streamed := false
		_, sendErr := ag.Send(turnCtx, input, func(ev agent.Event) {
			printMu.Lock()
			defer printMu.Unlock()
			switch ev.Type {
			case agent.EventTextDelta:
				fmt.Print(ev.Text)
				streamed = true
			case agent.EventToolStart:
				if streamed {
					fmt.Println()
					streamed = false
				}
				fmt.Printf("%s[codemode]%s %s\n", colorDim, colorReset, firstLine(ev.Code))
			case agent.EventToolEnd:
				tag := colorDim + "[ok]" + colorReset
				if ev.IsError {
					tag = colorRed + "[err]" + colorReset
				}
				fmt.Printf("%s %s\n", tag, firstLine(ev.Output))
			case agent.EventCompacted:
				fmt.Printf("%s[compacted: archived %d messages; use history.search/get to inspect]%s\n",
					colorYellow, ev.Archived, colorReset)
			case agent.EventTurnDone:
				if streamed {
					fmt.Println()
				}
				if ev.Usage != nil && (ev.Usage.InputTokens > 0 || ev.Usage.OutputTokens > 0) {
					fmt.Printf("%s(tokens: %d in / %d out)%s\n",
						colorDim, ev.Usage.InputTokens, ev.Usage.OutputTokens, colorReset)
				}
			}
		})
		close(doneSig)
		cancelTurn()

		if sendErr != nil {
			if errors.Is(sendErr, context.Canceled) {
				fmt.Printf("\n%s[turn cancelled]%s\n", colorYellow, colorReset)
			} else {
				fmt.Printf("\n%serror:%s %v\n", colorRed, colorReset, sendErr)
			}
		}
		fmt.Println()
	}
}

func handleSlashCommand(line string, ag *agent.Agent, sessions *session.Store) bool {
	parts := strings.Fields(line)
	cmd := strings.ToLower(parts[0])
	args := parts[1:]

	switch cmd {
	case "/quit", "/exit":
		return true

	case "/help":
		fmt.Println(`Commands:
  /new                    Start a new session
  /sessions               List recent sessions
  /resume <id>            Resume a saved session
  /subagents              List background subagents
  /steer <name> <msg>     Steer a background subagent
  /memory                 Show persistent MEMORY.md and USER.md
  /compact                Truncate older turns (full history remains searchable)
  /revert                 Rewind the last user prompt so you can rerun it
  /model <provider/model> Switch active model (inherited by new subagents)
  /quit                   Exit spindle`)

	case "/new":
		cfg := ag.Config()
		s, err := sessions.Create(cfg.Provider, cfg.Model, "", "", "")
		if err != nil {
			fmt.Printf("%serror:%s %v\n", colorRed, colorReset, err)
			return false
		}
		if err := ag.SwitchSession(s); err != nil {
			fmt.Printf("%serror:%s %v\n", colorRed, colorReset, err)
			return false
		}
		fmt.Printf("%sStarted new session %s%s\n", colorDim, s.Meta().ID, colorReset)

	case "/sessions":
		list, err := sessions.List(false)
		if err != nil {
			fmt.Printf("%serror:%s %v\n", colorRed, colorReset, err)
			return false
		}
		if len(list) == 0 {
			fmt.Println("(no saved sessions)")
			return false
		}
		for i, m := range list {
			if i >= 15 {
				break
			}
			fmt.Printf("  %s  (%d msgs)  %s\n", m.ID, m.MessageCount, m.Title)
		}

	case "/resume":
		if len(args) == 0 {
			fmt.Println("usage: /resume <session-id>")
			return false
		}
		s, err := sessions.Load(args[0])
		if err != nil {
			fmt.Printf("%serror:%s %v\n", colorRed, colorReset, err)
			return false
		}
		if err := ag.SwitchSession(s); err != nil {
			fmt.Printf("%serror:%s %v\n", colorRed, colorReset, err)
			return false
		}
		st := s.Stats()
		fmt.Printf("%sResumed %s (%d msgs, compacted before %d)%s\n",
			colorDim, s.Meta().ID, st.TotalMessages, st.CompactedBefore, colorReset)

	case "/subagents":
		list := ag.Subagents().List()
		if len(list) == 0 {
			fmt.Println("(no subagents)")
			return false
		}
		for _, s := range list {
			fmt.Printf("  %-16s %-8s turns=%d  %s\n", s.Name, s.Status, s.Turns, firstLine(coalesce(s.LastError, s.LastOutput)))
		}

	case "/steer":
		if len(args) < 2 {
			fmt.Println("usage: /steer <subagent-name-or-id> <message>")
			return false
		}
		msg := strings.TrimSpace(strings.TrimPrefix(line, parts[0]+" "+parts[1]))
		sum, err := ag.Subagents().Steer(args[0], msg)
		if err != nil {
			fmt.Printf("%serror:%s %v\n", colorRed, colorReset, err)
			return false
		}
		fmt.Printf("%sSteered %s (status: %s)%s\n", colorCyan, sum.Name, sum.Status, colorReset)

	case "/memory":
		m, _ := ag.Memory().Read(memory.TargetMemory)
		u, _ := ag.Memory().Read(memory.TargetUser)
		fmt.Printf("%sMEMORY (%d%% — %d/%d chars)%s\n%s\n", colorBold, m.Percent, m.Chars, m.Limit, colorReset, coalesce(m.Raw, "(empty)\n"))
		fmt.Printf("%sUSER (%d%% — %d/%d chars)%s\n%s", colorBold, u.Percent, u.Chars, u.Limit, colorReset, coalesce(u.Raw, "(empty)\n"))

	case "/revert":
		idx := ag.Session().LastUserIndex()
		if idx < 0 {
			fmt.Println("No user prompt to revert.")
			return false
		}
		prompt, err := ag.RevertTo(idx)
		if err != nil {
			fmt.Printf("%serror:%s %v\n", colorRed, colorReset, err)
			return false
		}
		fmt.Printf("%sReverted before prompt #%d:%s %s\n", colorYellow, idx, colorReset, firstLine(prompt))

	case "/compact":
		boundary, archived, err := ag.Compact()
		if err != nil {
			fmt.Printf("%serror:%s %v\n", colorRed, colorReset, err)
			return false
		}
		if archived == 0 {
			fmt.Println("Nothing to compact yet.")
		} else {
			fmt.Printf("%sCompacted: archived %d messages (boundary=%d). Full history remains searchable via history.search/get.%s\n",
				colorYellow, archived, boundary, colorReset)
		}

	case "/model":
		if len(args) == 0 {
			cfg := ag.Config()
			fmt.Printf("Current model: %s/%s\n", cfg.Provider, cfg.Model)
			return false
		}
		if err := ag.SetModel(args[0]); err != nil {
			fmt.Printf("%serror:%s %v\n", colorRed, colorReset, err)
			return false
		}
		cfg := ag.Config()
		fmt.Printf("Switched model to %s/%s\n", cfg.Provider, cfg.Model)

	default:
		fmt.Printf("Unknown command %q. Type /help.\n", cmd)
	}
	return false
}

func firstLine(s string) string {
	s = strings.TrimSpace(s)
	if idx := strings.IndexByte(s, '\n'); idx >= 0 {
		s = s[:idx]
	}
	if len(s) > 100 {
		return s[:97] + "..."
	}
	return s
}

func coalesce(a, b string) string {
	if strings.TrimSpace(a) != "" {
		return a
	}
	return b
}
