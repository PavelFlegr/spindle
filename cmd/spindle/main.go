package main

import (
	"context"
	"flag"
	"fmt"
	"io"
	"os"
	"os/exec"
	"runtime"
	"strings"

	"github.com/PavelFlegr/spindle/internal/agent"
	"github.com/PavelFlegr/spindle/internal/cli"
	"github.com/PavelFlegr/spindle/internal/config"
	"github.com/PavelFlegr/spindle/internal/gui"
	"github.com/PavelFlegr/spindle/internal/llm"
	"github.com/PavelFlegr/spindle/internal/memory"
	"github.com/PavelFlegr/spindle/internal/session"
)

func main() {
	if err := run(os.Args[1:]); err != nil {
		fmt.Fprintf(os.Stderr, "spindle: %v\n", err)
		os.Exit(1)
	}
}

func run(args []string) error {
	guiMode := false
	if len(args) > 0 && (args[0] == "gui" || args[0] == "desktop") {
		guiMode = true
		args = args[1:]
	}

	fs := flag.NewFlagSet("spindle", flag.ContinueOnError)
	promptFlag := fs.String("p", "", "Run a single prompt non-interactively")
	modelFlag := fs.String("model", "", "Model or provider/model (e.g. anthropic/claude-sonnet-4-20250514 or openai/gpt-4.1)")
	providerFlag := fs.String("provider", "", "LLM provider: anthropic or openai")
	baseURLFlag := fs.String("base-url", "", "Custom API base URL")
	workDirFlag := fs.String("workdir", "", "Working directory for codemode tools")
	resumeFlag := fs.String("resume", "", "Resume an existing session by ID")
	webFlag := fs.Bool("web", false, "Serve the GUI over HTTP instead of opening a native desktop window")
	addrFlag := fs.String("addr", "127.0.0.1:8420", "Listen address for `spindle gui --web`")
	openFlag := fs.Bool("open", false, "Open the GUI URL in the default browser (with --web)")

	if err := fs.Parse(args); err != nil {
		return err
	}

	cfg, err := config.Load()
	if err != nil {
		return fmt.Errorf("load config: %w", err)
	}
	sessStore, err := session.NewStore(cfg.SessionsDir())
	if err != nil {
		return err
	}

	var sess *session.Session
	if *resumeFlag != "" {
		sess, err = sessStore.Load(*resumeFlag)
		if err != nil {
			return fmt.Errorf("resume session %q: %w", *resumeFlag, err)
		}
		if *providerFlag == "" && *modelFlag == "" {
			cfg = agent.SessionConfig(cfg, sess.Meta())
		}
	}
	if *providerFlag != "" {
		cfg.Provider = strings.ToLower(strings.TrimSpace(*providerFlag))
	}
	if *modelFlag != "" {
		cfg.ApplyModelSpec(*modelFlag)
	}
	if *baseURLFlag != "" {
		cfg.BaseURL = strings.TrimSpace(*baseURLFlag)
	}
	if *workDirFlag != "" {
		cfg.WorkDir = strings.TrimSpace(*workDirFlag)
	}
	cfg.ResolveDefaults()

	prov, err := llm.NewProvider(cfg)
	if err != nil {
		return err
	}
	memStore, err := memory.NewStore(cfg.MemoriesDir())
	if err != nil {
		return err
	}
	if sess == nil {
		sess, err = sessStore.Create(cfg.Provider, cfg.Model, "", "", "")
		if err != nil {
			return fmt.Errorf("create session: %w", err)
		}
	}

	ag := agent.New(cfg, prov, sessStore, sess, memStore)
	defer ag.Close()

	if guiMode {
		srv := gui.NewServer(ag, sessStore)
		if *webFlag {
			if *openFlag {
				openBrowser("http://" + *addrFlag)
			}
			return srv.ListenAndServe(*addrFlag)
		}
		return srv.RunDesktop()
	}

	prompt := strings.TrimSpace(*promptFlag)
	if prompt == "" && fs.NArg() > 0 {
		prompt = strings.Join(fs.Args(), " ")
	}
	if prompt == "" {
		if info, err := os.Stdin.Stat(); err == nil && (info.Mode()&os.ModeCharDevice) == 0 {
			data, _ := io.ReadAll(os.Stdin)
			prompt = strings.TrimSpace(string(data))
		}
	}

	if prompt != "" {
		return cli.RunOneShot(context.Background(), ag, prompt)
	}
	return cli.RunREPL(ag, sessStore)
}

func openBrowser(url string) {
	var cmd *exec.Cmd
	switch runtime.GOOS {
	case "linux":
		cmd = exec.Command("xdg-open", url)
	case "darwin":
		cmd = exec.Command("open", url)
	default:
		return
	}
	_ = cmd.Start()
}
