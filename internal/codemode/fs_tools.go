package codemode

import (
	"bufio"
	"bytes"
	"context"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strings"
	"syscall"
	"time"
)

type ReadResult struct {
	Path       string `json:"path"`
	Content    string `json:"content"`
	StartLine  int    `json:"startLine"`
	EndLine    int    `json:"endLine"`
	TotalLines int    `json:"totalLines"`
	Truncated  bool   `json:"truncated"`
}

type DirEntry struct {
	Name  string `json:"name"`
	IsDir bool   `json:"isDir"`
	Size  int64  `json:"size"`
}

type GrepMatch struct {
	File string `json:"file"`
	Line int    `json:"line"`
	Text string `json:"text"`
}

type BashResult struct {
	Stdout   string `json:"stdout"`
	Stderr   string `json:"stderr"`
	ExitCode int    `json:"exitCode"`
}

func resolvePath(workDir, p string) string {
	if p == "" {
		return workDir
	}
	if strings.HasPrefix(p, "~/") {
		if home, err := os.UserHomeDir(); err == nil {
			p = filepath.Join(home, p[2:])
		}
	}
	if filepath.IsAbs(p) {
		return filepath.Clean(p)
	}
	return filepath.Clean(filepath.Join(workDir, p))
}

func readFileTool(workDir, path string, offset, limit int) (ReadResult, error) {
	full := resolvePath(workDir, path)
	data, err := os.ReadFile(full)
	if err != nil {
		return ReadResult{}, err
	}
	lines := strings.Split(string(data), "\n")
	total := len(lines)

	if offset < 1 {
		offset = 1
	}
	if limit <= 0 {
		limit = 400
	}
	startIdx := offset - 1
	if startIdx > total {
		startIdx = total
	}
	endIdx := startIdx + limit
	truncated := false
	if endIdx > total {
		endIdx = total
	} else if endIdx < total {
		truncated = true
	}

	var b strings.Builder
	for i := startIdx; i < endIdx; i++ {
		fmt.Fprintf(&b, "%d: %s\n", i+1, lines[i])
	}
	return ReadResult{
		Path:       full,
		Content:    b.String(),
		StartLine:  startIdx + 1,
		EndLine:    endIdx,
		TotalLines: total,
		Truncated:  truncated,
	}, nil
}

func writeFileTool(workDir, path, content string) (map[string]any, error) {
	full := resolvePath(workDir, path)
	if err := os.MkdirAll(filepath.Dir(full), 0o755); err != nil {
		return nil, err
	}
	if err := os.WriteFile(full, []byte(content), 0o644); err != nil {
		return nil, err
	}
	return map[string]any{
		"path":  full,
		"bytes": len(content),
	}, nil
}

func editFileTool(workDir, path, oldText, newText string, replaceAll bool) (map[string]any, error) {
	if oldText == "" {
		return nil, fmt.Errorf("oldText cannot be empty")
	}
	full := resolvePath(workDir, path)
	data, err := os.ReadFile(full)
	if err != nil {
		return nil, err
	}
	src := string(data)
	count := strings.Count(src, oldText)
	if count == 0 {
		return nil, fmt.Errorf("oldText not found in %s", full)
	}
	if count > 1 && !replaceAll {
		return nil, fmt.Errorf("oldText matches %d times in %s; pass {all: true} or include more surrounding context", count, full)
	}
	var updated string
	if replaceAll {
		updated = strings.ReplaceAll(src, oldText, newText)
	} else {
		updated = strings.Replace(src, oldText, newText, 1)
		count = 1
	}
	if err := os.WriteFile(full, []byte(updated), 0o644); err != nil {
		return nil, err
	}
	return map[string]any{
		"path":         full,
		"replacements": count,
	}, nil
}

func lsTool(workDir, path string) ([]DirEntry, error) {
	full := resolvePath(workDir, path)
	entries, err := os.ReadDir(full)
	if err != nil {
		return nil, err
	}
	out := make([]DirEntry, 0, len(entries))
	for _, e := range entries {
		var size int64
		if info, err := e.Info(); err == nil {
			size = info.Size()
		}
		out = append(out, DirEntry{
			Name:  e.Name(),
			IsDir: e.IsDir(),
			Size:  size,
		})
	}
	return out, nil
}

func shouldSkipDir(name string) bool {
	switch name {
	case ".git", "node_modules", "vendor", ".venv", "__pycache__", "target":
		return true
	}
	return false
}

func findTool(workDir, pattern, root string, maxResults int) ([]string, error) {
	if maxResults <= 0 {
		maxResults = 200
	}
	base := resolvePath(workDir, root)
	var matches []string
	err := filepath.WalkDir(base, func(p string, d fs.DirEntry, err error) error {
		if err != nil {
			return nil
		}
		if d.IsDir() {
			if p != base && shouldSkipDir(d.Name()) {
				return filepath.SkipDir
			}
			return nil
		}
		rel, err := filepath.Rel(base, p)
		if err != nil {
			rel = p
		}
		matched := false
		if pattern == "" || pattern == "*" {
			matched = true
		} else {
			if ok, _ := filepath.Match(pattern, d.Name()); ok {
				matched = true
			} else if ok, _ := filepath.Match(pattern, rel); ok {
				matched = true
			} else if strings.Contains(strings.ToLower(rel), strings.ToLower(pattern)) {
				matched = true
			}
		}
		if matched {
			matches = append(matches, rel)
			if len(matches) >= maxResults {
				return fs.SkipAll
			}
		}
		return nil
	})
	return matches, err
}

func grepTool(workDir, pattern, root, fileGlob string, maxResults int) ([]GrepMatch, error) {
	if pattern == "" {
		return nil, fmt.Errorf("grep pattern cannot be empty")
	}
	if maxResults <= 0 {
		maxResults = 100
	}
	re, err := regexp.Compile(pattern)
	if err != nil {
		return nil, fmt.Errorf("invalid regex %q: %w", pattern, err)
	}
	base := resolvePath(workDir, root)
	info, err := os.Stat(base)
	if err != nil {
		return nil, err
	}

	var hits []GrepMatch
	scanFile := func(filePath, display string) {
		if len(hits) >= maxResults {
			return
		}
		f, err := os.Open(filePath)
		if err != nil {
			return
		}
		defer f.Close()

		// Quick binary check on first 512 bytes.
		var head [512]byte
		n, _ := f.Read(head[:])
		if bytes.IndexByte(head[:n], 0) >= 0 {
			return
		}
		if _, err := f.Seek(0, 0); err != nil {
			return
		}

		scanner := bufio.NewScanner(f)
		scanner.Buffer(make([]byte, 0, 16*1024), 512*1024)
		lineNo := 0
		for scanner.Scan() {
			lineNo++
			line := scanner.Text()
			if re.MatchString(line) {
				if len(line) > 300 {
					line = line[:300] + "..."
				}
				hits = append(hits, GrepMatch{
					File: display,
					Line: lineNo,
					Text: line,
				})
				if len(hits) >= maxResults {
					return
				}
			}
		}
	}

	if !info.IsDir() {
		scanFile(base, base)
		return hits, nil
	}

	_ = filepath.WalkDir(base, func(p string, d fs.DirEntry, err error) error {
		if err != nil {
			return nil
		}
		if d.IsDir() {
			if p != base && shouldSkipDir(d.Name()) {
				return filepath.SkipDir
			}
			return nil
		}
		if fileGlob != "" {
			if ok, _ := filepath.Match(fileGlob, d.Name()); !ok {
				return nil
			}
		}
		rel, _ := filepath.Rel(base, p)
		scanFile(p, rel)
		if len(hits) >= maxResults {
			return fs.SkipAll
		}
		return nil
	})
	return hits, nil
}

// Keep draining the pipe after the limit so a verbose child can finish.
type cappedOutput struct {
	buf     strings.Builder
	limit   int
	dropped int
}

func (out *cappedOutput) Write(p []byte) (int, error) {
	keep := min(len(p), out.limit-out.buf.Len())
	out.buf.Write(p[:keep])
	out.dropped += len(p) - keep
	return len(p), nil
}

func (out *cappedOutput) String() string {
	if out.dropped > 0 {
		return out.buf.String() + fmt.Sprintf("\n... [truncated %d bytes]", out.dropped)
	}
	return out.buf.String()
}

func bashTool(ctx context.Context, workDir, command, cwd string, timeoutMs int) (BashResult, error) {
	if strings.TrimSpace(command) == "" {
		return BashResult{}, fmt.Errorf("bash command cannot be empty")
	}
	if timeoutMs <= 0 {
		timeoutMs = 30000
	}
	runCtx, cancel := context.WithTimeout(ctx, time.Duration(timeoutMs)*time.Millisecond)
	defer cancel()

	dir := resolvePath(workDir, cwd)
	cmd := exec.CommandContext(runCtx, "bash", "-lc", command)
	cmd.Dir = dir

	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
	cmd.Cancel = func() error {
		err := syscall.Kill(-cmd.Process.Pid, syscall.SIGKILL)
		if errors.Is(err, syscall.ESRCH) {
			return os.ErrProcessDone
		}
		return err
	}
	cmd.WaitDelay = 2 * time.Second
	stdout := &cappedOutput{limit: 12000}
	stderr := &cappedOutput{limit: 4000}
	cmd.Stdout, cmd.Stderr = stdout, stderr

	err := cmd.Run()
	result := BashResult{Stdout: stdout.String(), Stderr: stderr.String()}
	var exitErr *exec.ExitError
	switch {
	case err == nil:
	case errors.Is(runCtx.Err(), context.DeadlineExceeded):
		result.ExitCode = 124
		result.Stderr += "\n[command timed out]"
	case runCtx.Err() != nil:
		return result, runCtx.Err()
	case errors.As(err, &exitErr):
		result.ExitCode = exitErr.ExitCode()
	default:
		return result, err
	}
	return result, nil
}

func truncateStr(s string, maxBytes int) string {
	if len(s) <= maxBytes {
		return s
	}
	return s[:maxBytes] + fmt.Sprintf("\n... [truncated %d bytes]", len(s)-maxBytes)
}
