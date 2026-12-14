package codemode

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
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

func matchFilePattern(pattern, rel string) bool {
	if pattern == "" || pattern == "*" {
		return true
	}
	name := filepath.Base(rel)
	if ok, _ := filepath.Match(pattern, name); ok {
		return true
	}
	if ok, _ := filepath.Match(pattern, rel); ok {
		return true
	}
	return strings.Contains(strings.ToLower(rel), strings.ToLower(pattern))
}

// findTool locates files using indexed/fast OS backends in priority order:
// watchman -> mdfind -> fd/fdfind -> rg --files -> POSIX find.
func findTool(ctx context.Context, workDir, pattern, root string, maxResults int) ([]string, error) {
	if maxResults <= 0 {
		maxResults = 200
	}
	base := resolvePath(workDir, root)
	if _, err := os.Stat(base); err != nil {
		return nil, err
	}

	if _, err := exec.LookPath("watchman"); err == nil {
		if files, ok := findWithWatchman(ctx, base, pattern, maxResults); ok {
			return files, nil
		}
	}
	if _, err := exec.LookPath("mdfind"); err == nil {
		if files, ok := findWithMdfind(ctx, base, pattern, maxResults); ok {
			return files, nil
		}
	}
	if bin := firstLookPath("fd", "fdfind"); bin != "" {
		if files, err := findWithFD(ctx, bin, base, pattern, maxResults); err == nil {
			return files, nil
		}
	}
	if _, err := exec.LookPath("rg"); err == nil {
		if files, err := findWithRG(ctx, base, pattern, maxResults); err == nil {
			return files, nil
		}
	}
	return findWithPOSIX(ctx, base, pattern, maxResults)
}

func firstLookPath(names ...string) string {
	for _, n := range names {
		if p, err := exec.LookPath(n); err == nil {
			return p
		}
	}
	return ""
}

func findWithWatchman(ctx context.Context, base, pattern string, maxResults int) ([]string, bool) {
	runCtx, cancel := context.WithTimeout(ctx, 10*time.Second)
	defer cancel()
	cmd := exec.CommandContext(runCtx, "watchman", "--output-encoding=json", "find", base)
	out, err := cmd.Output()
	if err != nil {
		return nil, false
	}
	var parsed struct {
		Error string `json:"error"`
		Files []struct {
			Name   string `json:"name"`
			Exists bool   `json:"exists"`
			Type   string `json:"type"`
		} `json:"files"`
	}
	if err := json.Unmarshal(out, &parsed); err != nil || parsed.Error != "" {
		return nil, false
	}
	var matches []string
	for _, f := range parsed.Files {
		if !f.Exists || (f.Type != "" && f.Type != "f") {
			continue
		}
		if matchFilePattern(pattern, f.Name) {
			matches = append(matches, f.Name)
			if len(matches) >= maxResults {
				break
			}
		}
	}
	return matches, true
}

func findWithMdfind(ctx context.Context, base, pattern string, maxResults int) ([]string, bool) {
	runCtx, cancel := context.WithTimeout(ctx, 10*time.Second)
	defer cancel()
	query := "kMDItemContentTypeTree == 'public.item'"
	if pattern != "" && pattern != "*" {
		escaped := strings.ReplaceAll(pattern, "'", "\\'")
		if !strings.ContainsAny(escaped, "*?") {
			escaped = "*" + escaped + "*"
		}
		query = fmt.Sprintf("kMDItemFSName == '%s'cd", escaped)
	}
	cmd := exec.CommandContext(runCtx, "mdfind", "-onlyin", base, query)
	out, err := cmd.Output()
	if err != nil {
		return nil, false
	}
	var matches []string
	scanner := bufio.NewScanner(bytes.NewReader(out))
	for scanner.Scan() {
		p := strings.TrimSpace(scanner.Text())
		if p == "" {
			continue
		}
		info, err := os.Stat(p)
		if err != nil || info.IsDir() {
			continue
		}
		rel, err := filepath.Rel(base, p)
		if err != nil {
			rel = p
		}
		if matchFilePattern(pattern, rel) {
			matches = append(matches, rel)
			if len(matches) >= maxResults {
				break
			}
		}
	}
	return matches, true
}

func findWithFD(ctx context.Context, bin, base, pattern string, maxResults int) ([]string, error) {
	runCtx, cancel := context.WithTimeout(ctx, 15*time.Second)
	defer cancel()
	args := []string{"--type", "f", "--color", "never"}
	if pattern != "" && pattern != "*" {
		if strings.ContainsAny(pattern, "*?[]") {
			args = append(args, "--glob", pattern)
		} else {
			args = append(args, "--fixed-strings", pattern)
		}
	}
	cmd := exec.CommandContext(runCtx, bin, args...)
	cmd.Dir = base
	return collectFileLines(cmd, "", maxResults)
}

func findWithRG(ctx context.Context, base, pattern string, maxResults int) ([]string, error) {
	runCtx, cancel := context.WithTimeout(ctx, 15*time.Second)
	defer cancel()
	args := []string{"--files", "--color", "never"}
	if pattern != "" && pattern != "*" && strings.ContainsAny(pattern, "*?[]") {
		args = append(args, "--glob", pattern)
		pattern = "" // already filtered by rg
	}
	cmd := exec.CommandContext(runCtx, "rg", args...)
	cmd.Dir = base
	return collectFileLines(cmd, pattern, maxResults)
}

func findWithPOSIX(ctx context.Context, base, pattern string, maxResults int) ([]string, error) {
	runCtx, cancel := context.WithTimeout(ctx, 20*time.Second)
	defer cancel()
	args := []string{
		".",
		"(", "-name", ".git", "-o", "-name", "node_modules", "-o", "-name", "vendor",
		"-o", "-name", ".venv", "-o", "-name", "__pycache__", "-o", "-name", "target", ")",
		"-prune", "-o", "-type", "f", "-print",
	}
	cmd := exec.CommandContext(runCtx, "find", args...)
	cmd.Dir = base
	return collectFileLines(cmd, pattern, maxResults)
}

func collectFileLines(cmd *exec.Cmd, filterPattern string, maxResults int) ([]string, error) {
	out, err := cmd.Output()
	if err != nil {
		// Exit code 1 from rg/fd/find with partial/no matches is non-fatal when stdout is usable.
		var exitErr *exec.ExitError
		if !errors.As(err, &exitErr) || (exitErr.ExitCode() != 1 && len(out) == 0) {
			return nil, err
		}
	}
	var matches []string
	scanner := bufio.NewScanner(bytes.NewReader(out))
	scanner.Buffer(make([]byte, 0, 16*1024), 512*1024)
	for scanner.Scan() {
		rel := strings.TrimPrefix(strings.TrimSpace(scanner.Text()), "./")
		if rel == "" {
			continue
		}
		if filterPattern != "" && !matchFilePattern(filterPattern, rel) {
			continue
		}
		matches = append(matches, rel)
		if len(matches) >= maxResults {
			break
		}
	}
	return matches, nil
}

// grepTool searches file contents using fast native backends in priority order:
// rg --json -> ugrep -> ag -> POSIX grep.
func grepTool(ctx context.Context, workDir, pattern, root, fileGlob string, maxResults int) ([]GrepMatch, error) {
	if pattern == "" {
		return nil, fmt.Errorf("grep pattern cannot be empty")
	}
	if maxResults <= 0 {
		maxResults = 100
	}
	base := resolvePath(workDir, root)
	info, err := os.Stat(base)
	if err != nil {
		return nil, err
	}

	if _, err := exec.LookPath("rg"); err == nil {
		return grepWithRG(ctx, base, info.IsDir(), pattern, fileGlob, maxResults)
	}
	if bin := firstLookPath("ugrep", "ag"); bin != "" {
		return grepWithLineBackend(ctx, bin, base, info.IsDir(), pattern, fileGlob, maxResults)
	}
	return grepWithPOSIX(ctx, base, info.IsDir(), pattern, fileGlob, maxResults)
}

func grepWithRG(ctx context.Context, base string, isDir bool, pattern, fileGlob string, maxResults int) ([]GrepMatch, error) {
	runCtx, cancel := context.WithTimeout(ctx, 20*time.Second)
	defer cancel()

	args := []string{"--json", "--no-heading", "--color", "never"}
	if fileGlob != "" {
		args = append(args, "--glob", fileGlob)
	}
	args = append(args, "--", pattern)
	if !isDir {
		args = append(args, base)
	}

	cmd := exec.CommandContext(runCtx, "rg", args...)
	if isDir {
		cmd.Dir = base
	}
	out, err := cmd.Output()
	if err != nil {
		var exitErr *exec.ExitError
		if errors.As(err, &exitErr) && exitErr.ExitCode() == 1 {
			return nil, nil // no matches
		}
		if errors.As(err, &exitErr) && len(exitErr.Stderr) > 0 {
			return nil, fmt.Errorf("rg: %s", strings.TrimSpace(string(exitErr.Stderr)))
		}
		return nil, err
	}

	var hits []GrepMatch
	scanner := bufio.NewScanner(bytes.NewReader(out))
	scanner.Buffer(make([]byte, 0, 32*1024), 2*1024*1024)
	for scanner.Scan() {
		var ev struct {
			Type string `json:"type"`
			Data struct {
				Path struct {
					Text string `json:"text"`
				} `json:"path"`
				Lines struct {
					Text string `json:"text"`
				} `json:"lines"`
				LineNumber int `json:"line_number"`
			} `json:"data"`
		}
		if err := json.Unmarshal(scanner.Bytes(), &ev); err != nil || ev.Type != "match" {
			continue
		}
		line := strings.TrimRight(ev.Data.Lines.Text, "\r\n")
		if len(line) > 300 {
			line = line[:300] + "..."
		}
		hits = append(hits, GrepMatch{
			File: strings.TrimPrefix(ev.Data.Path.Text, "./"),
			Line: ev.Data.LineNumber,
			Text: line,
		})
		if len(hits) >= maxResults {
			break
		}
	}
	return hits, nil
}

func grepWithLineBackend(ctx context.Context, bin, base string, isDir bool, pattern, fileGlob string, maxResults int) ([]GrepMatch, error) {
	runCtx, cancel := context.WithTimeout(ctx, 20*time.Second)
	defer cancel()

	var args []string
	if strings.HasSuffix(bin, "ag") {
		args = []string{"--nocolor", "--nogroup", "--numbers"}
		if fileGlob != "" {
			args = append(args, "-G", globToSimpleRegex(fileGlob))
		}
		args = append(args, "--", pattern)
	} else {
		args = []string{"-rn", "--color=never", "--no-heading", "-I"}
		if fileGlob != "" {
			args = append(args, "--include="+fileGlob)
		}
		args = append(args, "-e", pattern)
	}
	if !isDir {
		args = append(args, base)
	} else {
		args = append(args, ".")
	}

	cmd := exec.CommandContext(runCtx, bin, args...)
	if isDir {
		cmd.Dir = base
	}
	return parseColonGrepOutput(cmd, base, isDir, maxResults)
}

func grepWithPOSIX(ctx context.Context, base string, isDir bool, pattern, fileGlob string, maxResults int) ([]GrepMatch, error) {
	runCtx, cancel := context.WithTimeout(ctx, 20*time.Second)
	defer cancel()

	args := []string{"-rnE", "-I", "-H",
		"--exclude-dir=.git", "--exclude-dir=node_modules", "--exclude-dir=vendor",
		"--exclude-dir=.venv", "--exclude-dir=__pycache__", "--exclude-dir=target",
	}
	if fileGlob != "" {
		args = append(args, "--include="+fileGlob)
	}
	args = append(args, "-e", pattern)
	if isDir {
		args = append(args, ".")
	} else {
		args = append(args, base)
	}
	cmd := exec.CommandContext(runCtx, "grep", args...)
	if isDir {
		cmd.Dir = base
	}
	return parseColonGrepOutput(cmd, base, isDir, maxResults)
}

func parseColonGrepOutput(cmd *exec.Cmd, base string, isDir bool, maxResults int) ([]GrepMatch, error) {
	out, err := cmd.Output()
	if err != nil {
		var exitErr *exec.ExitError
		if errors.As(err, &exitErr) && exitErr.ExitCode() == 1 {
			return nil, nil
		}
		if errors.As(err, &exitErr) && len(exitErr.Stderr) > 0 {
			return nil, fmt.Errorf("grep: %s", strings.TrimSpace(string(exitErr.Stderr)))
		}
		return nil, err
	}
	var hits []GrepMatch
	scanner := bufio.NewScanner(bytes.NewReader(out))
	scanner.Buffer(make([]byte, 0, 32*1024), 1024*1024)
	for scanner.Scan() {
		raw := scanner.Text()
		// file:line:text
		c1 := strings.IndexByte(raw, ':')
		if c1 <= 0 {
			continue
		}
		rest := raw[c1+1:]
		c2 := strings.IndexByte(rest, ':')
		if c2 <= 0 {
			continue
		}
		lineNo, err := strconv.Atoi(rest[:c2])
		if err != nil {
			continue
		}
		text := rest[c2+1:]
		if len(text) > 300 {
			text = text[:300] + "..."
		}
		file := strings.TrimPrefix(raw[:c1], "./")
		if !isDir && file == "" {
			file = base
		}
		hits = append(hits, GrepMatch{
			File: file,
			Line: lineNo,
			Text: text,
		})
		if len(hits) >= maxResults {
			break
		}
	}
	return hits, nil
}

func globToSimpleRegex(glob string) string {
	var b strings.Builder
	for _, r := range glob {
		switch r {
		case '*':
			b.WriteString(".*")
		case '?':
			b.WriteByte('.')
		case '.', '+', '(', ')', '|', '^', '$', '[', ']', '{', '}', '\\':
			b.WriteByte('\\')
			b.WriteRune(r)
		default:
			b.WriteRune(r)
		}
	}
	return b.String() + "$"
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
