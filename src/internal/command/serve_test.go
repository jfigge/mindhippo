// Copyright (c) the mindhippo authors
// SPDX-License-Identifier: Apache-2.0

package command

import (
	"bytes"
	"context"
	"log/slog"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/spf13/cobra"
)

// runWithContext executes the command tree with a cancellable context, for
// commands like serve that run until interrupted.
func runWithContext(t *testing.T, ctx context.Context, args ...string) (string, error) {
	t.Helper()

	var out bytes.Buffer
	root := NewRootCommand()
	root.SetOut(&out)
	root.SetErr(&out)
	root.SetArgs(args)

	err := root.ExecuteContext(ctx)
	return out.String(), err
}

func TestServeStartsAndShutsDownCleanly(t *testing.T) {
	dir := t.TempDir()
	modelPath := filepath.Join(dir, "digits.mh")

	// A real trained model, so the banner has something to report.
	if out, err := run(t, "train", "mlp",
		"--data", subsetDir, "--epochs", "2", "--batch", "16", "--hidden", "8",
		"--seed", "42", "--out", modelPath); err != nil {
		t.Fatalf("train: %v\n%s", err, out)
	}

	ctx, cancel := context.WithCancel(context.Background())

	type result struct {
		out string
		err error
	}
	done := make(chan result, 1)
	go func() {
		out, err := runWithContext(t, ctx, "serve",
			"--models", dir, "--addr", "127.0.0.1:0", "--log-level", "error")
		done <- result{out, err}
	}()

	// Give it a moment to bind and print, then ask it to stop.
	time.Sleep(300 * time.Millisecond)
	cancel()

	select {
	case got := <-done:
		if got.err != nil {
			t.Fatalf("serve: %v\n%s", got.err, got.out)
		}
		for _, want := range []string{"mindhippo serving on", "digits", "mlp", "stopped"} {
			if !strings.Contains(got.out, want) {
				t.Errorf("serve output should contain %q:\n%s", want, got.out)
			}
		}
	case <-time.After(20 * time.Second):
		t.Fatal("serve did not stop when its context was cancelled")
	}
}

func TestServeAnswersRequests(t *testing.T) {
	dir := t.TempDir()
	if out, err := run(t, "train", "mlp",
		"--data", subsetDir, "--epochs", "2", "--batch", "16", "--hidden", "8",
		"--seed", "42", "--out", filepath.Join(dir, "digits.mh")); err != nil {
		t.Fatalf("train: %v\n%s", err, out)
	}

	// A fixed loopback port, retried past the small chance of a clash.
	const addr = "127.0.0.1:8399"

	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(cancel)

	go func() {
		_, _ = runWithContext(t, ctx, "serve",
			"--models", dir, "--addr", addr, "--log-level", "error")
	}()

	base := "http://" + addr
	deadline := time.Now().Add(10 * time.Second)
	var ready bool
	for time.Now().Before(deadline) {
		resp, err := http.Get(base + "/v1/ready")
		if err == nil {
			_ = resp.Body.Close()
			ready = resp.StatusCode == http.StatusOK
			if ready {
				break
			}
		}
		time.Sleep(25 * time.Millisecond)
	}
	if !ready {
		t.Skip("could not bind " + addr + "; another process may be using it")
	}

	resp, err := http.Get(base + "/v1/models")
	if err != nil {
		t.Fatalf("GET /v1/models: %v", err)
	}
	defer func() { _ = resp.Body.Close() }()

	body := new(bytes.Buffer)
	if _, err := body.ReadFrom(resp.Body); err != nil {
		t.Fatalf("reading body: %v", err)
	}
	if !strings.Contains(body.String(), "digits") {
		t.Errorf("the served model should be listed: %s", body)
	}
}

func TestServeWarnsAboutANonLoopbackAddress(t *testing.T) {
	// Binding a public address must be loud: the API has no authentication.
	ctx, cancel := context.WithCancel(context.Background())

	done := make(chan string, 1)
	go func() {
		out, _ := runWithContext(t, ctx, "serve",
			"--models", t.TempDir(), "--addr", "0.0.0.0:8398", "--log-level", "error")
		done <- out
	}()

	time.Sleep(300 * time.Millisecond)
	cancel()

	select {
	case out := <-done:
		if !strings.Contains(out, "WARNING") {
			t.Errorf("binding 0.0.0.0 should warn:\n%s", out)
		}
		if !strings.Contains(out, "authentication") {
			t.Errorf("the warning should say why:\n%s", out)
		}
	case <-time.After(20 * time.Second):
		t.Fatal("serve did not stop")
	}
}

func TestServeReportsAnEmptyModelDirectory(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())

	done := make(chan string, 1)
	go func() {
		out, _ := runWithContext(t, ctx, "serve",
			"--models", t.TempDir(), "--addr", "127.0.0.1:0", "--log-level", "error")
		done <- out
	}()

	time.Sleep(300 * time.Millisecond)
	cancel()

	select {
	case out := <-done:
		if !strings.Contains(out, "no models loaded") {
			t.Errorf("an empty directory should be reported:\n%s", out)
		}
		if !strings.Contains(out, "mindhippo train") {
			t.Errorf("it should say how to get one:\n%s", out)
		}
	case <-time.After(20 * time.Second):
		t.Fatal("serve did not stop")
	}
}

func TestServeRejectsABadAddress(t *testing.T) {
	_, err := runWithContext(t, context.Background(), "serve",
		"--models", t.TempDir(), "--addr", "not-an-address", "--log-level", "error")
	if err == nil {
		t.Error("an unbindable address should be an error")
	}
}

func TestParseLogLevel(t *testing.T) {
	for name, want := range map[string]slog.Level{
		"debug": slog.LevelDebug,
		"info":  slog.LevelInfo,
		"warn":  slog.LevelWarn,
		"error": slog.LevelError,
	} {
		got, err := parseLogLevel(name)
		if err != nil {
			t.Errorf("parseLogLevel(%q): %v", name, err)
		}
		if got != want {
			t.Errorf("parseLogLevel(%q) = %v, want %v", name, got, want)
		}
	}

	if _, err := parseLogLevel("chatty"); err == nil {
		t.Error("an unknown level should be an error")
	}
	if _, err := runWithContext(t, context.Background(), "serve", "--log-level", "chatty"); err == nil {
		t.Error("serve should reject an unknown log level")
	}
}

func TestServeUsesEnvironmentDefaults(t *testing.T) {
	t.Setenv("MINDHIPPO_MODELS", "/some/configured/path")

	// A fresh tree so the flag default is read now, with the variable set.
	cmd := findCommand(t, NewRootCommand(), "serve")
	if got := cmd.Flags().Lookup("models").DefValue; got != "/some/configured/path" {
		t.Errorf("--models default = %q, want the environment value", got)
	}
}

func findCommand(t *testing.T, root *cobra.Command, name string) *cobra.Command {
	t.Helper()

	for _, c := range root.Commands() {
		if c.Name() == name {
			return c
		}
	}
	t.Fatalf("command %q not found", name)
	return nil
}

func TestMain(m *testing.M) {
	// Keep the package's own test output clean of server logs.
	slog.SetDefault(slog.New(slog.NewTextHandler(os.Stderr, &slog.HandlerOptions{
		Level: slog.LevelError,
	})))
	os.Exit(m.Run())
}
