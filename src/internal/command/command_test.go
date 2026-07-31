// Copyright (c) the mindhippo authors
// SPDX-License-Identifier: Apache-2.0

package command

import (
	"bytes"
	"encoding/json"
	"os"
	"runtime"
	"strings"
	"testing"

	"github.com/spf13/cobra"

	"github.com/jfigge/mindhippo/internal/version"
)

// run executes a fresh command tree with args, returning stdout and any error.
func run(t *testing.T, args ...string) (string, error) {
	t.Helper()

	var out bytes.Buffer
	root := NewRootCommand()
	root.SetOut(&out)
	root.SetErr(&out)
	root.SetArgs(args)

	err := root.Execute()
	return out.String(), err
}

func TestVersionPrintsTheVersion(t *testing.T) {
	out, err := run(t, "version")
	if err != nil {
		t.Fatalf("version: %v", err)
	}
	if got := strings.TrimSpace(out); got != version.String() {
		t.Errorf("version printed %q, want %q", got, version.String())
	}
}

func TestVersionJSON(t *testing.T) {
	out, err := run(t, "version", "--format", "json")
	if err != nil {
		t.Fatalf("version --format json: %v", err)
	}
	var got map[string]string
	if err := json.Unmarshal([]byte(out), &got); err != nil {
		t.Fatalf("output is not JSON: %v\n%s", err, out)
	}
	if got["version"] != version.String() {
		t.Errorf(`version = %q, want %q`, got["version"], version.String())
	}
}

func TestInfoPrintsEveryField(t *testing.T) {
	out, err := run(t, "info")
	if err != nil {
		t.Fatalf("info: %v", err)
	}
	for _, want := range []string{"version:", "branch:", "commit:", "build time:", "go:", "platform:"} {
		if !strings.Contains(out, want) {
			t.Errorf("info output missing %q:\n%s", want, out)
		}
	}
	if !strings.Contains(out, runtime.Version()) {
		t.Errorf("info output missing Go version %q:\n%s", runtime.Version(), out)
	}
}

func TestInfoJSONRoundTrips(t *testing.T) {
	out, err := run(t, "info", "--format", "json")
	if err != nil {
		t.Fatalf("info --format json: %v", err)
	}
	var got version.Info
	if err := json.Unmarshal([]byte(out), &got); err != nil {
		t.Fatalf("output is not JSON: %v\n%s", err, out)
	}
	if got != version.Current() {
		t.Errorf("info JSON = %+v, want %+v", got, version.Current())
	}
}

func TestUnknownFormatIsAnError(t *testing.T) {
	// Every command inherits --format from the root, so every command must
	// reject a bad one — not just the one that happened to get a test.
	for _, name := range []string{"version", "info"} {
		_, err := run(t, name, "--format", "yaml")
		if err == nil {
			t.Errorf("%s: want an error for --format=yaml, got nil", name)
			continue
		}
		if !strings.Contains(err.Error(), "yaml") {
			t.Errorf("%s: error should name the bad format, got: %v", name, err)
		}
	}
}

func TestOutputFormatRequiresTheFlagToBeRegistered(t *testing.T) {
	// A command attached anywhere other than under NewRootCommand does not
	// inherit --format. That is a wiring mistake, and outputFormat reports it
	// rather than silently pretending the format was "text".
	if _, err := outputFormat(&cobra.Command{}); err == nil {
		t.Fatal("want an error when the format flag is not registered, got nil")
	}
}

func TestUnknownCommandIsAnError(t *testing.T) {
	if _, err := run(t, "summon-gpu"); err == nil {
		t.Fatal("want an error for an unknown command, got nil")
	}
}

func TestCommandsRejectStrayArguments(t *testing.T) {
	for _, name := range []string{"version", "info"} {
		if _, err := run(t, name, "extra"); err == nil {
			t.Errorf("%s: want an error for a stray argument, got nil", name)
		}
	}
}

func TestExecuteRunsTheRealCommandTree(t *testing.T) {
	// Execute is the seam main() calls: it reads os.Args and writes to
	// os.Stdout, which is the one path the buffer-based helper above cannot
	// reach. Swap both, run it for real, and read back what it printed.
	f, err := os.CreateTemp(t.TempDir(), "stdout")
	if err != nil {
		t.Fatalf("CreateTemp: %v", err)
	}

	origArgs, origStdout := os.Args, os.Stdout
	t.Cleanup(func() { os.Args, os.Stdout = origArgs, origStdout })
	os.Args, os.Stdout = []string{"mindhippo", "version"}, f

	if err := Execute(); err != nil {
		t.Fatalf("Execute: %v", err)
	}
	if err := f.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}

	out, err := os.ReadFile(f.Name())
	if err != nil {
		t.Fatalf("ReadFile: %v", err)
	}
	if got := strings.TrimSpace(string(out)); got != version.String() {
		t.Errorf("Execute printed %q, want %q", got, version.String())
	}
}

func TestRootLongDescribesTheProject(t *testing.T) {
	// The premise is the project. If the help text stops saying so, the CLI has
	// started misrepresenting what it is.
	out, err := run(t, "--help")
	if err != nil {
		t.Fatalf("--help: %v", err)
	}
	for _, want := range []string{"from scratch", "pure Go", "no hosted language model"} {
		if !strings.Contains(strings.ToLower(out), strings.ToLower(want)) {
			t.Errorf("root help missing %q:\n%s", want, out)
		}
	}
}
