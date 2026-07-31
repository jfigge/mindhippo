// Copyright (c) the mindhippo authors
// SPDX-License-Identifier: Apache-2.0

package version

import (
	"encoding/json"
	"runtime"
	"strings"
	"testing"
)

func TestCurrentReportsRuntimeFacts(t *testing.T) {
	got := Current()

	if got.GoVersion != runtime.Version() {
		t.Errorf("GoVersion = %q, want %q", got.GoVersion, runtime.Version())
	}
	want := runtime.GOOS + "/" + runtime.GOARCH
	if got.Platform != want {
		t.Errorf("Platform = %q, want %q", got.Platform, want)
	}
	if got.Version != Version {
		t.Errorf("Version = %q, want %q", got.Version, Version)
	}
}

func TestDefaultsMarkADevelopmentBuild(t *testing.T) {
	// These are the unstamped placeholders. A released binary overrides them
	// through -ldflags; if these defaults ever change, the Makefile and the
	// docs that describe them need to change too.
	for _, tc := range []struct{ name, got, want string }{
		{"Version", Version, "dev"},
		{"Commit", Commit, "none"},
		{"Branch", Branch, "none"},
		{"BuildTime", BuildTime, "unknown"},
	} {
		if tc.got != tc.want {
			t.Errorf("%s = %q, want %q", tc.name, tc.got, tc.want)
		}
	}
}

func TestInfoMarshalsToStableJSONKeys(t *testing.T) {
	// The JSON shape is a public interface: `mindhippo info --format=json` is
	// scriptable, so the key names are a compatibility promise.
	b, err := json.Marshal(Current())
	if err != nil {
		t.Fatalf("Marshal: %v", err)
	}
	var round map[string]any
	if err := json.Unmarshal(b, &round); err != nil {
		t.Fatalf("Unmarshal: %v", err)
	}

	for _, key := range []string{"version", "commit", "branch", "build_time", "go_version", "platform"} {
		v, ok := round[key]
		if !ok {
			t.Errorf("missing key %q in %s", key, b)
			continue
		}
		if s, _ := v.(string); strings.TrimSpace(s) == "" {
			t.Errorf("key %q is empty", key)
		}
	}
	if len(round) != 6 {
		t.Errorf("got %d keys, want 6: %s", len(round), b)
	}
}

func TestStringIsTheVersion(t *testing.T) {
	if String() != Version {
		t.Errorf("String() = %q, want %q", String(), Version)
	}
}
