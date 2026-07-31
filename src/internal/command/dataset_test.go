// Copyright (c) the mindhippo authors
// SPDX-License-Identifier: Apache-2.0

package command

import (
	"encoding/json"
	"strings"
	"testing"
)

// subsetDir is the committed 200-example MNIST fixture, relative to this package.
const subsetDir = "../../testdata/mnist-subset"

func TestDatasetInfo(t *testing.T) {
	out, err := run(t, "dataset", "info", "--dir", subsetDir, "--part", "train")
	if err != nil {
		t.Fatalf("dataset info: %v", err)
	}

	for _, want := range []string{
		"mnist-train",
		"examples:   100",
		"[784]",
		"scale255",
		"value range: [0, 1]",
		"class balance:",
	} {
		if !strings.Contains(out, want) {
			t.Errorf("output should contain %q:\n%s", want, out)
		}
	}
}

func TestDatasetInfoJSON(t *testing.T) {
	out, err := run(t, "dataset", "info", "--dir", subsetDir, "--part", "test", "--format", "json")
	if err != nil {
		t.Fatalf("dataset info --format json: %v", err)
	}

	var got struct {
		Name        string  `json:"name"`
		Examples    int     `json:"examples"`
		Shape       []int   `json:"shape"`
		Classes     int     `json:"classes"`
		Transform   string  `json:"transform"`
		ClassCounts []int   `json:"class_counts"`
		Min         float32 `json:"min"`
		Max         float32 `json:"max"`
	}
	if err := json.Unmarshal([]byte(out), &got); err != nil {
		t.Fatalf("output is not JSON: %v\n%s", err, out)
	}

	if got.Name != "mnist-test" || got.Examples != 100 {
		t.Errorf("name %q, examples %d", got.Name, got.Examples)
	}
	if len(got.Shape) != 1 || got.Shape[0] != 784 {
		t.Errorf("shape %v, want [784]", got.Shape)
	}
	if got.Classes != 10 || len(got.ClassCounts) != 10 {
		t.Errorf("classes %d, counts %v", got.Classes, got.ClassCounts)
	}
	if got.Transform != "scale255" {
		t.Errorf("transform %q", got.Transform)
	}
	if got.Min != 0 || got.Max != 1 {
		t.Errorf("value range [%v, %v], want [0, 1]", got.Min, got.Max)
	}
	// The fixture is balanced ten per digit by construction.
	for digit, count := range got.ClassCounts {
		if count != 10 {
			t.Errorf("digit %d appears %d times, want 10", digit, count)
		}
	}
}

func TestDatasetInfoDrawsExamples(t *testing.T) {
	out, err := run(t, "dataset", "info", "--dir", subsetDir, "--show", "2")
	if err != nil {
		t.Fatalf("dataset info --show: %v", err)
	}

	if got := strings.Count(out, "— label "); got != 2 {
		t.Errorf("drew %d examples, want 2:\n%s", got, out)
	}
	// The renderer's densest character should appear; a blank canvas would mean
	// the pixels never made it through.
	if !strings.Contains(out, "@@") {
		t.Errorf("the drawn examples look blank:\n%s", out)
	}
}

func TestDatasetInfoShowIsClampedToTheDataset(t *testing.T) {
	// Asking for more examples than exist should draw what there is, not panic.
	out, err := run(t, "dataset", "info", "--dir", subsetDir, "--show", "1000")
	if err != nil {
		t.Fatalf("dataset info: %v", err)
	}
	if got := strings.Count(out, "— label "); got != 100 {
		t.Errorf("drew %d examples, want the 100 that exist", got)
	}
}

func TestDatasetInfoReportsAMissingDataset(t *testing.T) {
	_, err := run(t, "dataset", "info", "--dir", t.TempDir())
	if err == nil {
		t.Fatal("a missing dataset should be an error")
	}
	if !strings.Contains(err.Error(), "make dataset") {
		t.Errorf("error %q should name the command that fetches it", err)
	}
}

func TestDatasetInfoRejectsAnUnknownPart(t *testing.T) {
	if _, err := run(t, "dataset", "info", "--dir", subsetDir, "--part", "validation"); err == nil {
		t.Error("an unknown part should be rejected")
	}
}

func TestDatasetInfoRejectsAnUnknownFormat(t *testing.T) {
	if _, err := run(t, "dataset", "info", "--dir", subsetDir, "--format", "yaml"); err == nil {
		t.Error("an unknown format should be rejected")
	}
}

func TestDatasetCommandsAreRegistered(t *testing.T) {
	out, err := run(t, "dataset", "--help")
	if err != nil {
		t.Fatalf("dataset --help: %v", err)
	}
	for _, want := range []string{"fetch", "info"} {
		if !strings.Contains(out, want) {
			t.Errorf("dataset help should list %q:\n%s", want, out)
		}
	}
	// The help must state the no-implicit-download rule; it is a project
	// guarantee, not an implementation detail.
	if !strings.Contains(out, "never downloaded implicitly") {
		t.Errorf("dataset help should state that nothing downloads implicitly:\n%s", out)
	}
}

func TestDatasetFetchFlagsExist(t *testing.T) {
	// The fetch path itself reaches the network, so it is exercised by
	// internal/data's httptest-backed tests rather than here. This only checks
	// the command is wired up with the flag it documents.
	out, err := run(t, "dataset", "fetch", "--help")
	if err != nil {
		t.Fatalf("dataset fetch --help: %v", err)
	}
	for _, want := range []string{"--dir", "SHA-256"} {
		if !strings.Contains(out, want) {
			t.Errorf("fetch help should mention %q:\n%s", want, out)
		}
	}
}

func TestEnvOr(t *testing.T) {
	if got := envOr("MINDHIPPO_TEST_UNSET_VAR", "fallback"); got != "fallback" {
		t.Errorf("envOr with an unset variable = %q, want %q", got, "fallback")
	}
	t.Setenv("MINDHIPPO_TEST_SET_VAR", "from-env")
	if got := envOr("MINDHIPPO_TEST_SET_VAR", "fallback"); got != "from-env" {
		t.Errorf("envOr with a set variable = %q, want %q", got, "from-env")
	}
	t.Setenv("MINDHIPPO_TEST_EMPTY_VAR", "")
	if got := envOr("MINDHIPPO_TEST_EMPTY_VAR", "fallback"); got != "fallback" {
		t.Errorf("an empty variable should fall back, got %q", got)
	}
}
