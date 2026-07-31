// Copyright (c) the mindhippo authors
// SPDX-License-Identifier: Apache-2.0

package model_test

import (
	"math/rand/v2"
	"slices"
	"strings"
	"testing"

	"github.com/jfigge/mindhippo/internal/model"
	"github.com/jfigge/mindhippo/internal/nn"
)

func TestMLPIsRegistered(t *testing.T) {
	if !slices.Contains(model.Architectures(), "mlp") {
		t.Fatalf("mlp should be registered, got %v", model.Architectures())
	}

	a, ok := model.Lookup("mlp")
	if !ok {
		t.Fatal("Lookup(mlp) failed")
	}
	if a.Defaults.Inputs != 784 || a.Defaults.Outputs != 10 {
		t.Errorf("mlp defaults = %+v, want 784 inputs and 10 outputs", a.Defaults)
	}
	if a.Description == "" {
		t.Error("an architecture should describe itself")
	}
}

func TestBuildMLPShape(t *testing.T) {
	m, err := model.Build("mlp", model.Config{Inputs: 784, Outputs: 10, Hidden: []int{128}},
		rand.New(rand.NewPCG(1, 2)))
	if err != nil {
		t.Fatalf("Build: %v", err)
	}

	// 784*128 + 128 + 128*10 + 10
	if got, want := nn.ParameterCount(m), 101770; got != want {
		t.Errorf("parameter count %d, want %d", got, want)
	}

	seq, ok := m.(*nn.Sequential)
	if !ok {
		t.Fatalf("mlp should be a Sequential, got %T", m)
	}
	// Dense, ReLU, Dense — no activation on the output, because
	// CrossEntropyLoss applies its own softmax.
	if got := len(seq.Layers()); got != 3 {
		t.Errorf("%d layers, want 3", got)
	}
	if last := seq.Layers()[2]; !strings.HasPrefix(last.Name(), "Dense") {
		t.Errorf("the last layer is %s; it must emit raw scores, not probabilities", last.Name())
	}
}

func TestBuildMLPWithNoHiddenLayers(t *testing.T) {
	// A degenerate but legal configuration: straight from inputs to outputs.
	m, err := model.Build("mlp", model.Config{Inputs: 4, Outputs: 2},
		rand.New(rand.NewPCG(1, 2)))
	if err != nil {
		t.Fatalf("Build: %v", err)
	}
	if got, want := nn.ParameterCount(m), 4*2+2; got != want {
		t.Errorf("parameter count %d, want %d", got, want)
	}
}

func TestBuildRejectsBadConfiguration(t *testing.T) {
	r := rand.New(rand.NewPCG(1, 2))

	for _, tc := range []struct {
		name string
		cfg  model.Config
	}{
		{"no inputs", model.Config{Inputs: 0, Outputs: 10}},
		{"no outputs", model.Config{Inputs: 784, Outputs: 0}},
		{"negative inputs", model.Config{Inputs: -1, Outputs: 10}},
		{"empty hidden layer", model.Config{Inputs: 8, Outputs: 2, Hidden: []int{4, 0}}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := model.Build("mlp", tc.cfg, r); err == nil {
				t.Error("expected an error")
			}
		})
	}
}

func TestBuildRejectsUnknownArchitecture(t *testing.T) {
	_, err := model.Build("does-not-exist", model.Config{Inputs: 1, Outputs: 1},
		rand.New(rand.NewPCG(1, 2)))
	if err == nil {
		t.Fatal("an unknown architecture should be an error")
	}
	// The message must list what is available, or the user is stuck guessing.
	if !strings.Contains(err.Error(), "mlp") {
		t.Errorf("error %q should list the known architectures", err)
	}

	if _, ok := model.Lookup("does-not-exist"); ok {
		t.Error("Lookup should report an unknown architecture as missing")
	}
}

func TestRegisterRejectsDuplicatesAndBlanks(t *testing.T) {
	assertPanics(t, "duplicate name", func() {
		model.Register(model.Architecture{
			Name:  "mlp",
			Build: func(model.Config, *rand.Rand) (nn.Module, error) { return nil, nil },
		})
	})
	assertPanics(t, "no name", func() {
		model.Register(model.Architecture{
			Build: func(model.Config, *rand.Rand) (nn.Module, error) { return nil, nil },
		})
	})
	assertPanics(t, "no builder", func() {
		model.Register(model.Architecture{Name: "nameless-builder"})
	})
}

func TestBuildIsDeterministic(t *testing.T) {
	cfg := model.Config{Inputs: 8, Outputs: 3, Hidden: []int{5}}

	first, err := model.Build("mlp", cfg, rand.New(rand.NewPCG(7, 7)))
	if err != nil {
		t.Fatalf("Build: %v", err)
	}
	second, err := model.Build("mlp", cfg, rand.New(rand.NewPCG(7, 7)))
	if err != nil {
		t.Fatalf("Build: %v", err)
	}

	a, b := first.Parameters(), second.Parameters()
	for i := range a {
		if !slices.Equal(a[i].Data(), b[i].Data()) {
			t.Errorf("parameter %d differs between two builds with the same seed", i)
		}
	}
}

func assertPanics(t *testing.T, what string, fn func()) {
	t.Helper()
	defer func() {
		if recover() == nil {
			t.Errorf("%s: expected a panic, got none", what)
		}
	}()
	fn()
}
