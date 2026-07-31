// Copyright (c) the mindhippo authors
// SPDX-License-Identifier: Apache-2.0

package models

import (
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/jfigge/mindhippo/internal/model"
	"github.com/jfigge/mindhippo/internal/nn"
	"github.com/jfigge/mindhippo/internal/tensor"
)

func seeded() *rand.Rand { return rand.New(rand.NewPCG(42, 7)) }

func TestBuildMLPLayerOrder(t *testing.T) {
	m, err := buildMLP(model.Config{Inputs: 6, Outputs: 3, Hidden: []int{5, 4}}, seeded())
	if err != nil {
		t.Fatalf("buildMLP: %v", err)
	}

	seq, ok := m.(*nn.Sequential)
	if !ok {
		t.Fatalf("expected a Sequential, got %T", m)
	}

	// Dense, ReLU, Dense, ReLU, Dense — a non-linearity between every pair of
	// dense layers, and none after the last.
	want := []string{"Dense(6, 5)", "ReLU", "Dense(5, 4)", "ReLU", "Dense(4, 3)"}
	got := make([]string, len(seq.Layers()))
	for i, layer := range seq.Layers() {
		got[i] = layer.Name()
	}
	if !slices.Equal(got, want) {
		t.Errorf("layers %v, want %v", got, want)
	}
}

func TestBuildMLPForwardShape(t *testing.T) {
	m, err := buildMLP(model.Config{Inputs: 8, Outputs: 4, Hidden: []int{6}}, seeded())
	if err != nil {
		t.Fatalf("buildMLP: %v", err)
	}

	out := m.Forward(tensor.Zeros(3, 8))
	if got := out.Shape(); !slices.Equal(got, []int{3, 4}) {
		t.Errorf("output shape %v, want [3 4]", got)
	}
}

func TestBuildMLPEmitsRawScores(t *testing.T) {
	// The output layer must have no activation: nn.CrossEntropyLoss applies its
	// own softmax, and a second one in front of it is the classic mistake. Raw
	// scores are not confined to [0, 1] and need not sum to 1, so with weights
	// forced away from zero the outputs should fall outside a distribution.
	m, err := buildMLP(model.Config{Inputs: 4, Outputs: 3}, seeded())
	if err != nil {
		t.Fatalf("buildMLP: %v", err)
	}

	// Push the weights up so the outputs are unmistakably not probabilities.
	for _, p := range m.Parameters() {
		for i := range p.Data() {
			p.Data()[i] += 2
		}
	}

	out := m.Forward(tensor.Ones(1, 4))
	var sum float32
	for _, v := range out.Data() {
		sum += v
	}
	if sum > 0.99 && sum < 1.01 {
		t.Errorf("outputs sum to %v — a softmax appears to have been applied", sum)
	}
}

func TestBuildMLPRejectsBadConfig(t *testing.T) {
	for _, tc := range []struct {
		name string
		cfg  model.Config
	}{
		{"no inputs", model.Config{Inputs: 0, Outputs: 2}},
		{"no outputs", model.Config{Inputs: 2, Outputs: 0}},
		{"negative inputs", model.Config{Inputs: -3, Outputs: 2}},
		{"zero hidden layer", model.Config{Inputs: 4, Outputs: 2, Hidden: []int{3, 0}}},
		{"negative hidden layer", model.Config{Inputs: 4, Outputs: 2, Hidden: []int{-1}}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := buildMLP(tc.cfg, seeded()); err == nil {
				t.Error("expected an error")
			}
		})
	}
}

func TestMLPRegisteredDefaultsMatchMNIST(t *testing.T) {
	a, ok := model.Lookup("mlp")
	if !ok {
		t.Fatal("mlp is not registered")
	}
	// 784 pixels in, 10 digits out — the defaults must fit the dataset the
	// project actually trains on.
	if a.Defaults.Inputs != 784 {
		t.Errorf("default inputs %d, want 784 (28x28)", a.Defaults.Inputs)
	}
	if a.Defaults.Outputs != 10 {
		t.Errorf("default outputs %d, want 10 (one per digit)", a.Defaults.Outputs)
	}
	if len(a.Defaults.Hidden) != 1 || a.Defaults.Hidden[0] != 128 {
		t.Errorf("default hidden %v, want [128]", a.Defaults.Hidden)
	}
}
