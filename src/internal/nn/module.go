// Copyright (c) the mindhippo authors
// SPDX-License-Identifier: Apache-2.0

package nn

import (
	"fmt"
	"strings"

	"github.com/jfigge/mindhippo/internal/tensor"
)

// Module is anything that turns one tensor into another and may own learnable
// parameters. Layers, activations, and whole networks all satisfy it, which is
// what lets a network be a list of things that each satisfy it.
//
// Three methods is the entire abstraction:
//
//   - Forward does the computation, recording itself on the autograd tape.
//   - Parameters returns the tensors an optimiser should update. A module
//     holding sub-modules returns theirs, concatenated, in **declaration
//     order** — feature 40's model file format depends on that order being
//     stable across runs and across two constructions of the same architecture.
//   - Name is for summaries and error messages.
type Module interface {
	Forward(x *tensor.Tensor) *tensor.Tensor
	Parameters() []*tensor.Tensor
	Name() string
}

// Sequential chains modules, feeding each one's output into the next. It is
// itself a Module, so it composes.
type Sequential struct {
	layers []Module
}

// NewSequential builds a chain from the given modules, in order.
func NewSequential(layers ...Module) *Sequential {
	return &Sequential{layers: layers}
}

// Layers returns the chain's modules in order.
func (s *Sequential) Layers() []Module { return s.layers }

// Forward runs x through every layer in turn.
func (s *Sequential) Forward(x *tensor.Tensor) *tensor.Tensor {
	for _, layer := range s.layers {
		x = layer.Forward(x)
	}
	return x
}

// ForwardTrace runs x through the chain and returns **every layer's output**,
// in order, rather than only the last.
//
// It exists so the console can show what the hidden layers are doing. "Hidden
// layer" is an unhelpful name for something you can simply look at: render the
// 128 activations after the first ReLU as a strip that changes while you draw,
// and the abstraction becomes a concrete thing responding to your input.
//
// The extra cost is nothing — the intermediates were computed anyway; this just
// keeps a reference to each instead of letting it fall out of scope.
func (s *Sequential) ForwardTrace(x *tensor.Tensor) []*tensor.Tensor {
	trace := make([]*tensor.Tensor, 0, len(s.layers))
	for _, layer := range s.layers {
		x = layer.Forward(x)
		trace = append(trace, x)
	}
	return trace
}

// Parameters returns every layer's parameters, in layer order.
func (s *Sequential) Parameters() []*tensor.Tensor {
	var params []*tensor.Tensor
	for _, layer := range s.layers {
		params = append(params, layer.Parameters()...)
	}
	return params
}

// Name identifies the module.
func (s *Sequential) Name() string { return "Sequential" }

// ParameterCount is the total number of learnable values in a module — the
// honest measure of how big a model is.
func ParameterCount(m Module) int {
	n := 0
	for _, p := range m.Parameters() {
		n += p.Len()
	}
	return n
}

// Summary renders a module as a table of its layers, their parameter shapes, and
// their parameter counts.
//
// It is a small thing that earns its keep constantly: almost every shape bug
// announces itself as a layer whose parameter count is not what you expected.
func Summary(m Module) string {
	var b strings.Builder
	fmt.Fprintf(&b, "%s\n", m.Name())
	fmt.Fprintf(&b, "%-24s %-20s %10s\n", "layer", "parameters", "count")
	b.WriteString(strings.Repeat("-", 56) + "\n")

	layers := []Module{m}
	if s, ok := m.(*Sequential); ok {
		layers = s.layers
	}

	for _, layer := range layers {
		shapes := make([]string, 0, 2)
		count := 0
		for _, p := range layer.Parameters() {
			shapes = append(shapes, shapeOf(p))
			count += p.Len()
		}
		desc := strings.Join(shapes, " + ")
		if desc == "" {
			desc = "-"
		}
		fmt.Fprintf(&b, "%-24s %-20s %10d\n", layer.Name(), desc, count)
	}

	b.WriteString(strings.Repeat("-", 56) + "\n")
	fmt.Fprintf(&b, "%-24s %-20s %10d\n", "total", "", ParameterCount(m))
	return strings.TrimRight(b.String(), "\n")
}

func shapeOf(t *tensor.Tensor) string {
	parts := make([]string, 0, t.Dims())
	for _, d := range t.Shape() {
		parts = append(parts, fmt.Sprint(d))
	}
	return "(" + strings.Join(parts, ", ") + ")"
}
