// Copyright (c) the mindhippo authors
// SPDX-License-Identifier: Apache-2.0

package nn

import (
	"fmt"
	"math/rand/v2"

	"github.com/jfigge/mindhippo/internal/tensor"
)

// Dense is a fully connected layer: y = x·W + b.
//
// That is the whole thing. A weight matrix, a bias vector, one matrix multiply,
// and one broadcast addition. Every "deep learning layer" mystique dissolves at
// this point — what makes a network powerful is stacking these with a
// non-linearity between them, not any complexity inside one.
//
// Shapes are batch-first: input (batch, in), weights (in, out), bias (out),
// output (batch, out). The bias broadcasts across the batch, which is exactly
// what "the same bias for every example" means.
type Dense struct {
	W, B *tensor.Tensor

	in, out int
	useBias bool
}

// DenseOption customises a Dense layer at construction.
type DenseOption func(*denseConfig)

type denseConfig struct {
	init     Initializer
	biasInit Initializer
	useBias  bool
}

// WithInit sets the weight initialiser. The default is HeNormal, because the
// default activation in this project is ReLU.
func WithInit(init Initializer) DenseOption {
	return func(c *denseConfig) { c.init = init }
}

// WithBiasInit sets the bias initialiser. The default is zeros.
func WithBiasInit(init Initializer) DenseOption {
	return func(c *denseConfig) { c.biasInit = init }
}

// WithoutBias builds a layer with no bias term.
func WithoutBias() DenseOption {
	return func(c *denseConfig) { c.useBias = false }
}

// NewDense builds a dense layer mapping `in` features to `out` features, drawing
// its initial weights from r.
func NewDense(in, out int, r *rand.Rand, opts ...DenseOption) *Dense {
	if in < 1 || out < 1 {
		panic(fmt.Sprintf("nn.NewDense: dimensions must be positive, got in=%d out=%d", in, out))
	}

	cfg := denseConfig{init: HeNormal, biasInit: Zeros, useBias: true}
	for _, opt := range opts {
		opt(&cfg)
	}

	d := &Dense{
		W:       cfg.init(r, in, out).RequiresGrad(true),
		in:      in,
		out:     out,
		useBias: cfg.useBias,
	}
	if cfg.useBias {
		d.B = cfg.biasInit(r, out).RequiresGrad(true)
	}
	return d
}

// Forward computes x·W + b.
func (d *Dense) Forward(x *tensor.Tensor) *tensor.Tensor {
	if x.Dims() != 2 {
		panic(fmt.Sprintf("nn.Dense: expected a (batch, %d) input, got %d axes", d.in, x.Dims()))
	}
	if got := x.Shape()[1]; got != d.in {
		panic(fmt.Sprintf("nn.Dense: expected %d input features, got %d", d.in, got))
	}

	y := x.MatMul(d.W)
	if d.useBias {
		y = y.Add(d.B)
	}
	return y
}

// Parameters returns the weights and, if present, the bias — always in that
// order, so serialisation can rely on it.
func (d *Dense) Parameters() []*tensor.Tensor {
	if !d.useBias {
		return []*tensor.Tensor{d.W}
	}
	return []*tensor.Tensor{d.W, d.B}
}

// Name identifies the layer and its shape.
func (d *Dense) Name() string { return fmt.Sprintf("Dense(%d, %d)", d.in, d.out) }

// In and Out report the layer's feature dimensions.
func (d *Dense) In() int  { return d.in }
func (d *Dense) Out() int { return d.out }
