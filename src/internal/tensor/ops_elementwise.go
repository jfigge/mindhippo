// Copyright (c) the mindhippo authors
// SPDX-License-Identifier: Apache-2.0

package tensor

import (
	"fmt"
	"math"
)

// Elementwise operations.
//
// Each one is two functions: what it computes, and what its derivative is. The
// tape machinery in autograd.go handles everything else, which is why adding a
// new operation here is a handful of lines rather than a project.
//
// Operations panic on a shape mismatch rather than returning an error, so that
// expressions chain. See New's comment for why the asymmetry with constructors.

// binaryOp applies a broadcasting elementwise operation.
//
// fwd computes one output element from the two corresponding input elements.
// bwd receives those same two inputs plus the gradient flowing into that output
// position, and returns the contribution to each input.
func binaryOp(a, b *Tensor, name string,
	fwd func(x, y float32) float32,
	bwd func(x, y, g float32) (dx, dy float32),
) *Tensor {
	outShape, err := broadcastShapes(a.shape, b.shape)
	if err != nil {
		panic(fmt.Sprintf("tensor.%s: %v", name, err))
	}

	n := numel(outShape)
	outStrides := strides(outShape)
	// Zero stride on a stretched axis: see effectiveStrides.
	ea := effectiveStrides(a.shape, outShape)
	eb := effectiveStrides(b.shape, outShape)

	data := make([]float32, n)
	idx := make([]int, len(outShape))
	for off := range data {
		unravel(off, outShape, outStrides, idx)
		data[off] = fwd(a.data[ravel(idx, ea)], b.data[ravel(idx, eb)])
	}

	return newFromOp(outShape, data, name, []*Tensor{a, b}, func(g []float32) {
		var ga, gb []float32
		if a.requiresGrad {
			ga = make([]float32, n)
		}
		if b.requiresGrad {
			gb = make([]float32, n)
		}

		idx := make([]int, len(outShape))
		for off := range g {
			unravel(off, outShape, outStrides, idx)
			dx, dy := bwd(a.data[ravel(idx, ea)], b.data[ravel(idx, eb)], g[off])
			if ga != nil {
				ga[off] = dx
			}
			if gb != nil {
				gb[off] = dy
			}
		}

		// The contributions were computed at the broadcast shape. Summing them
		// back down to each parent's own shape is the backward pass of
		// broadcasting — see unbroadcast.
		a.accumulateBroadcast(ga, outShape)
		b.accumulateBroadcast(gb, outShape)
	})
}

// unaryOp applies an elementwise operation to a single tensor. bwd receives the
// input, the output (handy when the derivative is easier to express in terms of
// the result, as for Exp and Sqrt), and the incoming gradient.
func unaryOp(a *Tensor, name string,
	fwd func(x float32) float32,
	bwd func(x, y, g float32) float32,
) *Tensor {
	data := make([]float32, len(a.data))
	for i, v := range a.data {
		data[i] = fwd(v)
	}

	return newFromOp(a.shape, data, name, []*Tensor{a}, func(g []float32) {
		ga := make([]float32, len(a.data))
		for i := range g {
			ga[i] = bwd(a.data[i], data[i], g[i])
		}
		a.accumulate(ga)
	})
}

// Add returns a + b, broadcasting.
//
//	d/da (a + b) = 1,  d/db (a + b) = 1
//
// Addition routes the incoming gradient to both inputs untouched, which is why
// a bias term learns directly from the error above it.
func (t *Tensor) Add(o *Tensor) *Tensor {
	return binaryOp(t, o, "add",
		func(x, y float32) float32 { return x + y },
		func(_, _, g float32) (float32, float32) { return g, g })
}

// Sub returns a - b, broadcasting.
//
//	d/da (a - b) = 1,  d/db (a - b) = -1
func (t *Tensor) Sub(o *Tensor) *Tensor {
	return binaryOp(t, o, "sub",
		func(x, y float32) float32 { return x - y },
		func(_, _, g float32) (float32, float32) { return g, -g })
}

// Mul returns the elementwise product a * b, broadcasting. This is not matrix
// multiplication — see MatMul for that.
//
//	d/da (a*b) = b,  d/db (a*b) = a
//
// Each input's gradient is scaled by the *other* input: the product rule.
func (t *Tensor) Mul(o *Tensor) *Tensor {
	return binaryOp(t, o, "mul",
		func(x, y float32) float32 { return x * y },
		func(x, y, g float32) (float32, float32) { return g * y, g * x })
}

// Div returns the elementwise quotient a / b, broadcasting.
//
//	d/da (a/b) = 1/b,  d/db (a/b) = -a/b²
func (t *Tensor) Div(o *Tensor) *Tensor {
	return binaryOp(t, o, "div",
		func(x, y float32) float32 { return x / y },
		func(x, y, g float32) (float32, float32) {
			return g / y, -g * x / (y * y)
		})
}

// Max returns the elementwise maximum of a and b, broadcasting.
//
//	d/da max(a,b) = 1 if a >= b else 0   (and the mirror for b)
//
// At a tie the gradient goes entirely to a. The function is not differentiable
// there; any consistent choice will do, and routing to one side rather than
// splitting keeps ReLU's familiar behaviour when it is built on this.
func (t *Tensor) Max(o *Tensor) *Tensor {
	return binaryOp(t, o, "max",
		func(x, y float32) float32 {
			if x >= y {
				return x
			}
			return y
		},
		func(x, y, g float32) (float32, float32) {
			if x >= y {
				return g, 0
			}
			return 0, g
		})
}

// Neg returns -a.
//
//	d/da (-a) = -1
func (t *Tensor) Neg() *Tensor {
	return unaryOp(t, "neg",
		func(x float32) float32 { return -x },
		func(_, _, g float32) float32 { return -g })
}

// Exp returns e^a elementwise.
//
//	d/da e^a = e^a
//
// The one derivative that is its own function, which is why it is everywhere in
// this field: softmax, the normal distribution, and every gating unit.
func (t *Tensor) Exp() *Tensor {
	return unaryOp(t, "exp",
		func(x float32) float32 { return float32(math.Exp(float64(x))) },
		func(_, y, g float32) float32 { return g * y })
}

// Log returns the natural logarithm elementwise.
//
//	d/da ln(a) = 1/a
func (t *Tensor) Log() *Tensor {
	return unaryOp(t, "log",
		func(x float32) float32 { return float32(math.Log(float64(x))) },
		func(x, _, g float32) float32 { return g / x })
}

// Sqrt returns the square root elementwise.
//
//	d/da sqrt(a) = 1 / (2*sqrt(a))
func (t *Tensor) Sqrt() *Tensor {
	return unaryOp(t, "sqrt",
		func(x float32) float32 { return float32(math.Sqrt(float64(x))) },
		func(_, y, g float32) float32 { return g / (2 * y) })
}

// Tanh returns the hyperbolic tangent elementwise.
//
//	d/da tanh(a) = 1 - tanh²(a)
//
// It squashes the whole real line into (-1, 1), and its derivative is expressed
// entirely in terms of its own output — which is why it was the default hidden
// activation for decades, and why it survives inside LSTM gates today.
func (t *Tensor) Tanh() *Tensor {
	return unaryOp(t, "tanh",
		func(x float32) float32 { return float32(math.Tanh(float64(x))) },
		func(_, y, g float32) float32 { return g * (1 - y*y) })
}

// Clamp limits every element to the range [lo, hi].
//
//	d/da clamp(a) = 1 inside the range, 0 outside
//
// Elements outside the range are held at the boundary, so moving them changes
// nothing and their gradient is zero. The derivative at exactly lo or hi is
// undefined; this treats the boundaries as inside.
func (t *Tensor) Clamp(lo, hi float32) *Tensor {
	if lo > hi {
		panic(fmt.Sprintf("tensor.Clamp: lo %g is above hi %g", lo, hi))
	}
	return unaryOp(t, fmt.Sprintf("clamp(%g,%g)", lo, hi),
		func(x float32) float32 {
			return min(max(x, lo), hi)
		},
		func(x, _, g float32) float32 {
			if x < lo || x > hi {
				return 0
			}
			return g
		})
}

// Abs returns the absolute value elementwise.
//
//	d/da |a| = sign(a)
//
// The derivative at exactly zero is undefined; this returns 0 there.
func (t *Tensor) Abs() *Tensor {
	return unaryOp(t, "abs",
		func(x float32) float32 {
			if x < 0 {
				return -x
			}
			return x
		},
		func(x, _, g float32) float32 {
			switch {
			case x > 0:
				return g
			case x < 0:
				return -g
			default:
				return 0
			}
		})
}

// Pow raises every element to a fixed power.
//
//	d/da a^p = p * a^(p-1)
func (t *Tensor) Pow(p float32) *Tensor {
	return unaryOp(t, fmt.Sprintf("pow(%g)", p),
		func(x float32) float32 { return float32(math.Pow(float64(x), float64(p))) },
		func(x, _, g float32) float32 {
			return g * p * float32(math.Pow(float64(x), float64(p-1)))
		})
}

// AddScalar adds a constant to every element.
//
//	d/da (a + s) = 1
func (t *Tensor) AddScalar(s float32) *Tensor {
	return unaryOp(t, fmt.Sprintf("addscalar(%g)", s),
		func(x float32) float32 { return x + s },
		func(_, _, g float32) float32 { return g })
}

// MulScalar scales every element by a constant.
//
//	d/da (s*a) = s
func (t *Tensor) MulScalar(s float32) *Tensor {
	return unaryOp(t, fmt.Sprintf("mulscalar(%g)", s),
		func(x float32) float32 { return x * s },
		func(_, _, g float32) float32 { return g * s })
}
