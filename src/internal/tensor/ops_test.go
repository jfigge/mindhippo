// Copyright (c) the mindhippo authors
// SPDX-License-Identifier: Apache-2.0

package tensor

import (
	"slices"
	"strings"
	"testing"
)

// gradcheck asserts that an expression's analytic gradients match central finite
// differences. Every differentiable operation in this package has one.
//
// Inputs are chosen away from the points where a function is not differentiable
// — zero for Abs, ties for Max — because the finite difference straddles the
// kink there and disagrees with any choice the backward pass makes. That is a
// property of the maths, not a bug in either.
func gradcheck(t *testing.T, fn func([]*Tensor) *Tensor, inputs ...*Tensor) {
	t.Helper()
	if err := CheckGradients(fn, inputs, DefaultTolerance); err != nil {
		t.Error(err)
	}
}

// mat is a shorthand for building small test tensors.
func mat(shape []int, data ...float32) *Tensor { return MustNew(shape, data) }

func TestGradElementwiseBinary(t *testing.T) {
	a := mat([]int{2, 2}, 1.5, -2.5, 0.75, 3)
	b := mat([]int{2, 2}, 2, 1.25, -1.5, 0.5)

	for _, tc := range []struct {
		name string
		fn   func(x, y *Tensor) *Tensor
	}{
		{"Add", func(x, y *Tensor) *Tensor { return x.Add(y) }},
		{"Sub", func(x, y *Tensor) *Tensor { return x.Sub(y) }},
		{"Mul", func(x, y *Tensor) *Tensor { return x.Mul(y) }},
		{"Div", func(x, y *Tensor) *Tensor { return x.Div(y) }},
		{"Max", func(x, y *Tensor) *Tensor { return x.Max(y) }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			gradcheck(t, func(in []*Tensor) *Tensor {
				return tc.fn(in[0], in[1]).Sum()
			}, a.Clone(), b.Clone())
		})
	}
}

func TestGradElementwiseUnary(t *testing.T) {
	mixed := mat([]int{2, 2}, 1.5, -2.5, 0.75, -0.4)
	positive := mat([]int{2, 2}, 1.5, 2.5, 0.75, 4)

	for _, tc := range []struct {
		name  string
		input *Tensor
		fn    func(x *Tensor) *Tensor
	}{
		{"Neg", mixed, func(x *Tensor) *Tensor { return x.Neg() }},
		{"Exp", mixed, func(x *Tensor) *Tensor { return x.Exp() }},
		{"Log", positive, func(x *Tensor) *Tensor { return x.Log() }},
		{"Sqrt", positive, func(x *Tensor) *Tensor { return x.Sqrt() }},
		{"Abs", mixed, func(x *Tensor) *Tensor { return x.Abs() }},
		{"Tanh", mixed, func(x *Tensor) *Tensor { return x.Tanh() }},
		// Values kept clear of the clamp boundaries, where the derivative jumps.
		{"Clamp", mixed, func(x *Tensor) *Tensor { return x.Clamp(-2, 2) }},
		{"Pow2", mixed, func(x *Tensor) *Tensor { return x.Pow(2) }},
		{"Pow3", mixed, func(x *Tensor) *Tensor { return x.Pow(3) }},
		{"PowHalf", positive, func(x *Tensor) *Tensor { return x.Pow(0.5) }},
		{"AddScalar", mixed, func(x *Tensor) *Tensor { return x.AddScalar(2.5) }},
		{"MulScalar", mixed, func(x *Tensor) *Tensor { return x.MulScalar(-3) }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			gradcheck(t, func(in []*Tensor) *Tensor {
				return tc.fn(in[0]).Sum()
			}, tc.input.Clone())
		})
	}
}

func TestGradBroadcasting(t *testing.T) {
	// Each case pairs shapes that must stretch, so the backward pass has to sum
	// the gradient back down. This is where broadcasting bugs live.
	for _, tc := range []struct {
		name   string
		a, b   *Tensor
		expect func(x, y *Tensor) *Tensor
	}{
		{
			"row vector against matrix",
			mat([]int{2, 3}, 1, 2, 3, 4, 5, 6),
			mat([]int{3}, 0.5, -1.5, 2),
			func(x, y *Tensor) *Tensor { return x.Add(y) },
		},
		{
			"column against row",
			mat([]int{2, 1}, 1.5, -2),
			mat([]int{1, 3}, 0.5, -1.5, 2),
			func(x, y *Tensor) *Tensor { return x.Mul(y) },
		},
		{
			"scalar against matrix",
			mat([]int{2, 2}, 1, 2, 3, 4),
			mat([]int{1}, 2.5),
			func(x, y *Tensor) *Tensor { return x.Mul(y) },
		},
		{
			"leading axis",
			mat([]int{2, 2, 2}, 1, 2, 3, 4, 5, 6, 7, 8),
			mat([]int{2, 2}, 0.5, -1, 1.5, 2),
			func(x, y *Tensor) *Tensor { return x.Sub(y) },
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			gradcheck(t, func(in []*Tensor) *Tensor {
				return tc.expect(in[0], in[1]).Sum()
			}, tc.a.Clone(), tc.b.Clone())
		})
	}
}

func TestGradReductions(t *testing.T) {
	// Distinct values: MaxAxis and Argmax are ambiguous at a tie.
	x := mat([]int{2, 3}, 1.5, -2.5, 0.75, 3, -1, 4.25)

	for _, tc := range []struct {
		name string
		fn   func(x *Tensor) *Tensor
	}{
		{"Sum", func(x *Tensor) *Tensor { return x.Sum() }},
		{"Mean", func(x *Tensor) *Tensor { return x.Mean() }},
		{"SumAxis0", func(x *Tensor) *Tensor { return x.SumAxis(0, false).Sum() }},
		{"SumAxis1", func(x *Tensor) *Tensor { return x.SumAxis(1, false).Sum() }},
		{"SumAxis1Keep", func(x *Tensor) *Tensor { return x.SumAxis(1, true).Sum() }},
		{"MeanAxis0", func(x *Tensor) *Tensor { return x.MeanAxis(0, false).Sum() }},
		{"MeanAxis1", func(x *Tensor) *Tensor { return x.MeanAxis(1, true).Sum() }},
		{"MaxAxis0", func(x *Tensor) *Tensor { return x.MaxAxis(0, false).Sum() }},
		{"MaxAxis1", func(x *Tensor) *Tensor { return x.MaxAxis(1, true).Sum() }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			gradcheck(t, func(in []*Tensor) *Tensor { return tc.fn(in[0]) }, x.Clone())
		})
	}
}

func TestGradShapeOps(t *testing.T) {
	x := mat([]int{2, 3}, 1.5, -2.5, 0.75, 3, -1, 4.25)
	y := mat([]int{2, 3}, 0.5, 1, -1.5, 2, 2.5, -3)

	t.Run("Reshape", func(t *testing.T) {
		gradcheck(t, func(in []*Tensor) *Tensor {
			return in[0].Reshape(3, 2).Mul(in[0].Reshape(3, 2)).Sum()
		}, x.Clone())
	})
	t.Run("Transpose", func(t *testing.T) {
		gradcheck(t, func(in []*Tensor) *Tensor {
			return in[0].Transpose().Pow(2).Sum()
		}, x.Clone())
	})
	t.Run("Slice", func(t *testing.T) {
		gradcheck(t, func(in []*Tensor) *Tensor {
			return in[0].Slice(1, 1, 3).Pow(2).Sum()
		}, x.Clone())
	})
	t.Run("Concat", func(t *testing.T) {
		gradcheck(t, func(in []*Tensor) *Tensor {
			return Concat(0, in[0], in[1]).Pow(2).Sum()
		}, x.Clone(), y.Clone())
	})
	t.Run("Stack", func(t *testing.T) {
		gradcheck(t, func(in []*Tensor) *Tensor {
			return Stack(0, in[0], in[1]).Pow(2).Sum()
		}, x.Clone(), y.Clone())
	})
	t.Run("Flatten", func(t *testing.T) {
		gradcheck(t, func(in []*Tensor) *Tensor {
			return in[0].Flatten().Pow(3).Sum()
		}, x.Clone())
	})
	t.Run("GatherRows", func(t *testing.T) {
		gradcheck(t, func(in []*Tensor) *Tensor {
			return in[0].GatherRows([]int{2, 0}).Pow(2).Sum()
		}, x.Clone())
	})
}

func TestGatherRows(t *testing.T) {
	x := mat([]int{3, 4},
		1, 2, 3, 4,
		5, 6, 7, 8,
		9, 10, 11, 12)

	got := x.GatherRows([]int{0, 3, 1})
	if want := []int{3, 1}; !slices.Equal(got.Shape(), want) {
		t.Errorf("shape = %v, want %v", got.Shape(), want)
	}
	if want := []float32{1, 8, 10}; !slices.Equal(got.Data(), want) {
		t.Errorf("data = %v, want %v", got.Data(), want)
	}

	assertPanics(t, "non-2D", func() { mat([]int{3}, 1, 2, 3).GatherRows([]int{0}) })
	assertPanics(t, "wrong index count", func() { x.GatherRows([]int{0}) })
	assertPanics(t, "index out of range", func() { x.GatherRows([]int{0, 9, 0}) })
}

func TestClampForward(t *testing.T) {
	x := mat([]int{5}, -5, -1, 0, 1, 5)
	if got, want := x.Clamp(-2, 2).Data(), []float32{-2, -1, 0, 1, 2}; !slices.Equal(got, want) {
		t.Errorf("Clamp = %v, want %v", got, want)
	}
	assertPanics(t, "inverted range", func() { x.Clamp(2, -2) })
}

func TestTanhForward(t *testing.T) {
	x := mat([]int{3}, 0, 100, -100)
	got := x.Tanh().Data()
	if got[0] != 0 {
		t.Errorf("tanh(0) = %v, want 0", got[0])
	}
	if got[1] != 1 || got[2] != -1 {
		t.Errorf("tanh should saturate to +/-1, got %v", got)
	}
}

func TestGradMatMul(t *testing.T) {
	a := mat([]int{2, 3}, 1, 2, 3, 4, 5, 6)
	b := mat([]int{3, 2}, 0.5, -1, 1.5, 2, -2.5, 0.25)

	gradcheck(t, func(in []*Tensor) *Tensor {
		return in[0].MatMul(in[1]).Sum()
	}, a.Clone(), b.Clone())
}

// TestGradCompositeChains is what catches tape-ordering and accumulation bugs
// that the per-operation checks above cannot: those verify one derivative in
// isolation, these verify that the walk combines them correctly.
func TestGradCompositeChains(t *testing.T) {
	t.Run("product and sum", func(t *testing.T) {
		gradcheck(t, func(in []*Tensor) *Tensor {
			return in[0].Mul(in[1]).Add(in[2]).Sum()
		},
			mat([]int{2, 2}, 1, 2, 3, 4),
			mat([]int{2, 2}, 0.5, -1, 1.5, 2),
			mat([]int{2, 2}, 2, 2, 2, 2))
	})

	t.Run("a tensor used twice", func(t *testing.T) {
		// x appears in two places, so its gradient is the sum of both routes.
		// If accumulate ever overwrites instead of adding, this is the test
		// that notices.
		gradcheck(t, func(in []*Tensor) *Tensor {
			x := in[0]
			return x.Mul(x).Add(x).Sum()
		}, mat([]int{3}, 1.5, -2, 0.5))
	})

	t.Run("a tensor used four times", func(t *testing.T) {
		gradcheck(t, func(in []*Tensor) *Tensor {
			x := in[0]
			return x.Mul(x).Add(x.Exp()).Sub(x.MulScalar(3)).Add(x).Sum()
		}, mat([]int{3}, 0.5, -1, 1.25))
	})

	t.Run("broadcast through a chain", func(t *testing.T) {
		gradcheck(t, func(in []*Tensor) *Tensor {
			return in[0].Add(in[1]).Mul(in[0]).Exp().Mean()
		},
			mat([]int{2, 3}, 0.2, -0.3, 0.5, 0.1, -0.4, 0.25),
			mat([]int{3}, 0.5, -0.25, 0.75))
	})

	t.Run("two matmuls and a nonlinearity", func(t *testing.T) {
		// The shape of a real network's forward pass, in miniature.
		gradcheck(t, func(in []*Tensor) *Tensor {
			x, w1, b1, w2 := in[0], in[1], in[2], in[3]
			hidden := x.MatMul(w1).Add(b1).Max(Zeros(1)) // a ReLU, before nn exists
			return hidden.MatMul(w2).Pow(2).Mean()
		},
			mat([]int{2, 3}, 0.5, -1, 1.5, 2, 0.25, -0.75),
			mat([]int{3, 4}, 0.1, 0.2, -0.3, 0.4, 0.5, -0.6, 0.7, 0.8, -0.9, 1, 0.15, -0.25),
			mat([]int{4}, 0.05, -0.1, 0.15, 0.2),
			mat([]int{4, 2}, 0.3, -0.4, 0.5, 0.6, -0.7, 0.8, 0.9, -0.15))
	})

	t.Run("reduction then broadcast back", func(t *testing.T) {
		// The softmax-normalisation shape: subtract a per-row statistic.
		gradcheck(t, func(in []*Tensor) *Tensor {
			x := in[0]
			return x.Sub(x.MeanAxis(1, true)).Pow(2).Sum()
		}, mat([]int{2, 3}, 1, 2, 3, 4, 5, 6))
	})
}

// --- forward-value correctness (gradcheck proves derivatives, not values) ---

func TestForwardValues(t *testing.T) {
	a := mat([]int{2, 2}, 1, 2, 3, 4)
	b := mat([]int{2, 2}, 10, 20, 30, 40)

	for _, tc := range []struct {
		name string
		got  *Tensor
		want []float32
	}{
		{"Add", a.Add(b), []float32{11, 22, 33, 44}},
		{"Sub", b.Sub(a), []float32{9, 18, 27, 36}},
		{"Mul", a.Mul(b), []float32{10, 40, 90, 160}},
		{"Div", b.Div(a), []float32{10, 10, 10, 10}},
		{"Neg", a.Neg(), []float32{-1, -2, -3, -4}},
		{"Max", a.Max(b), []float32{10, 20, 30, 40}},
		{"Pow2", a.Pow(2), []float32{1, 4, 9, 16}},
		{"AddScalar", a.AddScalar(10), []float32{11, 12, 13, 14}},
		{"MulScalar", a.MulScalar(3), []float32{3, 6, 9, 12}},
		{"Sum", a.Sum(), []float32{10}},
		{"Mean", a.Mean(), []float32{2.5}},
		{"SumAxis0", a.SumAxis(0, false), []float32{4, 6}},
		{"SumAxis1", a.SumAxis(1, false), []float32{3, 7}},
		{"MeanAxis0", a.MeanAxis(0, false), []float32{2, 3}},
		{"MaxAxis0", a.MaxAxis(0, false), []float32{3, 4}},
		{"MaxAxis1", a.MaxAxis(1, false), []float32{2, 4}},
		{"Transpose", a.Transpose(), []float32{1, 3, 2, 4}},
		{"Reshape", a.Reshape(4), []float32{1, 2, 3, 4}},
		{"Slice", a.Slice(1, 0, 1), []float32{1, 3}},
		{"Concat", Concat(0, a, b), []float32{1, 2, 3, 4, 10, 20, 30, 40}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if !slices.Equal(tc.got.Data(), tc.want) {
				t.Errorf("got %v, want %v", tc.got.Data(), tc.want)
			}
		})
	}
}

func TestMatMulForward(t *testing.T) {
	// [1 2 3]   [1 2]     [22 28]
	// [4 5 6] x [3 4]  =  [49 64]
	//           [5 6]
	a := mat([]int{2, 3}, 1, 2, 3, 4, 5, 6)
	b := mat([]int{3, 2}, 1, 2, 3, 4, 5, 6)

	got := a.MatMul(b)
	if want := []int{2, 2}; !slices.Equal(got.Shape(), want) {
		t.Fatalf("shape %v, want %v", got.Shape(), want)
	}
	if want := []float32{22, 28, 49, 64}; !slices.Equal(got.Data(), want) {
		t.Errorf("got %v, want %v", got.Data(), want)
	}
}

func TestArgmax(t *testing.T) {
	x := mat([]int{2, 3}, 1, 9, 3, 8, 2, 4)

	if got, want := x.Argmax(1), []int{1, 0}; !slices.Equal(got, want) {
		t.Errorf("Argmax(1) = %v, want %v", got, want)
	}
	if got, want := x.Argmax(0), []int{1, 0, 1}; !slices.Equal(got, want) {
		t.Errorf("Argmax(0) = %v, want %v", got, want)
	}
}

func TestStackShape(t *testing.T) {
	a := mat([]int{2, 2}, 1, 2, 3, 4)
	b := mat([]int{2, 2}, 5, 6, 7, 8)

	got := Stack(0, a, b)
	if want := []int{2, 2, 2}; !slices.Equal(got.Shape(), want) {
		t.Errorf("Stack shape %v, want %v", got.Shape(), want)
	}
	if want := []float32{1, 2, 3, 4, 5, 6, 7, 8}; !slices.Equal(got.Data(), want) {
		t.Errorf("Stack data %v, want %v", got.Data(), want)
	}
}

// --- shape mismatches must panic, and say what went wrong ---

func TestOperationsPanicOnShapeMismatch(t *testing.T) {
	a := mat([]int{2, 3}, 1, 2, 3, 4, 5, 6)
	bad := mat([]int{4}, 1, 2, 3, 4)

	assertPanics(t, "Add mismatched", func() { a.Add(bad) })
	assertPanics(t, "MatMul inner dim", func() { a.MatMul(a) })
	assertPanics(t, "MatMul non-2D", func() { bad.MatMul(bad) })
	assertPanics(t, "Transpose non-2D", func() { bad.Transpose() })
	assertPanics(t, "Reshape wrong size", func() { a.Reshape(5) })
	assertPanics(t, "Slice bad axis", func() { a.Slice(9, 0, 1) })
	assertPanics(t, "Slice bad range", func() { a.Slice(1, 2, 1) })
	assertPanics(t, "SumAxis bad axis", func() { a.SumAxis(7, false) })
	assertPanics(t, "Concat no tensors", func() { Concat(0) })
	assertPanics(t, "Concat bad axis", func() { Concat(9, a, a) })
	assertPanics(t, "Concat rank mismatch", func() { Concat(0, a, bad) })
	assertPanics(t, "Concat dim mismatch", func() {
		Concat(0, a, mat([]int{2, 4}, 1, 2, 3, 4, 5, 6, 7, 8))
	})
	assertPanics(t, "Stack no tensors", func() { Stack(0) })
	assertPanics(t, "Stack shape mismatch", func() { Stack(0, a, bad) })
}

func TestPanicMessageNamesBothShapes(t *testing.T) {
	defer func() {
		r := recover()
		if r == nil {
			t.Fatal("expected a panic")
		}
		msg, _ := r.(string)
		for _, want := range []string{"(2, 3)", "(4)", "add"} {
			if !strings.Contains(msg, want) {
				t.Errorf("panic message %q should mention %q", msg, want)
			}
		}
	}()
	mat([]int{2, 3}, 1, 2, 3, 4, 5, 6).Add(mat([]int{4}, 1, 2, 3, 4))
}
