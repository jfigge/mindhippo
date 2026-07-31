// Copyright (c) the mindhippo authors
// SPDX-License-Identifier: Apache-2.0

package nn

import (
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/jfigge/mindhippo/internal/tensor"
)

func seeded() *rand.Rand { return rand.New(rand.NewPCG(42, 7)) }

func mat(shape []int, data ...float32) *tensor.Tensor { return tensor.MustNew(shape, data) }

// gradcheck runs an expression through the tensor package's numerical gradient
// checker. Layers and losses get the same scrutiny as raw operations: a layer is
// only a composition, but a composition assembled wrongly is still wrong.
func gradcheck(t *testing.T, fn func([]*tensor.Tensor) *tensor.Tensor, inputs ...*tensor.Tensor) {
	t.Helper()
	if err := tensor.CheckGradients(fn, inputs, tensor.DefaultTolerance); err != nil {
		t.Error(err)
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

// --- layers ---

func TestDenseForwardShape(t *testing.T) {
	d := NewDense(3, 4, seeded())
	out := d.Forward(tensor.Zeros(5, 3))

	if want := []int{5, 4}; !slices.Equal(out.Shape(), want) {
		t.Errorf("output shape %v, want %v", out.Shape(), want)
	}
	if got := ParameterCount(d); got != 3*4+4 {
		t.Errorf("parameter count = %d, want %d", got, 3*4+4)
	}
}

func TestDenseComputesAffineMap(t *testing.T) {
	// Fixed weights, so the arithmetic is checkable by hand.
	d := NewDense(2, 2, seeded(), WithInit(Constant(2)), WithBiasInit(Constant(1)))

	// [1 2] . [[2 2] [2 2]] + [1 1] = [6+1, 6+1]
	got := d.Forward(mat([]int{1, 2}, 1, 2))
	if want := []float32{7, 7}; !slices.Equal(got.Data(), want) {
		t.Errorf("got %v, want %v", got.Data(), want)
	}
}

func TestDenseWithoutBias(t *testing.T) {
	d := NewDense(3, 4, seeded(), WithoutBias())
	if got := len(d.Parameters()); got != 1 {
		t.Errorf("a bias-free layer has %d parameters, want 1", got)
	}
	if got := ParameterCount(d); got != 12 {
		t.Errorf("parameter count = %d, want 12", got)
	}
	if out := d.Forward(tensor.Zeros(2, 3)); !slices.Equal(out.Shape(), []int{2, 4}) {
		t.Errorf("shape %v", out.Shape())
	}
}

func TestDenseRejectsBadInput(t *testing.T) {
	d := NewDense(3, 4, seeded())
	assertPanics(t, "wrong feature count", func() { d.Forward(tensor.Zeros(2, 5)) })
	assertPanics(t, "wrong rank", func() { d.Forward(tensor.Zeros(2, 3, 4)) })
	assertPanics(t, "bad dimensions", func() { NewDense(0, 4, seeded()) })
}

func TestDenseParametersRequireGrad(t *testing.T) {
	for _, p := range NewDense(2, 3, seeded()).Parameters() {
		if !p.NeedsGrad() {
			t.Error("every parameter must require a gradient, or nothing will train it")
		}
	}
}

func TestGradThroughLayers(t *testing.T) {
	d := NewDense(3, 2, seeded(), WithInit(Constant(0.5)), WithBiasInit(Constant(0.25)))

	gradcheck(t, func(in []*tensor.Tensor) *tensor.Tensor {
		return d.Forward(in[0]).Sum()
	}, mat([]int{2, 3}, 0.5, -1, 1.5, 2, 0.25, -0.75))

	// And with respect to the weights themselves, which is what actually trains.
	gradcheck(t, func(in []*tensor.Tensor) *tensor.Tensor {
		x := mat([]int{2, 3}, 0.5, -1, 1.5, 2, 0.25, -0.75)
		return x.MatMul(in[0]).Add(in[1]).Pow(2).Sum()
	}, mat([]int{3, 2}, 0.1, 0.2, -0.3, 0.4, 0.5, -0.6), mat([]int{2}, 0.05, -0.1))
}

// --- activations ---

func TestActivationForwardValues(t *testing.T) {
	x := mat([]int{5}, -2, -0.5, 0, 0.5, 2)

	relu := ReLU{}.Forward(x)
	if want := []float32{0, 0, 0, 0.5, 2}; !slices.Equal(relu.Data(), want) {
		t.Errorf("ReLU = %v, want %v", relu.Data(), want)
	}

	leaky := NewLeakyReLU(0.1).Forward(x)
	if want := []float32{-0.2, -0.05, 0, 0.5, 2}; !slices.Equal(leaky.Data(), want) {
		t.Errorf("LeakyReLU = %v, want %v", leaky.Data(), want)
	}

	sig := Sigmoid{}.Forward(x)
	if sig.Data()[2] != 0.5 {
		t.Errorf("sigmoid(0) = %v, want 0.5", sig.Data()[2])
	}
	for i, v := range sig.Data() {
		if v <= 0 || v >= 1 {
			t.Errorf("sigmoid[%d] = %v, want strictly inside (0, 1)", i, v)
		}
	}

	tanh := Tanh{}.Forward(x)
	if tanh.Data()[2] != 0 {
		t.Errorf("tanh(0) = %v, want 0", tanh.Data()[2])
	}
}

func TestReLUDerivativeAtZeroIsZero(t *testing.T) {
	// A documented, arbitrary choice — but it must actually be the choice made.
	x := mat([]int{1}, 0).RequiresGrad(true)
	out := ReLU{}.Forward(x).Sum()
	if err := out.Backward(); err != nil {
		t.Fatalf("Backward: %v", err)
	}
	if got := x.Grad()[0]; got != 0 {
		t.Errorf("relu'(0) = %v, want 0", got)
	}
}

func TestSigmoidSaturatesWithoutNaN(t *testing.T) {
	// Overflow must land on the right value rather than producing NaN.
	x := mat([]int{2}, -1000, 1000)
	got := Sigmoid{}.Forward(x).Data()

	if got[0] != 0 {
		t.Errorf("sigmoid(-1000) = %v, want 0", got[0])
	}
	if got[1] != 1 {
		t.Errorf("sigmoid(1000) = %v, want 1", got[1])
	}
	for i, v := range got {
		if math.IsNaN(float64(v)) {
			t.Errorf("sigmoid produced NaN at %d", i)
		}
	}
}

func TestSoftmaxIsADistribution(t *testing.T) {
	logits := mat([]int{2, 3}, 1, 2, 3, 10, 0, -10)
	probs := NewSoftmax(1).Forward(logits)

	for row := range 2 {
		var sum float32
		for col := range 3 {
			v := probs.At(row, col)
			if v <= 0 || v > 1 {
				t.Errorf("probability [%d,%d] = %v, outside (0, 1]", row, col, v)
			}
			sum += v
		}
		if math.Abs(float64(sum)-1) > 1e-5 {
			t.Errorf("row %d sums to %v, want 1", row, sum)
		}
	}

	// Order is preserved: the largest score gets the largest probability.
	if probs.At(0, 2) <= probs.At(0, 1) {
		t.Error("softmax should preserve the ordering of the scores")
	}
}

func TestSoftmaxSurvivesHugeLogits(t *testing.T) {
	// Without subtracting the row max, exp(1000) is +Inf and the result is NaN.
	probs := NewSoftmax(1).Forward(mat([]int{1, 3}, 1000, 1001, 999))

	var sum float32
	for _, v := range probs.Data() {
		if math.IsNaN(float64(v)) {
			t.Fatalf("softmax produced NaN on large logits: %v", probs.Data())
		}
		sum += v
	}
	if math.Abs(float64(sum)-1) > 1e-5 {
		t.Errorf("sums to %v, want 1", sum)
	}
}

func TestGradThroughActivations(t *testing.T) {
	// Inputs kept off the kinks: ReLU and LeakyReLU are not differentiable at 0.
	x := mat([]int{2, 3}, 0.5, -1.2, 1.5, -0.7, 0.25, 2)

	for _, tc := range []struct {
		name string
		m    Module
	}{
		{"ReLU", ReLU{}},
		{"LeakyReLU", NewLeakyReLU(0.1)},
		{"Sigmoid", Sigmoid{}},
		{"Tanh", Tanh{}},
		{"Softmax", NewSoftmax(1)},
	} {
		t.Run(tc.name, func(t *testing.T) {
			gradcheck(t, func(in []*tensor.Tensor) *tensor.Tensor {
				return tc.m.Forward(in[0]).Sum()
			}, x.Clone())
		})
	}
}

// --- losses ---

func TestMSELoss(t *testing.T) {
	pred := mat([]int{2, 2}, 1, 2, 3, 4)
	target := mat([]int{2, 2}, 1, 0, 3, 0)

	// Squared errors: 0, 4, 0, 16 -> mean 5, sum 20.
	if got := MSELoss(pred, target, ReduceMean).Data()[0]; got != 5 {
		t.Errorf("mean MSE = %v, want 5", got)
	}
	if got := MSELoss(pred, target, ReduceSum).Data()[0]; got != 20 {
		t.Errorf("sum MSE = %v, want 20", got)
	}
}

func TestCrossEntropyLossValue(t *testing.T) {
	// Uniform scores over 4 classes: every probability is 1/4, so the loss is
	// -log(1/4) = log(4) whatever the target.
	logits := mat([]int{1, 4}, 2, 2, 2, 2)
	got := CrossEntropyLoss(logits, []int{0}, ReduceMean).Data()[0]

	if want := float32(math.Log(4)); math.Abs(float64(got-want)) > 1e-5 {
		t.Errorf("loss = %v, want log(4) = %v", got, want)
	}
}

func TestCrossEntropyRewardsConfidenceInTheRightAnswer(t *testing.T) {
	logits := mat([]int{1, 3}, 10, 0, 0)

	right := CrossEntropyLoss(logits, []int{0}, ReduceMean).Data()[0]
	wrong := CrossEntropyLoss(logits, []int{1}, ReduceMean).Data()[0]

	if right >= wrong {
		t.Errorf("confident and right (%v) should cost less than confident and wrong (%v)", right, wrong)
	}
	if right > 0.001 {
		t.Errorf("a confident correct prediction should cost almost nothing, got %v", right)
	}
}

func TestCrossEntropySurvivesHugeLogits(t *testing.T) {
	// The whole reason the softmax is fused into the loss. Computing softmax
	// separately and taking its log would be Inf, then NaN, here.
	logits := mat([]int{2, 3}, 1000, -1000, 0, 500, 500, 500)
	got := CrossEntropyLoss(logits, []int{0, 2}, ReduceMean).Data()[0]

	if math.IsNaN(float64(got)) || math.IsInf(float64(got), 0) {
		t.Fatalf("loss on extreme logits = %v, want a finite number", got)
	}
}

func TestCrossEntropyRejectsBadInput(t *testing.T) {
	logits := mat([]int{2, 3}, 1, 2, 3, 4, 5, 6)

	assertPanics(t, "wrong rank", func() {
		CrossEntropyLoss(mat([]int{3}, 1, 2, 3), []int{0}, ReduceMean)
	})
	assertPanics(t, "target count", func() { CrossEntropyLoss(logits, []int{0}, ReduceMean) })
	assertPanics(t, "target range", func() { CrossEntropyLoss(logits, []int{0, 9}, ReduceMean) })
}

func TestBinaryCrossEntropyLoss(t *testing.T) {
	// A perfect prediction costs about nothing; a confidently wrong one costs a
	// great deal.
	good := BinaryCrossEntropyLoss(mat([]int{2}, 0.999, 0.001), mat([]int{2}, 1, 0), ReduceMean)
	bad := BinaryCrossEntropyLoss(mat([]int{2}, 0.001, 0.999), mat([]int{2}, 1, 0), ReduceMean)

	if good.Data()[0] > 0.01 {
		t.Errorf("a near-perfect prediction cost %v, want almost 0", good.Data()[0])
	}
	if bad.Data()[0] <= good.Data()[0] {
		t.Errorf("confidently wrong (%v) should cost more than right (%v)", bad.Data()[0], good.Data()[0])
	}
}

func TestBinaryCrossEntropyClampsTheEndpoints(t *testing.T) {
	// A saturated sigmoid really does reach exactly 0 and 1 in float32, and
	// log(0) would poison the whole batch.
	got := BinaryCrossEntropyLoss(mat([]int{2}, 0, 1), mat([]int{2}, 1, 0), ReduceMean).Data()[0]

	if math.IsNaN(float64(got)) || math.IsInf(float64(got), 0) {
		t.Fatalf("loss at the endpoints = %v, want finite", got)
	}
}

func TestGradThroughLosses(t *testing.T) {
	t.Run("MSE", func(t *testing.T) {
		gradcheck(t, func(in []*tensor.Tensor) *tensor.Tensor {
			return MSELoss(in[0], mat([]int{2, 2}, 1, 0, 3, 0), ReduceMean)
		}, mat([]int{2, 2}, 1.5, 2, 3, 4))
	})
	t.Run("CrossEntropy", func(t *testing.T) {
		gradcheck(t, func(in []*tensor.Tensor) *tensor.Tensor {
			return CrossEntropyLoss(in[0], []int{2, 0}, ReduceMean)
		}, mat([]int{2, 3}, 0.5, -1, 1.5, 2, 0.25, -0.75))
	})
	t.Run("BinaryCrossEntropy", func(t *testing.T) {
		gradcheck(t, func(in []*tensor.Tensor) *tensor.Tensor {
			probs := Sigmoid{}.Forward(in[0])
			return BinaryCrossEntropyLoss(probs, mat([]int{4}, 1, 0, 1, 0), ReduceMean)
		}, mat([]int{4}, 0.5, -1.2, 1.5, -0.7))
	})
}

func TestAccuracy(t *testing.T) {
	logits := mat([]int{3, 3},
		9, 1, 1, // predicts 0
		1, 9, 1, // predicts 1
		1, 1, 9) // predicts 2

	if got := Accuracy(logits, []int{0, 1, 2}); got != 1 {
		t.Errorf("all correct gave %v, want 1", got)
	}
	if got := Accuracy(logits, []int{0, 0, 0}); math.Abs(got-1.0/3) > 1e-9 {
		t.Errorf("one of three correct gave %v, want 1/3", got)
	}
	assertPanics(t, "target count", func() { Accuracy(logits, []int{0}) })
}

// --- reductions ---

func TestReductionString(t *testing.T) {
	if got := ReduceMean.String(); got != "mean" {
		t.Errorf("ReduceMean = %q", got)
	}
	if got := ReduceSum.String(); got != "sum" {
		t.Errorf("ReduceSum = %q", got)
	}
}
