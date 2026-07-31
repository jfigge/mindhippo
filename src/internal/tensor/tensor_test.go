// Copyright (c) the mindhippo authors
// SPDX-License-Identifier: Apache-2.0

package tensor

import (
	"math"
	"math/rand/v2"
	"slices"
	"strings"
	"testing"
)

func TestNew(t *testing.T) {
	got, err := New([]int{2, 3}, []float32{1, 2, 3, 4, 5, 6})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	if !slices.Equal(got.Shape(), []int{2, 3}) {
		t.Errorf("Shape() = %v, want [2 3]", got.Shape())
	}
	if got.Dims() != 2 {
		t.Errorf("Dims() = %d, want 2", got.Dims())
	}
	if got.Len() != 6 {
		t.Errorf("Len() = %d, want 6", got.Len())
	}
}

func TestNewRejectsBadInput(t *testing.T) {
	if _, err := New([]int{2, 3}, []float32{1, 2, 3}); err == nil {
		t.Error("New with too few elements should fail")
	}
	if _, err := New([]int{0}, nil); err == nil {
		t.Error("New with a zero dimension should fail")
	}
	assertPanics(t, "MustNew", func() { MustNew([]int{2}, []float32{1}) })
	assertPanics(t, "Zeros with bad shape", func() { Zeros(0) })
}

func TestShapeIsACopy(t *testing.T) {
	x := Zeros(2, 3)
	s := x.Shape()
	s[0] = 99
	if x.Shape()[0] != 2 {
		t.Error("mutating the result of Shape() changed the tensor")
	}
}

func TestConstructors(t *testing.T) {
	if got := Zeros(2, 2).Data(); !slices.Equal(got, []float32{0, 0, 0, 0}) {
		t.Errorf("Zeros = %v", got)
	}
	if got := Ones(3).Data(); !slices.Equal(got, []float32{1, 1, 1}) {
		t.Errorf("Ones = %v", got)
	}
	if got := Full(2.5, 2).Data(); !slices.Equal(got, []float32{2.5, 2.5}) {
		t.Errorf("Full = %v", got)
	}
	if got := Arange(4).Data(); !slices.Equal(got, []float32{0, 1, 2, 3}) {
		t.Errorf("Arange = %v", got)
	}
	if got := Scalar(7); got.Len() != 1 || got.Data()[0] != 7 {
		t.Errorf("Scalar = %v", got.Data())
	}
}

func TestFromRows(t *testing.T) {
	got, err := FromRows([]float32{1, 2}, []float32{3, 4}, []float32{5, 6})
	if err != nil {
		t.Fatalf("FromRows: %v", err)
	}
	if !slices.Equal(got.Shape(), []int{3, 2}) {
		t.Errorf("shape = %v, want [3 2]", got.Shape())
	}
	if !slices.Equal(got.Data(), []float32{1, 2, 3, 4, 5, 6}) {
		t.Errorf("data = %v", got.Data())
	}

	if _, err := FromRows(); err == nil {
		t.Error("FromRows with no rows should fail")
	}
	if _, err := FromRows([]float32{1, 2}, []float32{3}); err == nil {
		t.Error("FromRows with ragged rows should fail")
	}
}

func TestRandIsReproducibleFromASeed(t *testing.T) {
	// Determinism is a project-wide guarantee, not an accident: every draw comes
	// from an explicitly passed source, so the same seed gives the same tensor.
	newSrc := func() *rand.Rand { return rand.New(rand.NewPCG(42, 7)) }

	a := Rand(newSrc(), 4, 4)
	b := Rand(newSrc(), 4, 4)
	if !slices.Equal(a.Data(), b.Data()) {
		t.Error("Rand with the same seed produced different values")
	}

	c := Randn(newSrc(), 4, 4)
	d := Randn(newSrc(), 4, 4)
	if !slices.Equal(c.Data(), d.Data()) {
		t.Error("Randn with the same seed produced different values")
	}

	// Different seeds should differ.
	e := Rand(rand.New(rand.NewPCG(1, 1)), 4, 4)
	if slices.Equal(a.Data(), e.Data()) {
		t.Error("Rand with a different seed produced identical values")
	}
}

func TestRandRanges(t *testing.T) {
	r := rand.New(rand.NewPCG(1, 2))
	for _, v := range Rand(r, 1000).Data() {
		if v < 0 || v >= 1 {
			t.Fatalf("Rand produced %v, want [0, 1)", v)
		}
	}
}

func TestRandnIsRoughlyStandardNormal(t *testing.T) {
	// Box-Muller should give mean 0, standard deviation 1. Loose bounds: this
	// checks the transform is not wrong, not that the generator is good.
	x := Randn(rand.New(rand.NewPCG(3, 4)), 10000)

	var sum, sumSq float64
	for _, v := range x.Data() {
		sum += float64(v)
		sumSq += float64(v) * float64(v)
	}
	n := float64(x.Len())
	mean := sum / n
	std := math.Sqrt(sumSq/n - mean*mean)

	if math.Abs(mean) > 0.05 {
		t.Errorf("mean = %v, want about 0", mean)
	}
	if math.Abs(std-1) > 0.05 {
		t.Errorf("standard deviation = %v, want about 1", std)
	}
}

func TestRandnHandlesOddCounts(t *testing.T) {
	// Box-Muller produces samples in pairs; an odd count must not overrun.
	if got := Randn(rand.New(rand.NewPCG(5, 6)), 5); got.Len() != 5 {
		t.Errorf("Len() = %d, want 5", got.Len())
	}
}

func TestAtAndSet(t *testing.T) {
	x := Zeros(2, 3)
	x.Set(7, 1, 2)

	if got := x.At(1, 2); got != 7 {
		t.Errorf("At(1,2) = %v, want 7", got)
	}
	if got := x.Data()[5]; got != 7 {
		t.Errorf("row-major offset for (1,2) should be 5, data = %v", x.Data())
	}

	assertPanics(t, "wrong index count", func() { x.At(1) })
	assertPanics(t, "index out of range", func() { x.At(9, 0) })
	assertPanics(t, "negative index", func() { x.At(-1, 0) })
}

func TestClone(t *testing.T) {
	x := mat([]int{2}, 1, 2).RequiresGrad(true)
	c := x.Clone()

	c.Data()[0] = 99
	if x.Data()[0] != 1 {
		t.Error("Clone should not share data")
	}
	if c.NeedsGrad() {
		t.Error("Clone should be detached from the graph")
	}
}

func TestItem(t *testing.T) {
	v, err := Scalar(3.5).Item()
	if err != nil {
		t.Fatalf("Item: %v", err)
	}
	if v != 3.5 {
		t.Errorf("Item() = %v, want 3.5", v)
	}
	if _, err := Zeros(2, 2).Item(); err == nil {
		t.Error("Item on a multi-element tensor should fail")
	}
}

func TestString(t *testing.T) {
	x := mat([]int{2, 2}, 1, 2.5, -3, 4)
	got := x.String()

	for _, want := range []string{"(2, 2)", "1", "2.5", "-3", "4"} {
		if !strings.Contains(got, want) {
			t.Errorf("String() should contain %q:\n%s", want, got)
		}
	}
	if lines := strings.Count(got, "\n"); lines != 2 {
		t.Errorf("a (2,2) tensor should render over 3 lines, got %d newlines:\n%s", lines, got)
	}
}

func TestStringNamesTheOperation(t *testing.T) {
	x := mat([]int{2}, 1, 2).RequiresGrad(true)
	if got := x.Exp().String(); !strings.Contains(got, "exp") {
		t.Errorf("String() of an operation result should name it:\n%s", got)
	}
}

func TestStringTruncatesLargeTensors(t *testing.T) {
	got := Zeros(100, 100).String()
	if !strings.Contains(got, "more") {
		t.Errorf("a large tensor should be truncated:\n%s", got)
	}
	if len(got) > 200 {
		t.Errorf("truncated output is still %d characters long", len(got))
	}
}

func TestStringOfVector(t *testing.T) {
	if got := mat([]int{3}, 1, 2, 3).String(); !strings.Contains(got, "1 2 3") {
		t.Errorf("1-D String() = %q", got)
	}
}
