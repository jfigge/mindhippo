// Copyright (c) the mindhippo authors
// SPDX-License-Identifier: Apache-2.0

package tensor

import (
	"fmt"
	"math"
	"math/rand/v2"
	"strings"
)

// Tensor is an n-dimensional array of float32 and, when it takes part in a
// differentiable computation, a node in the tape that records how it was made.
//
// The first four fields are the array. The last four are the tape: op names the
// operation that produced this tensor, parents are the tensors it was produced
// from, and backward is the closure that knows how to push this node's gradient
// to those parents. A tensor with no parents is a **leaf** — an input or a
// learnable parameter, and the thing an optimiser updates.
//
// Data is row-major and contiguous. No operation mutates a tensor that is part
// of a graph; every operation allocates its output, because an in-place update
// would silently invalidate gradients computed from the old values.
type Tensor struct {
	shape []int
	data  []float32
	grad  []float32

	requiresGrad bool
	op           string
	parents      []*Tensor
	backward     func()
}

// New builds a tensor from a shape and its data, which must have exactly
// numel(shape) elements. The slice is retained, not copied.
//
// Constructors return errors; operations panic. The asymmetry is deliberate — a
// bad shape at construction is usually bad input, while a shape mismatch in the
// middle of an expression is a programming error, and threading an error return
// through every arithmetic operation would make the maths unreadable.
func New(shape []int, data []float32) (*Tensor, error) {
	if err := validateShape(shape); err != nil {
		return nil, err
	}
	if n := numel(shape); len(data) != n {
		return nil, fmt.Errorf("shape %s needs %d elements, got %d",
			shapeString(shape), n, len(data))
	}
	return &Tensor{shape: append([]int(nil), shape...), data: data}, nil
}

// MustNew is New for shapes known to be valid at the call site — test fixtures,
// literals, and internal construction. It panics rather than returning an error.
func MustNew(shape []int, data []float32) *Tensor {
	t, err := New(shape, data)
	if err != nil {
		panic("tensor: " + err.Error())
	}
	return t
}

// newRaw builds a tensor from an already-validated shape and data, skipping the
// checks and the shape copy. Internal use only, on the hot path of every op.
func newRaw(shape []int, data []float32) *Tensor {
	return &Tensor{shape: shape, data: data}
}

// Scalar builds a one-element tensor of shape (1). Losses reduce to this, and
// Backward may only be called on it.
func Scalar(v float32) *Tensor {
	return newRaw([]int{1}, []float32{v})
}

// Full builds a tensor with every element set to v.
func Full(v float32, shape ...int) *Tensor {
	mustValidate(shape)
	data := make([]float32, numel(shape))
	for i := range data {
		data[i] = v
	}
	return newRaw(shape, data)
}

// Zeros builds a tensor of zeros.
func Zeros(shape ...int) *Tensor {
	mustValidate(shape)
	return newRaw(shape, make([]float32, numel(shape)))
}

// Ones builds a tensor of ones.
func Ones(shape ...int) *Tensor { return Full(1, shape...) }

// Arange builds the vector [0, 1, ..., n-1]. Handy for tests and indexing.
func Arange(n int) *Tensor {
	data := make([]float32, n)
	for i := range data {
		data[i] = float32(i)
	}
	return MustNew([]int{n}, data)
}

// Rand builds a tensor of uniform samples in [0, 1).
//
// The source is passed in, never taken from the global one. Every random draw in
// mindhippo is reproducible from a seed, and a package-level source would make
// that impossible to guarantee.
func Rand(r *rand.Rand, shape ...int) *Tensor {
	mustValidate(shape)
	data := make([]float32, numel(shape))
	for i := range data {
		data[i] = r.Float32()
	}
	return newRaw(shape, data)
}

// Randn builds a tensor of standard normal samples, via the Box-Muller
// transform: two uniforms in (0, 1] become two independent N(0, 1) samples as
// sqrt(-2 ln u) * cos(2 pi v) and the same with sin.
func Randn(r *rand.Rand, shape ...int) *Tensor {
	mustValidate(shape)
	data := make([]float32, numel(shape))
	for i := 0; i < len(data); i += 2 {
		// 1-Float64() lands in (0, 1], keeping the logarithm finite.
		u, v := 1-r.Float64(), r.Float64()
		radius := math.Sqrt(-2 * math.Log(u))
		angle := 2 * math.Pi * v
		data[i] = float32(radius * math.Cos(angle))
		if i+1 < len(data) {
			data[i+1] = float32(radius * math.Sin(angle))
		}
	}
	return newRaw(shape, data)
}

// FromRows builds a 2-D tensor from equal-length rows.
func FromRows(rows ...[]float32) (*Tensor, error) {
	if len(rows) == 0 {
		return nil, fmt.Errorf("FromRows: need at least one row")
	}
	width := len(rows[0])
	data := make([]float32, 0, len(rows)*width)
	for i, row := range rows {
		if len(row) != width {
			return nil, fmt.Errorf("FromRows: row %d has %d elements, want %d", i, len(row), width)
		}
		data = append(data, row...)
	}
	return New([]int{len(rows), width}, data)
}

func mustValidate(shape []int) {
	if err := validateShape(shape); err != nil {
		panic("tensor: " + err.Error())
	}
}

// Shape returns a copy of the tensor's dimensions.
func (t *Tensor) Shape() []int { return append([]int(nil), t.shape...) }

// Dims is the number of axes.
func (t *Tensor) Dims() int { return len(t.shape) }

// Len is the total number of elements.
func (t *Tensor) Len() int { return len(t.data) }

// Data returns the underlying values. It is not a copy — writing to it is how
// optimisers update parameters, and is a mistake anywhere else.
func (t *Tensor) Data() []float32 { return t.data }

// Grad returns the accumulated gradient, or nil if none has been computed.
func (t *Tensor) Grad() []float32 { return t.grad }

// Op returns the name of the operation that produced this tensor; empty for a
// leaf.
func (t *Tensor) Op() string { return t.op }

// At reads a single element by its per-axis index.
func (t *Tensor) At(idx ...int) float32 { return t.data[t.offsetOf(idx)] }

// Set writes a single element by its per-axis index.
func (t *Tensor) Set(v float32, idx ...int) { t.data[t.offsetOf(idx)] = v }

func (t *Tensor) offsetOf(idx []int) int {
	if len(idx) != len(t.shape) {
		panic(fmt.Sprintf("tensor: %d indices for shape %s", len(idx), shapeString(t.shape)))
	}
	st := strides(t.shape)
	off := 0
	for i, v := range idx {
		if v < 0 || v >= t.shape[i] {
			panic(fmt.Sprintf("tensor: index %d out of range for axis %d of shape %s",
				v, i, shapeString(t.shape)))
		}
		off += v * st[i]
	}
	return off
}

// Clone returns an independent copy of the data, detached from the graph.
func (t *Tensor) Clone() *Tensor {
	return newRaw(append([]int(nil), t.shape...), append([]float32(nil), t.data...))
}

// Item returns the single value of a one-element tensor.
func (t *Tensor) Item() (float32, error) {
	if len(t.data) != 1 {
		return 0, fmt.Errorf("Item: tensor has %d elements, want 1", len(t.data))
	}
	return t.data[0], nil
}

// String renders the tensor for humans: its shape, then its values, one row per
// line for 2-D. Large tensors are truncated, since a 60000x784 dump helps nobody.
func (t *Tensor) String() string {
	const maxElems = 64

	var b strings.Builder
	fmt.Fprintf(&b, "Tensor%s", shapeString(t.shape))
	if t.op != "" {
		fmt.Fprintf(&b, " from %s", t.op)
	}
	b.WriteString("\n")

	if len(t.data) > maxElems {
		fmt.Fprintf(&b, "  [%s, ... %d more]", formatRow(t.data[:8]), len(t.data)-8)
		return b.String()
	}

	width := len(t.data)
	if len(t.shape) >= 2 {
		width = t.shape[len(t.shape)-1]
	}
	for start := 0; start < len(t.data); start += width {
		fmt.Fprintf(&b, "  [%s]\n", formatRow(t.data[start:start+width]))
	}
	return strings.TrimRight(b.String(), "\n")
}

func formatRow(vs []float32) string {
	parts := make([]string, len(vs))
	for i, v := range vs {
		parts[i] = strconv32(v)
	}
	return strings.Join(parts, " ")
}

func strconv32(v float32) string {
	return strings.TrimRight(strings.TrimRight(fmt.Sprintf("%.4f", v), "0"), ".")
}
