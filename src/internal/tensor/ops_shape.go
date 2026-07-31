// Copyright (c) the mindhippo authors
// SPDX-License-Identifier: Apache-2.0

package tensor

import "fmt"

// Shape-manipulating operations.
//
// These move elements around without doing arithmetic on them, which makes their
// derivatives especially clean: if the forward pass permutes elements, the
// backward pass applies the inverse permutation to the gradient. Nothing is
// scaled, because nothing was scaled.

// Reshape reinterprets the tensor with a new shape covering the same number of
// elements.
//
// The result **shares** the underlying data — it is a view, not a copy, exactly
// as reshape works in NumPy and PyTorch. That is safe here because no operation
// mutates a tensor that is part of a graph.
//
//	backward: the gradient has the same element count, so it passes straight
//	through; only the shape label changes.
func (t *Tensor) Reshape(shape ...int) *Tensor {
	mustValidate(shape)
	if numel(shape) != len(t.data) {
		panic(fmt.Sprintf("tensor.Reshape: cannot reshape %s (%d elements) to %s (%d elements)",
			shapeString(t.shape), len(t.data), shapeString(shape), numel(shape)))
	}

	return newFromOp(shape, t.data, "reshape", []*Tensor{t}, func(g []float32) {
		t.accumulate(g)
	})
}

// Flatten collapses the tensor to a single axis.
func (t *Tensor) Flatten() *Tensor { return t.Reshape(len(t.data)) }

// Transpose swaps the two axes of a 2-D tensor.
//
//	backward: transpose the gradient back.
func (t *Tensor) Transpose() *Tensor {
	if len(t.shape) != 2 {
		panic(fmt.Sprintf("tensor.Transpose: needs a 2-D tensor, got %s", shapeString(t.shape)))
	}
	m, n := t.shape[0], t.shape[1]

	data := make([]float32, len(t.data))
	for i := range m {
		for j := range n {
			data[j*m+i] = t.data[i*n+j]
		}
	}

	return newFromOp([]int{n, m}, data, "transpose", []*Tensor{t}, func(g []float32) {
		ga := make([]float32, len(t.data))
		for i := range m {
			for j := range n {
				ga[i*n+j] = g[j*m+i]
			}
		}
		t.accumulate(ga)
	})
}

// Slice takes a contiguous range [start, end) along one axis.
//
//	backward: scatter the gradient back into the positions it came from; every
//	element outside the slice had no influence, so its gradient is zero.
func (t *Tensor) Slice(axis, start, end int) *Tensor {
	if axis < 0 || axis >= len(t.shape) {
		panic(fmt.Sprintf("tensor.Slice: axis %d out of range for shape %s",
			axis, shapeString(t.shape)))
	}
	if start < 0 || end > t.shape[axis] || start >= end {
		panic(fmt.Sprintf("tensor.Slice: range [%d, %d) invalid for axis %d of shape %s",
			start, end, axis, shapeString(t.shape)))
	}

	outShape := append([]int(nil), t.shape...)
	outShape[axis] = end - start

	inStrides := strides(t.shape)
	outStrides := strides(outShape)

	// Offsets into the source, one per output element, computed once and reused
	// by the backward pass — the mapping is small and fixed.
	srcOff := make([]int, numel(outShape))
	idx := make([]int, len(outShape))
	for off := range srcOff {
		unravel(off, outShape, outStrides, idx)
		idx[axis] += start
		srcOff[off] = ravel(idx, inStrides)
	}

	data := make([]float32, len(srcOff))
	for i, src := range srcOff {
		data[i] = t.data[src]
	}

	return newFromOp(outShape, data, "slice", []*Tensor{t}, func(g []float32) {
		ga := make([]float32, len(t.data))
		for i, src := range srcOff {
			ga[src] += g[i]
		}
		t.accumulate(ga)
	})
}

// GatherRows selects one element from each row of a 2-D tensor: element
// indices[i] of row i. The result has shape (rows, 1).
//
// This is what a classification loss needs — "how confident was the model in the
// answer that was actually correct?" — for each example in the batch.
//
//	backward: the gradient reaches only the selected elements. Every other score
//	in the row could have been anything without changing what was picked.
//
// The alternative, multiplying by a one-hot matrix, computes the same thing but
// allocates rows x classes floats to do it. That is harmless for ten digit
// classes and ruinous for a language model's vocabulary.
func (t *Tensor) GatherRows(indices []int) *Tensor {
	if len(t.shape) != 2 {
		panic(fmt.Sprintf("tensor.GatherRows: needs a 2-D tensor, got %s", shapeString(t.shape)))
	}
	rows, cols := t.shape[0], t.shape[1]
	if len(indices) != rows {
		panic(fmt.Sprintf("tensor.GatherRows: %d indices for %d rows", len(indices), rows))
	}

	picked := make([]int, rows)
	data := make([]float32, rows)
	for i, c := range indices {
		if c < 0 || c >= cols {
			panic(fmt.Sprintf("tensor.GatherRows: index %d at row %d out of range for %d columns",
				c, i, cols))
		}
		picked[i] = i*cols + c
		data[i] = t.data[picked[i]]
	}

	return newFromOp([]int{rows, 1}, data, "gatherrows", []*Tensor{t}, func(g []float32) {
		ga := make([]float32, len(t.data))
		for i, off := range picked {
			ga[off] += g[i]
		}
		t.accumulate(ga)
	})
}

// Concat joins tensors along one axis. Every input must have the same shape
// apart from that axis.
//
//	backward: each input gets back exactly the slice of the gradient that came
//	from it.
func Concat(axis int, ts ...*Tensor) *Tensor {
	if len(ts) == 0 {
		panic("tensor.Concat: needs at least one tensor")
	}
	first := ts[0]
	if axis < 0 || axis >= len(first.shape) {
		panic(fmt.Sprintf("tensor.Concat: axis %d out of range for shape %s",
			axis, shapeString(first.shape)))
	}

	outShape := append([]int(nil), first.shape...)
	outShape[axis] = 0
	for i, t := range ts {
		if len(t.shape) != len(first.shape) {
			panic(fmt.Sprintf("tensor.Concat: tensor %d has shape %s, want %d axes like %s",
				i, shapeString(t.shape), len(first.shape), shapeString(first.shape)))
		}
		for ax := range t.shape {
			if ax != axis && t.shape[ax] != first.shape[ax] {
				panic(fmt.Sprintf(
					"tensor.Concat: tensor %d has shape %s, incompatible with %s on axis %d",
					i, shapeString(t.shape), shapeString(first.shape), ax,
				))
			}
		}
		outShape[axis] += t.shape[axis]
	}

	outStrides := strides(outShape)
	data := make([]float32, numel(outShape))

	// Record where each input's elements landed, so backward is a lookup.
	dstOff := make([][]int, len(ts))
	offset := 0
	for i, t := range ts {
		inStrides := strides(t.shape)
		dst := make([]int, len(t.data))
		idx := make([]int, len(t.shape))
		for off := range t.data {
			unravel(off, t.shape, inStrides, idx)
			idx[axis] += offset
			d := ravel(idx, outStrides)
			dst[off] = d
			data[d] = t.data[off]
		}
		dstOff[i] = dst
		offset += t.shape[axis]
	}

	return newFromOp(outShape, data, "concat", ts, func(g []float32) {
		for i, t := range ts {
			if !t.requiresGrad {
				continue
			}
			ga := make([]float32, len(t.data))
			for off, d := range dstOff[i] {
				ga[off] = g[d]
			}
			t.accumulate(ga)
		}
	})
}

// Stack joins tensors of identical shape along a new axis, so stacking n
// tensors of shape (a, b) along axis 0 gives (n, a, b).
//
// It is Concat with each input first given a length-1 axis to be joined on,
// which is all "stack" ever means.
func Stack(axis int, ts ...*Tensor) *Tensor {
	if len(ts) == 0 {
		panic("tensor.Stack: needs at least one tensor")
	}
	expanded := make([]*Tensor, len(ts))
	for i, t := range ts {
		if !sameShape(t.shape, ts[0].shape) {
			panic(fmt.Sprintf("tensor.Stack: tensor %d has shape %s, want %s",
				i, shapeString(t.shape), shapeString(ts[0].shape)))
		}
		expanded[i] = t.Reshape(insertAxis(t.shape, axis)...)
	}
	return Concat(axis, expanded...)
}

// insertAxis returns shape with a size-1 axis inserted at position axis.
func insertAxis(shape []int, axis int) []int {
	if axis < 0 || axis > len(shape) {
		panic(fmt.Sprintf("tensor: axis %d out of range for shape %s", axis, shapeString(shape)))
	}
	out := make([]int, 0, len(shape)+1)
	out = append(out, shape[:axis]...)
	out = append(out, 1)
	return append(out, shape[axis:]...)
}
