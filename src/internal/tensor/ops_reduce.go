// Copyright (c) the mindhippo authors
// SPDX-License-Identifier: Apache-2.0

package tensor

import "fmt"

// Reductions.
//
// Here is the observation that makes this file and the broadcasting in shape.go
// click into place:
//
//	the backward pass of a reduction is a broadcast,
//	and the backward pass of a broadcast is a reduction.
//
// Summing ten numbers into one means each of the ten contributed equally, so the
// gradient of the sum flows back to all ten unchanged — a broadcast. Stretching
// one number across ten positions means it influenced all ten, so their
// gradients sum on the way back — a reduction. They are the same duality seen
// from either end, and once you have it, every backward pass in this package is
// predictable.
//
// All accumulation is in float64 and narrowed on the way out. Summing 60000
// float32 values in float32 loses several digits by the end; in float64 it does
// not, and the cost is nothing.

// Sum reduces the whole tensor to a single value.
//
//	d/dxᵢ Σx = 1 for every i
func (t *Tensor) Sum() *Tensor {
	var acc float64
	for _, v := range t.data {
		acc += float64(v)
	}

	return newFromOp([]int{1}, []float32{float32(acc)}, "sum", []*Tensor{t}, func(g []float32) {
		ga := make([]float32, len(t.data))
		for i := range ga {
			ga[i] = g[0] // one number, broadcast back to every element
		}
		t.accumulate(ga)
	})
}

// Mean reduces the whole tensor to its arithmetic mean.
//
//	d/dxᵢ (Σx / n) = 1/n
func (t *Tensor) Mean() *Tensor {
	n := float64(len(t.data))
	var acc float64
	for _, v := range t.data {
		acc += float64(v)
	}

	return newFromOp([]int{1}, []float32{float32(acc / n)}, "mean", []*Tensor{t}, func(g []float32) {
		share := g[0] / float32(n)
		ga := make([]float32, len(t.data))
		for i := range ga {
			ga[i] = share
		}
		t.accumulate(ga)
	})
}

// axisPlan is the shared setup for every axis reduction: where each input
// element lands in the output, and what the output shape is.
type axisPlan struct {
	outShape  []int // final shape, with the axis kept or dropped
	inStrides []int // strides of the input
	outEff    []int // effective strides mapping an input index to an output offset
	outLen    int   // number of output elements
	axisLen   int   // size of the reduced axis
	idx       []int // scratch, one slot per input axis
}

func (t *Tensor) planAxis(axis int, keepDims bool, op string) axisPlan {
	if axis < 0 || axis >= len(t.shape) {
		panic(fmt.Sprintf("tensor.%s: axis %d out of range for shape %s",
			op, axis, shapeString(t.shape)))
	}

	// The axis collapses to size 1. Reading the output through effective strides
	// then gives every input position along that axis the same destination,
	// which is exactly the grouping a reduction needs.
	kept := append([]int(nil), t.shape...)
	kept[axis] = 1

	out := kept
	if !keepDims {
		out = squeezeAxis(t.shape, axis)
	}

	return axisPlan{
		outShape:  out,
		inStrides: strides(t.shape),
		outEff:    effectiveStrides(kept, t.shape),
		outLen:    numel(kept),
		axisLen:   t.shape[axis],
		idx:       make([]int, len(t.shape)),
	}
}

// squeezeAxis removes one axis from a shape. Removing the only axis leaves (1)
// rather than an empty shape — mindhippo has no zero-dimensional tensors, and a
// single value is represented as a one-element vector throughout.
func squeezeAxis(shape []int, axis int) []int {
	if len(shape) == 1 {
		return []int{1}
	}
	out := make([]int, 0, len(shape)-1)
	out = append(out, shape[:axis]...)
	return append(out, shape[axis+1:]...)
}

// SumAxis sums along one axis. With keepDims the axis is retained with size 1,
// which is what keeps the result broadcastable against the input — the usual
// need when normalising.
func (t *Tensor) SumAxis(axis int, keepDims bool) *Tensor {
	p := t.planAxis(axis, keepDims, "SumAxis")

	acc := make([]float64, p.outLen)
	for off, v := range t.data {
		unravel(off, t.shape, p.inStrides, p.idx)
		acc[ravel(p.idx, p.outEff)] += float64(v)
	}

	data := make([]float32, p.outLen)
	for i, v := range acc {
		data[i] = float32(v)
	}

	return newFromOp(p.outShape, data, "sumaxis", []*Tensor{t}, func(g []float32) {
		ga := make([]float32, len(t.data))
		idx := make([]int, len(t.shape))
		for off := range ga {
			unravel(off, t.shape, p.inStrides, idx)
			ga[off] = g[ravel(idx, p.outEff)] // one gradient, shared along the axis
		}
		t.accumulate(ga)
	})
}

// MeanAxis averages along one axis.
func (t *Tensor) MeanAxis(axis int, keepDims bool) *Tensor {
	p := t.planAxis(axis, keepDims, "MeanAxis")
	n := float32(p.axisLen)

	acc := make([]float64, p.outLen)
	for off, v := range t.data {
		unravel(off, t.shape, p.inStrides, p.idx)
		acc[ravel(p.idx, p.outEff)] += float64(v)
	}

	data := make([]float32, p.outLen)
	for i, v := range acc {
		data[i] = float32(v / float64(p.axisLen))
	}

	return newFromOp(p.outShape, data, "meanaxis", []*Tensor{t}, func(g []float32) {
		ga := make([]float32, len(t.data))
		idx := make([]int, len(t.shape))
		for off := range ga {
			unravel(off, t.shape, p.inStrides, idx)
			ga[off] = g[ravel(idx, p.outEff)] / n
		}
		t.accumulate(ga)
	})
}

// MaxAxis takes the maximum along one axis.
//
// The gradient flows only to the element that won. Every other element could
// have been anything smaller without changing the result, so its derivative is
// zero — which is also why max-pooling trains only the pixels it selected.
func (t *Tensor) MaxAxis(axis int, keepDims bool) *Tensor {
	p := t.planAxis(axis, keepDims, "MaxAxis")

	data := make([]float32, p.outLen)
	winner := make([]int, p.outLen) // input offset of the max, for the backward pass
	seen := make([]bool, p.outLen)

	for off, v := range t.data {
		unravel(off, t.shape, p.inStrides, p.idx)
		o := ravel(p.idx, p.outEff)
		if !seen[o] || v > data[o] {
			data[o], winner[o], seen[o] = v, off, true
		}
	}

	return newFromOp(p.outShape, data, "maxaxis", []*Tensor{t}, func(g []float32) {
		ga := make([]float32, len(t.data))
		for o, in := range winner {
			ga[in] += g[o]
		}
		t.accumulate(ga)
	})
}

// Argmax returns the index of the largest element along an axis, for each
// position of the remaining axes — the classifier's answer, given its scores.
//
// It returns plain ints, not a tensor: picking an index is a step function, and
// a step function has a zero derivative everywhere it is defined. There is
// nothing to backpropagate through, which is why training uses cross-entropy on
// the scores and saves the argmax for reporting.
func (t *Tensor) Argmax(axis int) []int {
	p := t.planAxis(axis, false, "Argmax")

	best := make([]float32, p.outLen)
	out := make([]int, p.outLen)
	seen := make([]bool, p.outLen)

	for off, v := range t.data {
		unravel(off, t.shape, p.inStrides, p.idx)
		o := ravel(p.idx, p.outEff)
		if !seen[o] || v > best[o] {
			best[o], out[o], seen[o] = v, p.idx[axis], true
		}
	}
	return out
}
