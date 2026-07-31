// Copyright (c) the mindhippo authors
// SPDX-License-Identifier: Apache-2.0

package tensor

import "fmt"

// MatMul is the 2-D matrix product: (m, k) x (k, n) -> (m, n).
//
// This one operation is where essentially all of a neural network's arithmetic
// happens. A dense layer is a matrix product; so is attention, four times over.
//
// # The backward pass
//
// With C = A·B, the gradient of the loss L with respect to each input is
//
//	dL/dA = dL/dC · Bᵀ
//	dL/dB = Aᵀ · dL/dC
//
// which is worth deriving once rather than memorising. Element-wise,
// C[i,j] = Σₖ A[i,k]·B[k,j], so A[i,k] appears in every output of row i, scaled
// by B[k,j]. Summing its influence over that row:
//
//	dL/dA[i,k] = Σⱼ dL/dC[i,j] · B[k,j]
//
// which is exactly row i of dL/dC dotted with row k of B — that is, dL/dC · Bᵀ.
// The mirror argument gives dL/dB. The transposes are not a trick; they fall out
// of asking which outputs each input touched.
//
// # Performance
//
// This is the naive triple loop, ordered i,k,j so the innermost loop walks
// contiguous memory in both the output row and the B row. It is deliberately
// left unoptimised: feature 140 replaces it with blocked, parallel kernels
// behind this exact signature, and keeps this implementation as the reference
// the fast path is differential-tested against. Do not optimise it here.
func (t *Tensor) MatMul(o *Tensor) *Tensor {
	if len(t.shape) != 2 || len(o.shape) != 2 {
		panic(fmt.Sprintf("tensor.MatMul: needs two 2-D tensors, got %s and %s",
			shapeString(t.shape), shapeString(o.shape)))
	}
	m, k := t.shape[0], t.shape[1]
	inner, n := o.shape[0], o.shape[1]
	if k != inner {
		panic(fmt.Sprintf(
			"tensor.MatMul: inner dimensions do not match: %s x %s (%d vs %d)",
			shapeString(t.shape), shapeString(o.shape), k, inner,
		))
	}

	data := make([]float32, m*n)
	for i := range m {
		out := data[i*n : i*n+n]
		for kk := range k {
			a := t.data[i*k+kk]
			row := o.data[kk*n : kk*n+n]
			for j := range out {
				out[j] += a * row[j]
			}
		}
	}

	return newFromOp([]int{m, n}, data, "matmul", []*Tensor{t, o}, func(g []float32) {
		if t.requiresGrad {
			// dA = dC · Bᵀ
			ga := make([]float32, m*k)
			for i := range m {
				for kk := range k {
					var acc float64
					for j := range n {
						acc += float64(g[i*n+j]) * float64(o.data[kk*n+j])
					}
					ga[i*k+kk] = float32(acc)
				}
			}
			t.accumulate(ga)
		}

		if o.requiresGrad {
			// dB = Aᵀ · dC
			gb := make([]float32, k*n)
			for kk := range k {
				for j := range n {
					var acc float64
					for i := range m {
						acc += float64(t.data[i*k+kk]) * float64(g[i*n+j])
					}
					gb[kk*n+j] = float32(acc)
				}
			}
			o.accumulate(gb)
		}
	})
}
