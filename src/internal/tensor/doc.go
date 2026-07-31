// Copyright (c) the mindhippo authors
// SPDX-License-Identifier: Apache-2.0

// Package tensor implements n-dimensional float32 arrays and reverse-mode
// automatic differentiation over them.
//
// This is the foundation of the whole project: shapes and strides, NumPy-style
// broadcasting, elementwise and reduction operations, matrix multiplication,
// and a define-by-run tape that records every operation as it executes so that
// Backward() can walk it in reverse and apply the chain rule. Everything above
// it — layers, optimisers, the digit classifier, the transformer — is a thin
// arrangement of what lives here.
//
// Filled in by feature 10 (features/10-tensor-and-autograd.md).
package tensor
