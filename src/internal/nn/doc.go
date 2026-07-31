// Copyright (c) the mindhippo authors
// SPDX-License-Identifier: Apache-2.0

// Package nn provides the neural-network vocabulary built over package tensor:
// the Module interface, dense layers, activations, losses, weight initialisers,
// and optimisers.
//
// There is no new mathematics here. A dense layer is a weight matrix, a bias
// vector, and one line of MatMul plus Add; an optimiser is a few lines of
// arithmetic per parameter. What this package adds is names for the pieces, so
// a network can be declared in a few lines instead of assembled by hand.
//
// Filled in by feature 20 (features/20-nn-toolkit.md).
package nn
