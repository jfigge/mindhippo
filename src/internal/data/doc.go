// Copyright (c) the mindhippo authors
// SPDX-License-Identifier: Apache-2.0

// Package data provides datasets, deterministic shuffling and batching, the IDX
// file reader, MNIST loading, and the image preprocessing shared by training and
// inference.
//
// That last item matters more than it looks: the transform applied to an image
// at training time must be the identical code path applied at inference time, or
// the model works in tests and fails in the browser. There is one
// implementation, and it lives here.
//
// Filled in by feature 30 (features/30-data-pipeline.md); the image
// preprocessing arrives with feature 40.
package data
