// Copyright (c) the mindhippo authors
// SPDX-License-Identifier: Apache-2.0

// Package train holds the training loop, its metrics, and its reporting.
//
// The loop is written once, against the data.Dataset and nn.Module interfaces,
// so every later architecture — the CNN, the recurrent models, the transformer —
// reuses it unchanged. Its shape is the canonical one: for each epoch, iterate
// batches; forward, loss, ZeroGrad, Backward, Step; then evaluate the held-out
// set with gradients disabled, and report.
//
// Filled in by feature 40 (features/40-digit-classifier.md).
package train
