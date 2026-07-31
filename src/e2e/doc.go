// Copyright (c) the mindhippo authors
// SPDX-License-Identifier: Apache-2.0

// Package e2e holds mindhippo's end-to-end integration suite, guarded by the
// "e2e" build tag and run by `make e2e` rather than `make test`.
//
// These tests exercise the whole stack the way a user does: train a small model
// on the committed MNIST subset, serve it over HTTP on a random port, predict
// through every supported input encoding, and assert the answers match the
// in-process model exactly.
//
// Filled in by feature 50 (features/50-inference-server.md).
package e2e
