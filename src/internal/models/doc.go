// Copyright (c) the mindhippo authors
// SPDX-License-Identifier: Apache-2.0

// Package models holds mindhippo's named architectures — the multi-layer
// perceptron, the convolutional network, the recurrent models, the transformer —
// each registering itself with the model package's architecture registry at
// init.
//
// Registration by name is what lets `mindhippo train mlp` work, and it is also
// what keeps loading a .mh file safe: the file names an architecture, the
// registry builds it, and no structure is ever assembled from file contents.
//
// Filled in by feature 40; extended by features 70, 100, and 110.
package models
