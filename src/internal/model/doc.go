// Copyright (c) the mindhippo authors
// SPDX-License-Identifier: Apache-2.0

// Package model defines the .mh model file format, the architecture registry,
// and the loaded-model registry the inference server serves from.
//
// A .mh file is a magic number, a format version, a JSON header describing the
// architecture and its training provenance, and a raw little-endian float32
// payload. Architectures are looked up by name from a fixed registry and are
// never constructed from file contents, so loading a model file cannot execute
// anything. Loading validates every offset and length against the real file size
// before allocating.
//
// Filled in by feature 40 (features/40-digit-classifier.md).
package model
