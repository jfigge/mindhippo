// Copyright (c) the mindhippo authors
// SPDX-License-Identifier: Apache-2.0

// Package chat implements mindhippo's conversational agent — with no hosted
// language model behind it, at any point, by design.
//
// Feature 90 builds the honest version: an intent classifier over sentence
// embeddings, retrieval against a curated knowledge base, slot extraction, and a
// confidence threshold that makes the agent say "I don't know" rather than
// improvise. Feature 120 adds generation from the small transformer of feature
// 110, and documents plainly — with unretouched samples — what a laptop-scale
// model actually produces.
//
// Filled in by features 90 and 120.
package chat
