// Copyright (c) the mindhippo authors
// SPDX-License-Identifier: Apache-2.0

// Package text turns language into numbers: normalisation, tokenisation
// (word-level, then byte-pair encoding), vocabularies with special tokens, and
// word embeddings trained from scratch.
//
// This is where the project answers "how does a computer represent a word?" —
// and the answer, a dense vector positioned by the company the word keeps, is
// what makes the chat stages possible without a hosted model.
//
// Filled in by feature 80.
package text
