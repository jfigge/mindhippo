// Copyright (c) the mindhippo authors
// SPDX-License-Identifier: Apache-2.0

/*
Package data provides datasets, deterministic shuffling and batching, the IDX
file reader, and MNIST loading.

This is the unglamorous half of machine learning, and it decides whether the
glamorous half works. A correct network fed slightly wrong data trains to
mediocrity and reports nothing unusual while doing it.

# The one thing to get right

**The transform applied to an example at training time must be the identical
code path applied at inference time.**

Train on pixels scaled to [0, 1] and serve on pixels scaled to [0, 255] and the
model is not slightly worse — it is useless, while every unit test still passes,
because the tests never cross the boundary where the two implementations differ.
This failure has a name, train/serve skew, and it is the most common way a
working model appears broken in production.

mindhippo's defence is structural rather than disciplinary: there is exactly one
preprocessing implementation, it lives in Go, and the CLI, the training loop and
the browser all call it. Nothing is reimplemented in JavaScript for the canvas.
Datasets record what they applied — see [Transformer] and [TransformScale255] —
and feature 40 writes that record into the model file so the server can apply the
same one.

# Determinism

Shuffling and splitting draw from an explicitly passed *rand.Rand, never a global
source. The same seed produces the same batch order on every run and every
platform, which is what makes "did that change help?" an answerable question
rather than a matter of opinion.

# Datasets are never downloaded implicitly

A missing dataset produces an error naming the command that fetches it, wrapped
around [ErrDatasetMissing]. [FetchMNIST] is the only outbound network call in
mindhippo and only runs under an explicit `mindhippo dataset fetch`. It prints
the source and licence, verifies a SHA-256 against a constant computed from the
real files, and extracts through a temporary file so an interrupted run cannot
leave a half-written dataset that looks complete.

Full datasets live in the git-ignored data/ directory. A deterministic,
class-balanced 200-example slice is committed under src/testdata/mnist-subset so
the test suite exercises real data in well under a second, with no network. See
TestGenerateSubset for the command that regenerates it.

# Reading the data

[RenderASCII] draws an example as terminal art. It is thirty lines and it earns
them: seeing a 7 and being told it is a 7 catches transposed images, off-by-one
label offsets, and bytes read as signed — none of which any shape assertion will
notice.
*/
package data
