// Copyright (c) the mindhippo authors
// SPDX-License-Identifier: Apache-2.0

/*
Package tensor implements n-dimensional float32 arrays and reverse-mode
automatic differentiation over them.

This is the foundation of mindhippo. Everything above it — layers, optimisers,
the digit classifier, the transformer — is an arrangement of what is here.

# The question this package answers

A neural network is a few million numbers and a rule for combining them with an
input to produce an answer. Training it means repeatedly asking: given that this
answer was wrong by this much, which way should each of those million numbers
move to be less wrong next time?

That sounds like it needs something clever. It does not. It needs the chain rule
from first-year calculus, applied mechanically, by a bookkeeper that writes down
every operation as it happens and then reads the list backwards.

# The tape

Every operation, as it computes, records what it was and what it was applied to.
That record — a graph, built as a side effect of just doing the arithmetic — is
the tape. Because it is built while running rather than declared up front, the
code reads in the same order as the maths, and a debugger breakpoint lands
somewhere that means something.

Each recorded operation carries one closure, which knows exactly one thing: given
the gradient of the final result with respect to *my output*, what is the
gradient with respect to *my inputs*? That is the derivative of that one
operation, written once, in [ops_elementwise.go] and its neighbours.

[Tensor.Backward] then walks the tape from the result back to the leaves, calling
those closures in an order that guarantees no node is asked for its gradient
before every operation that used it has contributed.

# A worked example, by hand

Take f = (x·y + x)² at x = 3, y = 4. Forward:

	a = x·y   = 12
	b = a + x = 15
	f = b²    = 225

The tape now holds three entries: a multiply with parents (x, y), an add with
parents (a, x), and a square with parent b.

Backward, seeding df/df = 1:

	df/db = 2b        = 30            (derivative of b²)
	df/da = df/db · 1 = 30            (add passes gradient through)
	df/dx = df/db · 1 = 30            (...to both parents; x is used twice)
	df/dx += df/da · y = 30·4 = 120   (multiply scales by the other input)
	df/dy  = df/da · x = 30·3 = 90

So df/dx = 30 + 120 = 150 and df/dy = 90.

Check against calculus: f = (xy + x)², so df/dx = 2(xy+x)(y+1) = 2·15·5 = 150,
and df/dy = 2(xy+x)·x = 2·15·3 = 90. They agree.

Notice what happened to x. It appears twice in the expression — once inside the
product and once in the sum — and its gradient is the **sum** of both routes.
That is why gradients accumulate rather than overwrite, and why every training
loop must call [Tensor.ZeroGrad] before each backward pass. It is the single most
common bug in every framework's issue tracker.

The example above runs as ExampleTensor_Backward in the test file, so it cannot
drift from the code.

# Conventions

Data is float32, row-major and contiguous; reductions accumulate in float64 and
narrow on the way out. Broadcasting follows NumPy's rules. Constructors return
errors, operations panic on shape mismatches — see [New] for why. Randomness
always comes from an explicitly passed *rand.Rand, never a global source, so a
seed reproduces a run exactly.

Correctness of every derivative here is established numerically, by
[CheckGradients], not by inspection. A wrong gradient does not crash; it quietly
learns nothing.
*/
package tensor
