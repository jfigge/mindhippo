// Copyright (c) the mindhippo authors
// SPDX-License-Identifier: Apache-2.0

/*
Package nn provides the neural-network vocabulary built over package tensor:
the [Module] interface, dense layers, activations, losses, weight initialisers,
and optimisers.

# There is no new mathematics here

Feature 10's engine could already train a model — by hand, allocating each
weight matrix yourself and writing each matrix multiply in a loop. That is
exactly what its TestLearnsLeastSquares does, and it is worth having read once,
because this package is nothing more than giving those hand-written pieces names.

That is the honest description of what a deep-learning framework *is*: not a new
kind of mathematics, but a vocabulary. [Dense] is a weight matrix, a bias vector,
and one line of MatMul plus Add. [Adam] is four lines of arithmetic per
parameter. There is nothing else in the box.

# The training loop

Every model in mindhippo is trained by this loop, and it never gets more
complicated than this:

	for range epochs {
	    logits := model.Forward(x)                       // predict
	    loss := nn.CrossEntropyLoss(logits, y, nn.ReduceMean)  // score it

	    optimizer.ZeroGrad()                             // clear last step
	    if err := loss.Backward(); err != nil { ... }    // find the direction
	    optimizer.Step()                                 // move
	}

The ZeroGrad is not optional and its position is not arbitrary. Gradients
accumulate by design — see tensor.Tensor.ZeroGrad — so omitting it sums this
batch's gradient onto the previous one's, and the model walks in a direction
blended from everything it has ever seen. The symptom is a model that trains
worse than it should, with nothing in the output to suggest why.

# Two traps worth knowing before you meet them

**Do not put a [Softmax] in front of [CrossEntropyLoss].** That loss takes raw
scores and fuses the softmax in, for numerical reasons explained in its
documentation. Applying softmax first and then taking its logarithm is the
classic route to NaN.

**Match the initialiser to the activation.** [HeNormal] with [ReLU],
[XavierNormal] with [Tanh] or [Sigmoid]. Get it wrong and the signal either
explodes or decays with depth, which looks exactly like a badly chosen learning
rate. [init.go] explains the variance argument behind both.

# Why depth needs non-linearity

Two dense layers with nothing between them compose to a single dense layer:

	(x·W₁ + b₁)·W₂ + b₂ = x·(W₁W₂) + (b₁W₂ + b₂)

Ten layers collapse the same way. Without an activation between them, depth buys
nothing whatsoever — the network can only draw a straight line, whatever its
parameter count.

TestLearnsXOR is the experimental confirmation. XOR is the smallest function no
straight line can separate, a network with one hidden layer learns it in a couple
of thousand steps, and TestXORCannotBeLearnedWithoutAHiddenLayer shows the same
network without that layer failing no matter how long it trains. The second test
is what makes the first one mean anything.

# Conventions

Shapes are batch-first everywhere: (batch, features), and a single example is a
batch of one. Modules return their parameters in a stable declaration order,
which feature 40's model file format relies on. Randomness comes from an
explicitly passed *rand.Rand, so a seed reproduces a run exactly.
*/
package nn
