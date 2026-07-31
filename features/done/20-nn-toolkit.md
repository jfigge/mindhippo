# Feature 20 — Layers, losses & optimisers

## Context
Feature 10 landed `internal/tensor`: tensors that broadcast, arithmetic that
differentiates itself, and a `Backward()` that fills in every gradient. With it you can
already train a network — by hand, allocating each weight matrix yourself and writing
each `MatMul`/`Add`/activation in a loop. That is exactly what the acceptance test of
feature 10 did, and it is worth having done once, because this stage is nothing more
than giving those hand-written pieces names.

That is the honest framing of what a deep-learning framework *is*: not a new kind of
maths, but a vocabulary. `nn.Dense` is a weight matrix, a bias vector, and one line of
`MatMul` + `Add`. `nn.Adam` is four lines of arithmetic per parameter with a good
default learning rate. There is nothing else in the box.

## Goal
`internal/nn` provides a `Module` vocabulary — layers, activations, losses,
initialisers, and optimisers — over `internal/tensor`, such that a multi-layer network
can be declared in a few lines, trained by a loop of `forward → loss → ZeroGrad →
Backward → step`, and **demonstrably learn XOR**: the canonical proof that a network
with a hidden layer computes something a linear model provably cannot.

## Design decisions (settled — do not relitigate)
- **The `Module` interface is minimal**:
  ```go
  type Module interface {
      Forward(x *tensor.Tensor) *tensor.Tensor
      Parameters() []*tensor.Tensor
      Name() string
  }
  ```
  Three methods. `Parameters()` is what optimisers and serialisation walk; a module that
  holds sub-modules returns their parameters concatenated, in a **stable declaration
  order** — feature 40's `.mh` format depends on that order being deterministic.
- **Batch-first convention, always.** Every input is `[batch, features...]`, and a
  single example is a batch of one. No stage may introduce a batch-last layer. This is
  written down because mixing conventions is a category of bug that is invisible until
  the shapes happen to be square.
- **Activations are modules, not flags.** `ReLU`, `Sigmoid`, `Tanh`, `LeakyReLU`,
  `Softmax` each implement `Module` with no parameters. This keeps `Sequential`
  uniform and makes architectures read like a list of what happens, in order.
- **Softmax and cross-entropy are fused.** `CrossEntropyLoss` takes **logits**, not
  probabilities, and does the log-sum-exp trick internally. The separated version
  overflows on any logit above ~88 in float32 and loses precision long before that. A
  standalone `Softmax` module exists for inference-time probabilities and is documented
  as *not* for use before the loss. This trap catches everyone once; document it so it
  catches nobody here.
- **Log-sum-exp is stabilised by subtracting the row max.** Non-negotiable, and it gets
  its own test with deliberately large logits.
- **Initialisation is not an afterthought.** `XavierUniform`/`XavierNormal` for
  tanh/sigmoid layers, `HeNormal` for ReLU layers, zeros for biases, each taking an
  explicit `*rand.Rand`. `Dense` picks He by default because the default activation in
  this project is ReLU, and the choice is documented with the variance argument for
  *why* the fan-in scaling is what it is. A network initialised with the wrong scale
  either saturates or vanishes, and the symptom looks identical to a bad learning rate.
- **Optimisers own their state, keyed by parameter identity.** `SGD` (with optional
  momentum and weight decay) and `Adam` (with bias correction — and a comment explaining
  that without it the first few steps are badly wrong). The interface is `Step()` and
  `ZeroGrad()`, holding `[]*tensor.Tensor` handed to it at construction.
- **Losses return a scalar tensor** so `Backward()` applies directly. `MSELoss`,
  `CrossEntropyLoss`, `BinaryCrossEntropyLoss`, each with a `Mean`/`Sum` reduction
  option defaulting to `Mean`.
- **`Sequential` is a `Module`** holding an ordered slice, so it composes with itself.
- **No training loop here.** `nn` provides the pieces; the loop lives in
  `internal/train` in feature 40. `nn` must stay usable from a hand-written loop, which
  is exactly what the XOR test does.

## Implementation steps
1. **`module.go`** — the `Module` interface, `Sequential`, `ParameterCount(m)`, and a
   `Summary(m)` that renders a layer-by-layer table with output shapes and parameter
   counts (the Keras `model.summary()` affordance — cheap to write, used constantly).
2. **`init.go`** — `XavierUniform`, `XavierNormal`, `HeNormal`, `HeUniform`, `Zeros`,
   `Constant`, each `func(r *rand.Rand, shape []int) *tensor.Tensor`. Document the
   fan-in/fan-out variance reasoning in the package comment, with the one-line intuition:
   *keep the variance of activations roughly constant as depth grows, or the signal
   dies or explodes.*
3. **`dense.go`** — `Dense{In, Out, W, B}`; forward is `x·W + b` with broadcasting over
   the batch. An option to omit the bias. Gradcheck through the layer.
4. **`activation.go`** — `ReLU`, `LeakyReLU`, `Sigmoid`, `Tanh`, `Softmax(axis)`. Each
   states its derivative in a comment. ReLU's subgradient at exactly 0 is defined as 0
   and that choice is documented.
5. **`loss.go`** — `MSELoss`, `CrossEntropyLoss` (logits in, fused log-softmax, integer
   or one-hot targets), `BinaryCrossEntropyLoss`. Each gradchecked, plus a test asserting
   cross-entropy is finite and correct for logits of magnitude 1000.
6. **`optim.go`** — `Optimizer` interface; `SGD{LR, Momentum, WeightDecay}` and
   `Adam{LR, Beta1, Beta2, Eps, WeightDecay}` with bias correction. Each tested by
   minimising `f(x) = (x−3)² + 2` from a known start and asserting convergence to 3
   within a step budget — a closed-form target, so the test asserts correctness rather
   than "the number went down".
7. **`nn_test.go` — the XOR proof.** A `2 → 4 (Tanh) → 1 (Sigmoid)` network trained with
   BCE on the four XOR examples, fixed seed, asserting loss below a threshold and all
   four predictions on the correct side of 0.5 within a fixed epoch budget. Alongside it,
   a **negative control**: the same network with the hidden layer removed fails to
   separate XOR no matter how long it trains. The pair is the point — the second test is
   what makes the first one mean something.
8. **`doc.go`** — the teaching document. What a layer is (an affine map plus a
   non-linearity), why non-linearity is *required* (a stack of linear maps is a linear
   map — show the one-line algebra), what an optimiser does with a gradient, and the
   canonical training-loop shape written out with `ZeroGrad` in its correct place and a
   comment on what breaks if it is missing.

## Acceptance criteria
- Gradcheck passes through every layer, activation, and loss.
- `CrossEntropyLoss` is finite and accurate for logits up to ±1000.
- SGD and Adam each converge to the analytic minimum of the quadratic within tolerance;
  Adam converges in fewer steps, and the test asserts that ordering.
- The XOR network reaches < 0.05 BCE loss and classifies all four points correctly with
  a fixed seed; the no-hidden-layer control provably fails.
- `Summary()` on the XOR network prints correct per-layer shapes and a correct total
  parameter count.
- `Parameters()` order is stable across runs and across construction of an identical
  architecture — asserted by a test, because feature 40 serialises against it.
- `make cover` passes: `internal/nn` is at **≥90 %**, and `go test ./internal/nn/
  -race` completes in under 15 seconds.
- `make` green.

## Constraints
- Standard library plus `internal/tensor` only.
- No convolutions (feature 70), no recurrence (100), no attention (110), no dropout or
  batch norm (70). Resist. This stage is the minimum vocabulary that trains an MLP.
- No file I/O, no HTTP, no notion of a dataset — feature 30 owns data, 40 owns the loop.
- No new tensor ops added here. If a layer needs an operation `tensor` lacks, it goes
  into `internal/tensor` **with a gradcheck test**, not into `nn`.

## Verify
```console
go -C src test ./internal/nn/ -race -cover -v
go -C src test ./internal/nn/ -run TestXOR -v     # it learns
go -C src test ./internal/nn/ -run TestXORNoHidden -v   # and the control does not
make
```
