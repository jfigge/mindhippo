# Feature 10 — Tensor core & autograd

## Context
Feature 00 landed the skeleton: a green pipeline, a cobra CLI that reports its version,
and an empty `internal/tensor` holding nothing but a `doc.go`. This stage fills it in,
and it is **the** stage of the project. Everything above it — layers, optimisers, the
digit classifier, the transformer — is a thin arrangement of what gets built here.

The question this stage answers is the one that makes machine learning seem like magic:
*how does a program know which way to nudge millions of numbers to make its answer less
wrong?* The answer is not magic and it is not statistics. It is the chain rule from
first-year calculus, applied mechanically, by a bookkeeper that writes down every
operation as it happens and then walks the list backwards.

Take it slowly. A subtle bug here does not crash — it produces a model that trains to
mediocrity and never tells you why.

## Goal
`internal/tensor` provides n-dimensional float32 tensors with shapes, broadcasting, and
the arithmetic a neural network needs — and **reverse-mode automatic differentiation**
over them, such that after `loss.Backward()` every leaf tensor carries the gradient of
`loss` with respect to itself. Correctness is demonstrated by numerical gradient
checking on every differentiable operation, and by a hand-verified worked example in the
package documentation.

## Design decisions (settled — do not relitigate)
- **Define-by-run on a tape** (master §2.3). Operations record themselves as they
  execute; there is no graph-building phase and no session. The code reads in the same
  order as the maths and a breakpoint lands somewhere meaningful.
- **One type, `*Tensor`**, carrying: `shape []int`, `data []float32` (row-major,
  contiguous), `grad []float32` (nil until needed), `requiresGrad bool`, `op string`
  (for debugging and graph printing), `parents []*Tensor`, and `backward func()` — the
  closure that knows how to push this node's gradient to its parents. A tensor with no
  parents is a **leaf**; leaves are the things optimisers update.
- **Gradients accumulate, they do not overwrite.** `x.grad += contribution`. This is
  what makes a tensor used twice in a graph correct, and it is why every training loop
  must call `ZeroGrad()` before each backward pass. Document this loudly — forgetting
  it is the single most common bug in every framework's issue tracker.
- **`Backward()` is called on a scalar** (shape `[]` or `[1]`), seeds its own gradient
  to 1, and does a **reverse topological walk** — a depth-first post-order over the
  parent graph, reversed — so no node's backward runs until every consumer has
  contributed. Calling it on a non-scalar is an error with a message that explains why.
- **Broadcasting follows NumPy rules**: shapes align from the right; a dimension of 1
  stretches; missing leading dimensions are treated as 1. The backward pass of a
  broadcast operation **sums the gradient back down** over the stretched axes. This
  reduction is where broadcasting bugs actually live, so it is a named, separately
  tested helper (`unbroadcast(grad, toShape)`), not inline code.
- **Shape errors are errors, not panics** in constructors and public entry points, but
  operations return `*Tensor` for chainability and therefore **panic on shape mismatch**
  with a message naming both shapes and the operation. A shape mismatch mid-graph is a
  programming bug, not a runtime condition, and threading `error` through every
  arithmetic expression would destroy readability. Document the rule.
- **No in-place mutation of tensors that participate in a graph.** Every op allocates
  its output. In-place updates are confined to `ZeroGrad`, optimiser steps on leaves,
  and a clearly-marked `Detach()`. Anything else silently corrupts the backward pass.
- **`Detach()`** returns a tensor sharing data but cut from the graph — needed for
  metrics, inference, and stopping gradients.
- **`NoGrad(fn)`** runs a closure with tape recording disabled, for inference and
  evaluation. Implemented as a package-level flag; the project is single-training-loop
  by design, and this is documented as the reason it is not per-context.
- **float32 storage, float64 accumulators** in every reduction (master §2.2).
- **Matmul is the naive triple loop** with the loop order chosen for row-major locality
  (`i, k, j`, so the inner loop strides contiguously). It stays naive until feature 140,
  where it is optimised behind this exact API and differential-tested against this
  implementation. Write it clearly and leave a comment saying so.

## Implementation steps
1. **`shape.go`** — shape arithmetic with no tensor involved: `numel`, `strides`,
   index↔offset conversion, `broadcastShapes(a, b) ([]int, error)`, `canBroadcast`,
   and `unbroadcastAxes(from, to)`. Pure functions, exhaustively table-tested. Getting
   this right first makes everything after it easy.
2. **`tensor.go`** — the type and its constructors: `New(shape, data)`, `Zeros`, `Ones`,
   `Full`, `Rand(r, shape)`, `Randn(r, shape)` (Box–Muller from the passed `*rand.Rand`;
   never the global source), `Arange`, `FromRows`. Accessors: `Shape`, `Dims`, `Len`,
   `At(idx...)`, `Set`, `Data`, `Grad`, `Clone`, `Reshape`, `String` (a readable
   multi-line render for small tensors, truncated for large).
3. **`autograd.go`** — the tape machinery: `requiresGrad` propagation, `newFromOp` (the
   single constructor every differentiable op funnels through, wiring `op`, `parents`,
   and `backward`), the reverse topological sort, `Backward()`, `ZeroGrad()`,
   `Detach()`, `NoGrad()`, and `GraphString()` — an indented render of the computation
   graph, which is worth its weight the first time a gradient goes missing.
4. **Elementwise ops** (`ops_elementwise.go`), each with its forward and its local
   derivative, each broadcasting: `Add`, `Sub`, `Mul`, `Div`, `Neg`, `Pow(scalar)`,
   `Exp`, `Log`, `Sqrt`, `Abs`, `Max(a,b)`, and scalar variants (`AddScalar`, `MulScalar`).
   For each, the comment states the derivative in maths before the code states it in Go.
5. **Reductions** (`ops_reduce.go`): `Sum`, `SumAxis(axis, keepDims)`, `Mean`,
   `MeanAxis`, `MaxAxis` (with argmax routing in backward — gradient flows only to the
   winner), `Argmax`. float64 accumulators. The backward of a reduction is a broadcast;
   the backward of a broadcast is a reduction — note the duality in the docs, it is the
   single most clarifying observation in the package.
6. **Matmul & shape ops** (`ops_matmul.go`, `ops_shape.go`): `MatMul(a, b)` for 2-D with
   the `i,k,j` loop order, `Transpose`, `Reshape`, `Concat(axis)`, `Slice`, `Stack`. The
   matmul backward is `dA = dC·Bᵀ` and `dB = Aᵀ·dC` — derive it in the comment, because
   this is the derivative every reader wants to see written down.
7. **`gradcheck.go`** — the harness the whole project leans on. `GradCheck(t, fn, inputs,
   tol)` perturbs each input element by ±h, evaluates `fn` via central difference
   `(f(x+h) − f(x−h)) / 2h`, and compares against the analytic gradient with a
   **relative** tolerance (absolute tolerance fails on large values, relative fails near
   zero — use `|a−b| / max(1, |a|+|b|)`). `h = 1e-3` for float32, which is the sweet spot
   between truncation and cancellation error at this precision; document why, since the
   float64 textbook value of 1e-6 fails badly here.
8. **Gradcheck tests for every single op.** One test per operation, plus composite tests
   over expression chains (`(a·b + c).Sum()`, a broadcast chain, a tensor used twice, a
   matmul chain) — the composite ones are what catch tape-ordering and accumulation bugs
   that per-op tests miss.
9. **`doc.go` — the teaching document.** A package comment that explains, with a
   worked scalar example the reader can verify by hand, what the tape is and how the
   reverse walk applies the chain rule. Suggested example: `f = (x·y + x)²` at `x=3,
   y=4`, showing the forward values, the tape, and each backward step arriving at
   `∂f/∂x = 2(xy+x)(y+1) = 2·15·5 = 150` and `∂f/∂y = 2(xy+x)·x = 2·15·3 = 90`. Make
   this an executable `Example` test so it can never drift from the code.

## Acceptance criteria
- `GradCheck` passes for every differentiable operation and for at least four composite
  expression chains, including one where a tensor is used twice.
- The `doc.go` worked example is an `Example` test that runs in `make test` and produces
  exactly the hand-derived gradients.
- Broadcasting matches NumPy semantics on a table of shape pairs, including the error
  cases, and `unbroadcast` is independently tested.
- `Backward()` on a non-scalar returns a clear error; a shape mismatch panics with a
  message naming both shapes and the op.
- A three-layer chain of `MatMul` → `Add` → elementwise built by hand (no `nn` package —
  it does not exist yet) trains a toy least-squares fit to near-zero loss via manual
  gradient descent, proving the engine end-to-end.
- `make cover` passes: `internal/tensor` is at **≥90 %**, and `go test
  ./internal/tensor/ -race` completes in under 10 seconds.
- `make` green.

## Constraints
- Standard library only — `math`, `math/rand/v2`, `sort`, `strings`, `fmt`, `errors`.
- No `nn` concepts here. No layers, no losses, no optimisers, no notion of a "model".
  `tensor` must remain usable by someone who has never heard of a neural network.
- No concurrency yet. Feature 140 parallelises; a data race inside a backward pass is
  not a bug worth having while the semantics are still being established.
- No performance work. If the naive loop feels slow, that is feature 140's problem, and
  the comment saying so goes in now.

## Verify
```console
make test                                   # gradchecks + example all green
go -C src test ./internal/tensor/ -race -cover -v
go -C src test ./internal/tensor/ -run Example -v   # the hand-verified worked example
make                                        # full pipeline green
```
