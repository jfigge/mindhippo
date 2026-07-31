# Project Plan — mindhippo, a from-scratch machine-learning runtime in Go

> The single source of truth for *what* mindhippo is and *why* it is shaped the way it
> is. Individual stage plans (`features/NN-*.md`) say *how*; this document says what
> they must not contradict. Read this before writing any stage plan.

---

## 0. Read this first — what this project is, and what it is not

mindhippo is an **educational build**. Its purpose is to make machine learning
legible by writing all of it, from the multiplication upward, in ordinary Go you can
step through in a debugger.

**It is:**

- A **tensor library and reverse-mode automatic differentiation engine** written in
  pure Go against the standard library.
- A **neural-network toolkit** built on that engine — layers, activations, losses,
  optimisers — again first-party.
- A set of **models trained on a laptop CPU**: a handwritten-digit classifier, word
  embeddings, an intent classifier, a character-level language model, and a very small
  transformer.
- An **HTTP inference server** with an embedded **web console** where you draw a digit
  with the mouse and watch the network decide what it is, and where you can hold a
  conversation with a model that has never spoken to an LLM.

**It is not:**

- A competitor to PyTorch, TensorFlow, JAX, or any production serving stack.
- A GPU project. There is no CUDA, no Metal, no accelerator of any kind. Everything
  runs on CPU because the constraint is deliberate: models small enough to train on a
  laptop are models small enough to *understand*.
- A wrapper around anybody's API. **No stage of this project may call out to Anthropic,
  OpenAI, or any other model provider at runtime.** That is the whole point. If a
  stage plan appears to need a hosted model, the stage plan is wrong.

### The honesty rule

The chat agent in stages 90 and 120 will be **markedly worse** than a hosted LLM, and
the project must never pretend otherwise. The README, the user guide, and the console
itself state plainly what the models can and cannot do. A retrieval agent that says
"I don't know" is a correct retrieval agent. A 4-layer transformer trained for twenty
minutes on a laptop produces text that is grammatically shaped and semantically thin,
and the docs will show real, unretouched samples of exactly that.

This rule exists because the educational value is destroyed the moment the project
oversells. Seeing precisely *where* a tiny model falls down is the lesson.

---

## 1. The learning arc (why the stages are ordered as they are)

The stage order is pedagogical, not just technical. Each stage answers a question the
previous stage raises.

| Question | Answered by |
|---|---|
| How does a computer represent the numbers a model is made of? | **10** — tensors |
| How does it know which way to nudge them? | **10** — autograd |
| What is a "layer", really? | **20** — `nn` |
| Does any of this actually learn? | **20** — XOR |
| Where do the examples come from? | **30** — datasets |
| Can it recognise my handwriting? | **40** — the MLP |
| How do I use a model from anything but Go? | **50** — the API |
| What does it look like when it thinks? | **60** — the console |
| Why does everyone use convolutions for images? | **70** — CNN |
| How does a computer represent a *word*? | **80** — embeddings |
| Can it hold a conversation without an LLM? | **90** — retrieval chat |
| How do you model a *sequence*? | **100** — RNN/LSTM |
| What is attention, and why did it win? | **110** — transformer |
| So how does ChatGPT actually work? | **120** — generative chat |

The user of this project should be able to stop at any stage boundary with something
that runs and something learned.

---

## 2. Settled technical decisions

These are decided. Stage plans implement them; they do not revisit them.

### 2.1 Language, module, and dependencies

- **Go 1.26**, module `github.com/jfigge/mindhippo`, rooted at **`src/`** (the sibling
  convention — the module is the application, the repo is the project).
- **The maths is pure standard library.** `internal/tensor`, `internal/nn`,
  `internal/data`, `internal/text`, and every model are written against `math`,
  `math/rand/v2`, `sort`, `sync`, and nothing else. No gonum, no Gorgonia, no BLAS
  binding, no cgo.
- **Third-party dependencies are permitted only for plumbing outside the maths** —
  the CLI framework (`spf13/cobra`, matching keephippo) and nothing else without a
  note in `NOTICE` and a line in this document. The dependency budget for the whole
  project is deliberately near zero.
- **No cgo anywhere.** `CGO_ENABLED=0` builds must work, so a mindhippo binary is a
  single static file on every platform.

### 2.2 Numeric type

**`float32` throughout.** Half the memory bandwidth of `float64`, which is the binding
constraint on a CPU matmul, and every published result in the field is float32 or
narrower. Accumulators inside reductions (sums, dot products, loss means) use
`float64` internally and narrow on the way out, because the accumulation error over a
60 000-example epoch is otherwise visible.

Where this bites — comparing tensors in tests — the project uses a tolerance-based
comparison helper, never `==`.

### 2.3 The autograd design: define-by-run, on a tape

There are two ways to build an autodiff engine:

- **Define-and-run** (TensorFlow 1.x): build a static graph, then execute it. Fast,
  optimisable, and thoroughly confusing to read.
- **Define-by-run** (PyTorch, JAX's `grad`): every operation *records itself* on a
  tape as it executes; `Backward()` walks the tape in reverse applying the chain rule.

mindhippo uses **define-by-run**, because the code then reads in the same order as the
maths, and because a debugger breakpoint lands somewhere meaningful. The cost —
rebuilding the graph every forward pass — is irrelevant at this scale.

The core type is a `*Tensor` carrying: its shape, its data, its gradient, the operation
that produced it, and its parents. `Backward()` on a scalar loss does a reverse
topological walk from the loss to every leaf, accumulating gradients. This is roughly
250 lines of Go, and it is the most important 250 lines in the repo.

### 2.4 Gradient correctness is proven numerically, not asserted

Every differentiable operation ships with a test that compares its analytic gradient
against a **central finite difference** — `(f(x+h) - f(x-h)) / 2h` — and requires
agreement to a relative tolerance. This is non-negotiable: a wrong gradient does not
crash, it just quietly learns nothing, and it is the single hardest class of bug in
this domain to find by inspection.

`internal/tensor/gradcheck.go` provides the harness. **A new op without a gradcheck
test is an incomplete op.**

### 2.5 Determinism

Every source of randomness — weight initialisation, shuffling, dropout, sampling —
draws from an explicitly passed `*rand.Rand`, never the global source. Every training
entry point takes a `--seed`. A given seed, dataset, and configuration must reproduce
the same weights bit-for-bit on the same platform.

This is what makes "did my change help?" an answerable question rather than a vibe.

### 2.6 Wire and file conventions (inherited from keephippo)

- HTTP paths are versioned under **`/v1/`**.
- Default listen address **`127.0.0.1:8300`** (keephippo owns 8200; the siblings do not
  collide).
- The JSON envelope, error shape, and status-code discipline mirror keephippo so the
  house style is one style.
- **The OpenAPI spec is part of the API.** `src/web/swagger/openapi.yaml` is served as
  Swagger UI at `/swagger`, and any change to a path, method, request field, or
  response shape updates it *in the same change*. This rule is carried in `CLAUDE.md`.

### 2.7 The model file format (`.mh`)

Models are saved as a **self-describing, versioned binary file** the project defines
itself — not `encoding/gob` (Go-specific, fragile across refactors) and not JSON
(hopeless for a few million float32s).

Layout: a magic number `MNDH`, a format version, then a JSON header giving the
architecture, hyperparameters, training provenance (dataset, epochs, seed, git commit,
final metrics), and a manifest of named tensors with shapes and offsets — followed by
the raw little-endian float32 payload.

The consequences matter: a `.mh` file can be *inspected* (`mindhippo model inspect`
prints the header without loading the weights), it round-trips exactly, it refuses to
load into a mismatched architecture with a clear error, and it records how it was
made. Stage 40 defines it; every later stage uses it unchanged.

### 2.8 Testing strategy

| Layer | How it is tested |
|---|---|
| Tensor ops | Shape/value unit tests + **numerical gradcheck** |
| Layers | Gradcheck through the layer + shape contracts |
| Optimisers | Convergence on a closed-form quadratic with a known minimum |
| Whole networks | XOR to ~0 loss (20); a **fixed 200-example MNIST subset** committed to `testdata/` that a small net must reach ≥90 % on within a fixed epoch budget (40) |
| Data pipeline | Golden IDX fixtures; batch/shuffle determinism under seed |
| HTTP | Golden request/response envelopes, table-driven (keephippo pattern) |
| End-to-end | `src/e2e` behind a build tag: train a small model, serve it, predict over HTTP |

Full-dataset training is **never** in `make test`. The committed subset keeps the unit
suite under a few seconds; `make train` does the real thing.

**Coverage is a gate at 90 %** for every package under `internal/`, enforced by
`make cover` and by CI. Packages with no executable statements — the `doc.go`
placeholders holding a stage's seat — are exempt automatically, since they
contribute nothing to the profile.

The number is a floor, not the goal. Executing 90 % of statements says nothing about
whether the assertions meant anything, which is why the rows above are written as
*what is proven* rather than *what is run*: gradchecks against finite differences,
optimisers against a closed-form minimum, and stage 20's no-hidden-layer negative
control. Coverage chased with tests that call code without asserting on it is worse
than no coverage, because it reports safety that is not there. Where a branch is
genuinely not worth testing, the honest fix is nearly always to delete the branch —
unreachable defensive code is not protection.

### 2.9 Performance posture

Stages 10–130 are written for **clarity first**. The naive triple-loop matmul stays
until stage 140, and stage 140 optimises it *behind an unchanged API*, keeping the
naive implementation in the repo as the reference the fast path is tested against.

Premature optimisation here would cost the entire point of the project. The one
exception is that data layout is row-major contiguous from day one, because changing
that later would touch everything.

### 2.10 File size and structure — no god files

One file holds one coherent concern, and its name says which. A non-test `.go` file
past **300 lines** is a smell to act on; past **500** it gets split, not justified.
The same applies inside the file: a type carrying unrelated responsibilities, a
function past ~60 lines, or a parameter list past ~5 all say the seam is in the wrong
place.

**There is no `util.go`, `helpers.go`, `common.go`, or `misc.go` in this repository,
and there never will be.** Those are god files with a modest name. They begin as two
harmless functions and become the place everything lands because nobody had to decide
where it belonged, and by then the dependency graph runs through them. When a helper
has no obvious home, that is information rather than an inconvenience: a concept has
not been named yet. Name it, and the helper has a home.

Stage 10's file split is the model every later stage copies — `shape.go`,
`autograd.go`, `ops_elementwise.go`, `ops_reduce.go`, `ops_matmul.go`, `ops_shape.go`,
`gradcheck.go`. Each is one idea, readable start to finish in a sitting. That is not
incidental to a teaching repository; a file nobody can hold in their head teaches
nothing, whatever it contains.

Test files may run longer where table-driven cases justify it, but they split along
the same concerns as the code they cover.

---

## 3. Repository layout

```
mindhippo/
├── Makefile                 # authoritative command list
├── CLAUDE.md                # agent guidance (conventions, gates)
├── README.md  LICENSE  NOTICE  DCO  CONTRIBUTING.md  SECURITY.md
├── docs/                    # ARCHITECTURE.md, USER_GUIDE.md, images/
├── features/                # these plans; landed ones move to done/
├── scripts/                 # fetch-mnist.sh, dev-server.sh, release.sh
├── website/                 # mindhippo.com (stage 150)
└── src/                     # ← the Go module root
    ├── go.mod  .golangci.yml
    ├── cmd/mindhippo/       # binary entrypoint
    ├── internal/
    │   ├── version/         # ldflags-injected build metadata
    │   ├── command/         # cobra CLI (serve, train, predict, model, version)
    │   ├── tensor/          # ✦ tensors + autograd            (stage 10)
    │   ├── nn/              # ✦ layers, losses, optimisers     (stage 20)
    │   ├── data/            # datasets, batching, MNIST reader (stage 30)
    │   ├── model/           # .mh format, registry, provenance (stage 40)
    │   ├── train/           # training loop, metrics, callbacks(stage 40)
    │   ├── httpapi/         # server, handlers, envelope       (stage 50)
    │   ├── text/            # tokenisers, vocab, embeddings    (stage 80)
    │   ├── chat/            # intent + retrieval, then generate(stages 90/120)
    │   └── models/          # named architectures (mlp, cnn, rnn, transformer)
    ├── web/                 # embedded console: HTML/CSS/JS + swagger/
    ├── testdata/            # committed fixtures incl. the MNIST subset
    └── e2e/                 # build-tagged integration suite
```

`internal/tensor` and `internal/nn` are the two packages that must stay beautiful.
Everything else is allowed to be merely correct.

---

## 4. Architecture — the mental model

Four layers, each depending only on the ones above it:

```
   ┌──────────────────────────────────────────────────────┐
   │  console (/ui)   ·   HTTP API (/v1)   ·   CLI        │   surfaces
   ├──────────────────────────────────────────────────────┤
   │  model registry  ·  .mh files  ·  training loop      │   lifecycle
   ├──────────────────────────────────────────────────────┤
   │  layers · losses · optimisers · architectures        │   nn
   ├──────────────────────────────────────────────────────┤
   │  tensors · shapes · broadcasting · autograd tape     │   tensor
   └──────────────────────────────────────────────────────┘
```

**The rule that keeps this clean:** `tensor` knows nothing of neural networks, `nn`
knows nothing of files or HTTP, and the surfaces know nothing of gradients. A training
run and an inference request are both just calls down this stack.

**Training and serving are separate lifecycles.** `mindhippo train` produces a `.mh`
file; `mindhippo serve` consumes one. The server never trains — it loads immutable
artefacts and runs forward passes. This keeps the server stateless, fast to start, and
trivially safe to run concurrently, and it mirrors how real systems split the two.

---

## 5. The CLI surface

```console
mindhippo version | info                    # build metadata
mindhippo train <arch> [flags]              # train a model → .mh
mindhippo predict --model m.mh <input>      # one-shot inference
mindhippo model inspect|list <path>         # header, provenance, metrics
mindhippo serve [--addr] [--models dir]     # HTTP API + /ui + /swagger
mindhippo dataset fetch|info <name>         # acquire/describe data
mindhippo chat                              # terminal REPL against a chat model
```

Flags mirror keephippo's conventions: `--format=json` everywhere output is structured,
env-var fallbacks (`MINDHIPPO_ADDR`, `MINDHIPPO_MODELS`), sensible defaults, and
`--help` that reads like documentation.

---

## 6. Datasets and licensing

Training data is **not committed** beyond small fixtures, and every dataset the project
uses must be freely redistributable with its provenance recorded in `NOTICE`.

- **MNIST** (Yann LeCun et al.) — handwritten digits, CC BY-SA 3.0. Fetched by
  `make dataset` into a git-ignored `data/` directory. A **200-example subset** is
  committed to `src/testdata/` for tests.
- **Text corpora** for stages 80–120 must be public domain (Project Gutenberg) or
  first-party. No scraped web text, no copyrighted corpora, no datasets of uncertain
  provenance.

`data/` is git-ignored. A missing dataset produces an actionable error naming the
`make` target that fetches it — never a panic and never a silent download.

---

## 7. Security posture

The threat model is small but real: mindhippo binds a network port, loads binary model
files, and decodes user-supplied images.

- **Loopback by default.** `--addr` defaults to `127.0.0.1`; binding a non-loopback
  address prints a warning at startup.
- **`.mh` loading is defensive.** Every offset, length, and shape in the header is
  validated against the actual file size *before* allocation. A malformed model file
  must produce an error, never a panic and never a multi-gigabyte allocation. This
  code gets fuzz tests.
- **Request limits.** Body size caps, decode timeouts, and bounded image dimensions on
  every endpoint that accepts input.
- **No code execution from model files.** A `.mh` file is data — architecture is
  selected by *name* from a fixed registry, never constructed from the file.
- **No telemetry, ever.** mindhippo makes no outbound network calls except an explicit
  `mindhippo dataset fetch`.

---

## 8. Definition of done for any stage

A stage is done when:

1. `make` (clean → fmt → lint → test → build) is **green**.
2. `make cover` passes — every package under `internal/` at 90 % or above.
3. The stage's own acceptance criteria in its plan file are met and demonstrated.
4. New differentiable ops have gradcheck tests; new endpoints have envelope tests.
5. `openapi.yaml` matches reality, if the stage touched the API.
6. No file has grown into a god file (§2.10).
7. The plan file has moved to `features/done/`.
8. `README.md`'s stage table is updated.

The same gate applies at a much smaller grain: **`fmt`, `lint`, and `test` are run
and green before any change is reported complete**, one-line changes included. This
is a completion gate, not a pre-push ritual, and "it compiled" is not a substitute
for running it.

Changes land on feature branches via PR, DCO signed off (`git commit -s`). **Commits
are never made automatically** — the maintainer reviews and commits.

---

## 9. Non-goals

Recorded so they are not proposed later:

- GPU / accelerator support, distributed or multi-machine training.
- Competitive accuracy or throughput; ONNX or any framework interop.
- Loading pretrained weights from PyTorch/TensorFlow — mindhippo trains its own.
- Any runtime dependency on a hosted model provider.
- A general-purpose autodiff library for third parties. `internal/` is internal on
  purpose; if a stable public API is ever wanted, that is its own stage.

---

## 10. Risks

| Risk | Mitigation |
|---|---|
| Silent wrong gradients | Mandatory numerical gradcheck on every op (§2.4) |
| CPU training too slow to iterate | Small models by design; committed test subset; stage 140 optimises behind a fixed API |
| Chat quality disappoints | The honesty rule (§0); retrieval-first in 90 so something genuinely useful exists before the generative experiment in 120 |
| Scope creep into a framework | The non-goals list; `internal/` only |
| float32 accumulation error | float64 accumulators in reductions; tolerance-based test comparisons |
