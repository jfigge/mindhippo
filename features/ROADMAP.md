# mindhippo — Implementation Roadmap

**mindhippo** is a **from-scratch machine-learning runtime and inference server written
in pure Go**. Every tensor operation, every derivative, every layer, every optimiser,
and every model in this repository is first-party code written against the Go standard
library — there is no PyTorch, no TensorFlow, no BLAS binding, no GPU, and **no hosted
LLM behind any of it**. mindhippo trains its own small models on a laptop CPU and serves
them behind an HTTP API with an embedded web console: you draw a digit with the mouse
and watch the network decide what it is, and you hold a conversation with a chat agent
that has never spoken to a model provider.

The point is not to beat anyone's benchmark. The point is that when it answers *"that's
a 7"*, you can follow the arithmetic that produced the answer all the way down.

It is built with the same engineering setup as its siblings **keephippo**
(`/Users/jason/src/go/projects/keephippo`) and **chiphippo**
(`/Users/jason/src/js/projects/chiphippo`): a `Makefile`-driven pipeline, the Go module
rooted at `src/`, an embedded web console at `/ui`, Swagger UI at `/swagger`, and
Apache-2.0 with CI green from commit one.

## How to use these plans

Read [`master-feature.md`](master-feature.md) first — it settles the architecture,
the numeric conventions, and the rules no stage may contradict.

Each numbered file is one **stage**, written to be implemented **in order, one at a
time**. Every plan follows the house feature-doc shape — Context, Goal, settled Design
decisions, numbered Implementation steps, Acceptance criteria, Constraints, and a
Verify recipe. When a stage is finished, move its file into `features/done/`. Later
stages assume the earlier ones have landed; each names its prerequisites in **Context**.

The emphasis is **foundations first**: stages 10 and 20 build the tensor engine and the
autodiff that everything else stands on, and they are the two stages worth taking
slowly. Stages 30–60 turn that engine into something you can point a mouse at.

## Stages

| #   | Plan | What it delivers | Depends on |
|-----|------|------------------|------------|
| 00  | [Project scaffold & build system](done/00-project-scaffold.md) | Repo layout, Makefile, `src/` Go module, cobra CLI with `version`/`info`, CI (fmt · lint · test · build · vuln · CodeQL), Apache-2.0 + legal files, `CLAUDE.md` | — |
| 10  | [Tensor core & autograd](done/10-tensor-and-autograd.md) | N-dimensional float32 tensors (shape, strides, row-major, views), broadcasting, elementwise + reduction + matmul ops, and **reverse-mode automatic differentiation on a tape** — with numerical gradient checking as the proof | 00 |
| 20  | [Layers, losses & optimisers](done/20-nn-toolkit.md) | The `nn` package: `Module` interface, Dense, activations (ReLU/Sigmoid/Tanh/Softmax), losses (MSE, cross-entropy), initialisers (Xavier/He), optimisers (SGD, Momentum, Adam), `Sequential` — proven by a network that learns **XOR** | 10 |
| 30  | [Datasets & the MNIST pipeline](done/30-data-pipeline.md) | `Dataset`/`Batcher` abstractions, seeded shuffling, train/val split, the **IDX file reader**, MNIST fetch via `make dataset`, normalisation, and the committed 200-example test subset | 10 |
| 40  | [The digit classifier & `mindhippo train`](done/40-digit-classifier.md) | The first real model — a 784→128→10 MLP reaching **≥97 % test accuracy** — plus the training loop with live metrics, the versioned **`.mh` model format** with provenance, and `mindhippo train` / `predict` / `model inspect` | 20, 30 |
| 50  | [Inference server & HTTP API](done/50-inference-server.md) | `mindhippo serve`: model registry loaded from disk, `POST /v1/models/{name}/predict`, `GET /v1/models`, health/ready, the keephippo-style JSON envelope, and **`openapi.yaml` served as Swagger UI at `/swagger`** | 40 |
| 60  | [Web console at `/ui`](done/60-web-console.md) | The payoff: **draw a digit on a canvas and watch it classified live**, with a probability bar chart, the 28×28 downsample shown as the network sees it, a model browser, and a hidden-layer activation view. Vanilla JS, embedded via `go:embed` | 50 |

## Stages (next wave — plan files unwritten; author one in the house format when promoted)

| #   | Stage | What it would deliver | Depends on |
|-----|-------|----------------------|------------|
| 70  | Convolutional networks | `Conv2D`, `MaxPool2D`, `Flatten`, dropout, batch norm — and a CNN that beats the MLP (**≥99 %**) on the same data, with the learned first-layer filters rendered in the console so you can see what edges it found | 40 |
| 80  | Text: tokenisers, vocab & embeddings | `internal/text`: normaliser, word-level tokeniser then BPE, `Vocabulary` with special tokens, an `Embedding` layer, and **word vectors trained from scratch** (skip-gram) — explorable in the console by nearest-neighbour, including the `king − man + woman` party trick | 20 |
| 90  | Chat v1 — intent classification & retrieval | The honest non-LLM agent: intent classifier over sentence embeddings, a curated knowledge base, entity/slot extraction, a **confidence threshold that makes it say "I don't know"**, conversation state, `POST /v1/chat`, a console chat pane, and `mindhippo chat` | 80, 50 |
| 100 | Recurrent networks | `RNNCell`, `LSTMCell`, sequence batching with padding/masking, **backpropagation through time**, gradient clipping — and a char-level model that generates text, demonstrating exactly where recurrence runs out of memory | 20 |
| 110 | Attention & a tiny transformer | Scaled dot-product attention, multi-head attention, positional encoding, layer norm, residual connections, causal masking — a small **decoder-only transformer** trained on public-domain text. The stage where "how does an LLM work?" gets a concrete answer | 100 |
| 120 | Chat v2 — the generative agent | Sampling strategies (greedy, temperature, top-k, top-p), token streaming over SSE, the console chat pane upgraded to token-by-token generation, and documentation showing **unretouched samples** of what a laptop-scale transformer actually produces | 110, 90 |
| 130 | Training observability | Live loss/accuracy streamed to the console during training, curve plots, checkpoint + resume, early stopping, LR schedules, and `mindhippo train --watch` | 40 |
| 140 | Performance | Goroutine-parallel and cache-blocked matmul kernels, memory pooling, `testing.B` benchmarks — **behind an unchanged API**, with the naive implementation kept as the reference the fast path is differential-tested against | 10 |
| 150 | User guide & website | One Markdown source → `docs/USER_GUIDE.md`, hosted `website/docs/`, and mindhippo.com — mirroring the siblings' docs build | 10–140 |

## Backlog (ideas, no plan file)

| Idea | What it would deliver |
|------|----------------------|
| Fashion-MNIST & CIFAR-10 | Harder image datasets; colour channels; where a small CNN stops being enough |
| Autoencoders & embeddings visualiser | Dimensionality reduction, denoising, a 2-D projection of the digit manifold in the console |
| Classical baselines | k-NN, naive Bayes, logistic regression — the honest comparison that shows what deep learning is and isn't buying you |
| Quantisation | int8 weights, size/accuracy trade-off measured rather than assumed |
| Reinforcement learning | Q-learning on a small grid world; a different learning paradigm entirely |
| ONNX export | Interop with the outside world — explicitly a non-goal for the runtime, plausible as an export-only stage |

## Cross-cutting conventions (apply in every stage)

- **Pure standard library for the maths.** `internal/tensor`, `internal/nn`,
  `internal/data`, `internal/text`, and every model use only `math`, `math/rand/v2`,
  `sort`, `sync`, and friends. Third-party packages are for plumbing (cobra) only, and
  every one is recorded in `NOTICE`. **No cgo** — `CGO_ENABLED=0` must build.
- **No hosted model, ever.** No stage may call Anthropic, OpenAI, or any other
  provider at runtime. If a design seems to need one, the design is wrong.
- **Every differentiable op ships a gradcheck test.** Analytic gradients are compared
  against central finite differences before the op is considered to exist. A wrong
  gradient does not crash — it silently learns nothing, and it is the hardest bug in
  this domain to find any other way.
- **Determinism by construction.** Randomness comes from an explicitly passed
  `*rand.Rand`, never the global source. Every training entry point takes `--seed`, and
  a seed reproduces a run exactly.
- **float32 data, float64 accumulators.** Reductions accumulate wide and narrow on the
  way out. Tests compare with a tolerance, never `==`.
- **Clarity beats speed until stage 140.** The naive implementation is the readable
  one, it stays in the repo as the reference, and optimisation happens behind an
  unchanged API.
- **The layering holds.** `tensor` knows nothing of networks; `nn` knows nothing of
  files or HTTP; the surfaces know nothing of gradients.
- **Training and serving are separate lifecycles.** `train` writes a `.mh` file;
  `serve` loads immutable artefacts and never trains.
- **No UI framework.** The console is vanilla ES modules + plain CSS custom properties,
  embedded with `go:embed`, matching keephippo's `/ui`.
- **The OpenAPI spec is part of the API.** Any change to a path, method, request field,
  or response shape updates `src/web/swagger/openapi.yaml` in the same change.
- **Every stage explains itself.** Package docs in `doc.go` say what the maths *is*, not
  just what the code does. This repository is a teaching artefact; a stage that lands
  working code and no explanation is half-landed.
- **Done means `make` green** — clean → fmt → lint → test → build — plus the stage's own
  acceptance criteria.
