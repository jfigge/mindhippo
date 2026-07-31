# CLAUDE.md

Guidance for Claude Code (and other agents) working in this repository.

## What this is

**mindhippo** — a machine-learning runtime written **from scratch in pure Go**:
tensors, reverse-mode automatic differentiation, a neural-network toolkit, models
trained on a laptop CPU, and an HTTP inference server with an embedded web
console. You draw a handwritten digit in the browser and watch the network decide
what it is.

Every tensor operation, derivative, layer, optimiser, and model here is
first-party code written against the Go standard library. **No PyTorch, no
TensorFlow, no gonum, no BLAS, no cgo, no GPU — and no Anthropic, OpenAI, or any
other hosted model behind any of it.** That last point is the entire premise: if
a design appears to need a hosted LLM, the design is wrong.

> ⚠️ Educational / portfolio project. **Not audited, not for production.**
> Its value is that every step from a pixel to a prediction can be read and
> stepped through.

## Layout

The Go module is rooted at **`src/`** (`module github.com/jfigge/mindhippo`,
Go 1.26). Run Go commands from `src/`, but prefer the Makefile targets at the
repo root.

- `src/cmd/mindhippo` — binary entrypoint
- `src/internal/tensor` — **tensors + the autograd tape**; the foundation
- `src/internal/nn` — Module interface, layers, activations, losses, optimisers
- `src/internal/data` — datasets, batching, IDX reader, image preprocessing
- `src/internal/model` · `train` — the `.mh` format, registries, training loop
- `src/internal/httpapi` · `src/web` — inference server, embedded `/ui` + `/swagger`
- `src/internal/text` · `chat` · `models` — tokenisers, chat agent, architectures
- `src/e2e` — build-tagged integration suite · `src/testdata` — committed fixtures
- `docs/`, `website/`, `features/` — user guide, site, per-stage build plans

Packages not yet implemented hold a `doc.go` naming the feature that fills them
in. Read that before assuming a package is empty by accident.

## Commands (run from repo root)

```console
make            # full pipeline: clean → fmt → lint → test → build
make build      # build ./build/mindhippo for the host
make test       # unit tests with the race detector + coverage
make e2e        # integration suite (feature 50 on)
make lint       # golangci-lint
make fmt        # format (gofumpt)
make vuln       # govulncheck
make dataset    # fetch MNIST into data/ (feature 30 on)
make train      # train the digit classifier (feature 40 on)
make help       # list every target
```

Keep `make` (which includes `test -race`) and `make vuln` green before pushing.

## How work is organised

Stages, in order, one at a time — the sibling-project process.

1. [`features/master-feature.md`](features/master-feature.md) settles the
   architecture, the numeric conventions, and the rules no stage may contradict.
   **Read it before writing a stage plan or a substantial change.**
2. [`features/ROADMAP.md`](features/ROADMAP.md) is the index of stages.
3. Each `features/NN-*.md` is one stage: Context, Goal, settled Design decisions,
   numbered Implementation steps, Acceptance criteria, Constraints, Verify.
   **The design decisions in a stage plan are settled — implement them, do not
   relitigate them.**
4. When a stage lands, move its plan to `features/done/` and update the stage
   table in `README.md`.

## Conventions

- **License Apache-2.0.** New Go files carry the SPDX header:
  ```go
  // Copyright (c) the mindhippo authors
  // SPDX-License-Identifier: Apache-2.0
  ```
- **The mathematics is standard-library only.** `internal/tensor`, `nn`, `data`,
  `text`, and every model use `math`, `math/rand/v2`, `sort`, `sync` and friends.
  Third-party packages are permitted only for plumbing outside the maths — today
  `spf13/cobra`, and nothing else. Any addition needs an entry in `NOTICE` and a
  line in master §2.1. **No cgo**: `CGO_ENABLED=0` must build.
- **No hosted model at runtime, ever.** No stage may call a model provider.
- **Every differentiable operation ships a numerical gradient check.** Analytic
  gradient vs. central finite difference `(f(x+h) − f(x−h)) / 2h`, relative
  tolerance, `h = 1e-3` for float32. **An op without a gradcheck test is an
  incomplete op** — a wrong gradient does not crash, it silently learns nothing,
  and this is the only reliable way to catch it.
- **Determinism by construction.** Randomness comes from an explicitly passed
  `*rand.Rand`, never the global source; never rely on map iteration order. Every
  training entry point takes `--seed`, and a seed reproduces a run exactly.
- **float32 data, float64 accumulators** in reductions. Compare with a tolerance
  in tests, never `==`.
- **Batch-first shapes**, always: `[batch, features...]`. A single example is a
  batch of one.
- **Gradients accumulate.** `ZeroGrad()` before every backward pass; forgetting it
  is the most common bug in this domain.
- **The layering holds.** `tensor` knows nothing of neural networks; `nn` knows
  nothing of files or HTTP; the surfaces know nothing of gradients. Training and
  serving are separate lifecycles — `train` writes a `.mh`, `serve` loads one and
  never trains.
- **One preprocessing implementation.** The transform applied to an image at
  training time is the identical Go code path applied at inference time, from the
  CLI and from the browser. A second implementation in JavaScript would drift and
  produce a model that passes every test and fails on the canvas.
- **Keep the OpenAPI spec current.** The `/v1/*` API is described by
  `src/web/swagger/openapi.yaml`, embedded and served at `/swagger`. **Whenever
  you add, remove, or change an endpoint — a path, a method, a request field, or a
  response shape — update `openapi.yaml` in the same change.** The Swagger UI
  bundle is vendored third-party; don't hand-edit it.
- **No UI framework, ever.** The console is vanilla ES modules + plain CSS custom
  properties, embedded with `go:embed`. No bundler, no npm in the app path, no
  CDN — it must work offline.
- **Clarity beats speed until feature 140**, which optimises behind an unchanged
  API and keeps the naive implementation as the reference the fast path is
  differential-tested against.
- **Every stage explains itself.** Package docs say what the mathematics *is*, not
  just what the code does; comments state a derivative in maths before the code
  states it in Go. This repository is a teaching artefact — a stage that lands
  working code and no explanation is half-landed.
- **The honesty rule.** The chat agent is worse than a hosted LLM and the project
  never pretends otherwise. Docs show real, unretouched samples. A retrieval agent
  that says "I don't know" is a correct retrieval agent.
- Work on feature branches; open PRs against `main`.

## Git & committing

**Do not commit automatically.** Make and stage changes, run the checks, and
report what changed — then let the maintainer review and commit. Only run
`git commit` when the user explicitly asks you to in that message.
(`git commit` is also denied by `.claude/settings.json`.)

When a commit *is* requested, every commit must be **DCO signed off**
(`git commit -s`) — see [CONTRIBUTING.md](CONTRIBUTING.md) and [DCO](DCO).

## Datasets

Training data is **not committed** beyond small fixtures in `src/testdata/`.
Full datasets live in the git-ignored `data/` directory and are fetched by an
explicit `make dataset` / `mindhippo dataset fetch`, which prints the source URL
and licence and verifies a SHA-256.

**Library code never downloads anything.** A missing dataset produces an
actionable error naming the `make` target that fetches it — never a panic, never
a silent download. Full-dataset training is never part of `make test`; the
committed 200-example MNIST subset keeps the unit suite to a few seconds.
