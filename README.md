# mindhippo

> A machine-learning runtime written **from scratch in pure Go** — tensors,
> autodiff, neural networks, and an inference server, with no framework, no GPU,
> and no hosted language model anywhere in it.

[![CI](https://github.com/jfigge/mindhippo/actions/workflows/ci.yml/badge.svg)](https://github.com/jfigge/mindhippo/actions/workflows/ci.yml)
[![CodeQL](https://github.com/jfigge/mindhippo/actions/workflows/codeql.yml/badge.svg)](https://github.com/jfigge/mindhippo/actions/workflows/codeql.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-brightgreen.svg)](LICENSE)
![Platforms](https://img.shields.io/badge/platforms-macOS%20%C2%B7%20Linux%20%C2%B7%20Windows-blue)

Every tensor operation, every derivative, every layer, every optimiser, and every
model in this repository is first-party code written against the Go standard
library. There is no PyTorch, no TensorFlow, no BLAS binding, no cgo, and — this
is the part that matters — **no Anthropic, OpenAI, or other model provider behind
any of it**. mindhippo trains its own small models on a laptop CPU and serves them
over HTTP with an embedded web console: you draw a digit with the mouse and watch
the network decide what it is.

The point is not to beat anyone's benchmark. The point is that when mindhippo
answers *"that's a 7"*, you can follow the arithmetic that produced the answer all
the way down — through the softmax, through the matrix multiplications, to the
784 pixel values you drew — and every line of it is in this repo.

## What this is not

Worth being blunt about, because the field is not short of overclaiming:

- **Not a framework.** It will be slower than PyTorch by a wide margin, and that
  is fine. Clarity is the design goal; feature 140 makes it faster, but only
  behind an unchanged API and only with the naive version kept as the reference.
- **Not a GPU project.** CPU only, on purpose. Models small enough to train on a
  laptop are models small enough to understand.
- **Not an LLM, and the chat agent will not pretend to be one.** The first chat
  agent (feature 90) is an intent classifier over word embeddings with retrieval
  against a knowledge base — genuinely useful, incapable of hallucinating, and
  incapable of saying anything it was not given. The second (feature 120) is a
  small transformer trained from scratch on public-domain text, and it produces
  text that is grammatically shaped and semantically thin. The docs will show
  real, unretouched samples of exactly that. Seeing precisely where a tiny model
  falls down is the lesson, not a failure of it.
- **Not audited, and not for production.** It is an educational build.

## Status

Built in stages. See [`features/`](features/) for the per-stage plans and their
definitions of done, and [`features/master-feature.md`](features/master-feature.md)
for the architecture and the rules no stage may contradict.

| # | Stage | State |
|--:|-------|-------|
| 00 | Project scaffold · Makefile · CI · `mindhippo` binary | ✅ done |
| 10 | Tensor core & reverse-mode autograd | ✅ done |
| 20 | Layers, losses & optimisers — a network that learns XOR | ✅ done |
| 30 | Datasets, batching & the MNIST pipeline | ✅ done |
| 40 | The digit classifier · `mindhippo train` · the `.mh` format | ✅ done — **97.94%** |
| 50 | Inference server · `/v1` API · API reference | ✅ done |
| 60 | Web console at `/ui` — draw a digit, watch it classified | ✅ done |
| 70 | Convolutional networks | ⬜ next |
| 80 | Tokenisers, vocabularies & word embeddings | ⬜ |
| 90 | Chat v1 — intent classification & retrieval | ⬜ |
| 100 | Recurrent networks & character generation | ⬜ |
| 110 | Attention & a tiny transformer | ⬜ |
| 120 | Chat v2 — the generative agent | ⬜ |
| 130 | Training observability & checkpoints | ⬜ |
| 140 | Performance: parallel & cache-blocked kernels | ⬜ |
| 150 | User guide & website | ⬜ |

## Quick start

```console
# Build from source (Go 1.26+)
make build
./build/mindhippo info

# The full pipeline: clean → fmt → lint → test → build
make

# Every target, self-documented
make help
```

Train a digit classifier and use it:

```console
make dataset                     # fetch MNIST (~11 MB, checksum-verified)
make train                       # 97.94% test accuracy in about 90 seconds

./build/mindhippo model inspect build/digits.mh
./build/mindhippo predict --model build/digits.mh --dataset-index 0 --show
./build/mindhippo predict --model build/digits.mh my-digit.png
```

Then serve it over HTTP:

```console
./build/mindhippo serve --models build   # http://127.0.0.1:8300

curl -s localhost:8300/v1/models | jq .
curl -s -X POST localhost:8300/v1/models/digits/predict \
  -H 'content-type: image/png' --data-binary @my-digit.png | jq .
```

Then open **http://127.0.0.1:8300/ui** and draw a digit with the mouse.

![The mindhippo console classifying a hand-drawn 3](docs/images/console.jpg)

The console shows the whole picture: the probability for every digit, the 28×28
image the model actually received after preprocessing, and the 128 hidden units
lighting up as you draw. The API reference is at `/docs`, the spec at
`/openapi.yaml`.

## Layout

The Go module is rooted at **`src/`** (`module github.com/jfigge/mindhippo`, Go
1.26). Run Go commands from `src/`, but prefer the Makefile targets at the repo
root.

- `src/cmd/mindhippo` — the binary entrypoint
- `src/internal/tensor` — **n-dimensional arrays and the autodiff tape** (the
  foundation; everything else is an arrangement of this)
- `src/internal/nn` — layers, activations, losses, initialisers, optimisers
- `src/internal/data` — datasets, batching, the IDX reader, image preprocessing
- `src/internal/model` · `train` — the `.mh` file format and the training loop
- `src/internal/httpapi` · `src/web` — the inference server and the embedded console
- `src/internal/text` · `chat` · `models` — tokenisers, the chat agent, architectures
- `docs/`, `website/`, `features/` — user guide, site, and the per-stage build plans

## The rules that keep it honest

Carried in [`CLAUDE.md`](CLAUDE.md) and
[`features/master-feature.md`](features/master-feature.md):

- **The mathematics is standard-library only.** Third-party packages are for
  plumbing outside the maths; today that is `spf13/cobra` and nothing else.
- **No hosted model, at any stage, at runtime.**
- **Every differentiable operation ships a numerical gradient check.** A wrong
  gradient does not crash — it silently learns nothing, and gradcheck is the only
  reliable way to catch it.
- **Determinism by construction.** Randomness comes from an explicitly passed
  `*rand.Rand`; a seed reproduces a run exactly.
- **Every stage explains itself.** Package docs say what the mathematics *is*, not
  just what the code does. This repository is a teaching artefact.

## Sibling projects

mindhippo shares its engineering setup with the other hippos —
[keephippo](https://github.com/jfigge/keephippo) (a Vault-compatible secrets
manager, also Go), chiphippo (a 74xx logic simulator), and resthippo.

## License

[Apache-2.0](LICENSE). See [NOTICE](NOTICE) for attributions and
[CONTRIBUTING.md](CONTRIBUTING.md) for the DCO sign-off workflow.
