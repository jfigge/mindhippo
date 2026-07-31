# Feature 40 — The digit classifier & `mindhippo train`

## Context
Everything is now in place and unconnected: an autodiff engine (10), a layer vocabulary
(20), and 70 000 handwritten digits in shuffled batches (30). This stage joins them and
produces the thing the project was started for — **a program that looks at a picture of
a handwritten number and tells you which number it is**, having been taught by nothing
but examples and the chain rule.

It also produces the artefact everything downstream depends on: a **trained model
saved to a file**, with enough provenance in it to know what it is, what it was trained
on, and how to feed it.

## Goal
`mindhippo train mlp` trains a 784 → 128 → 10 network on MNIST to **≥97 % test
accuracy** in a few minutes of laptop CPU, streaming per-epoch metrics; saves it as a
versioned `.mh` file carrying its architecture, preprocessing, and training provenance;
and `mindhippo predict --model digits.mh image.png` prints the predicted digit with its
confidence.

## Design decisions (settled — do not relitigate)
- **The architecture is the boring one, on purpose**: `Dense(784, 128) → ReLU →
  Dense(128, 10)`, logits out, `CrossEntropyLoss`, Adam at `lr=1e-3`, batch size 64,
  ~15 epochs. It reaches ~97–98 % and it is small enough to hold in your head. Feature 70
  introduces the CNN that beats it; the comparison is the lesson, so the MLP must be
  genuinely well-trained and not strawmanned.
- **Architectures are registered by name in `internal/models`**, a
  `map[string]func(cfg) nn.Module` populated at init. `mindhippo train mlp` looks up
  `"mlp"`. This registry is also what makes `.mh` loading safe: the file names an
  architecture, the loader looks it up, and **no structure is ever constructed from file
  contents** (master §7).
- **The `.mh` format** (master §2.7), defined here and unchanged afterwards:

  | Offset | Content |
  |---|---|
  | 0 | magic `MNDH` (4 bytes) |
  | 4 | format version, uint32 LE |
  | 8 | header length, uint32 LE |
  | 12 | JSON header |
  | … | raw little-endian float32 tensor payload |

  The JSON header carries: architecture name + config, the input transform
  (`"scale255"` — feature 30's decision), class labels, and a `provenance` block
  (dataset, examples, epochs, batch size, optimiser + hyperparameters, **seed**, git
  commit, mindhippo version, timestamp, final train/test loss and accuracy, wall-clock
  duration). Then a manifest: for each parameter, `{name, shape, offset, length}`.
- **Loading is defensive** (master §7). Every offset and length is validated against the
  actual file size *before* any allocation; shapes must match the architecture the
  registry builds; the total payload length must be exactly consumed. Malformed input
  errors, never panics, never allocates unbounded. **This code gets a fuzz test** —
  `FuzzLoadModel` — because it is the one place in the project that parses untrusted
  bytes.
- **Parameter naming is structural and stable** (`layer0.weight`, `layer0.bias`, …),
  derived from `Parameters()` order, which feature 20 made a tested guarantee.
- **The training loop lives in `internal/train`** and is written **once**, against the
  `data.Dataset` interface and the `nn.Module` interface, so features 70/100/110 reuse
  it unchanged. Its shape: for each epoch — iterate batches, forward, loss, `ZeroGrad`,
  `Backward`, `Step`, accumulate metrics; then evaluate on the held-out set under
  `NoGrad`; then report.
- **Metrics reporting goes through a `Reporter` interface** with a terminal
  implementation now, so feature 130 can add a streaming one without touching the loop.
- **Evaluation runs under `tensor.NoGrad`** and is asserted not to allocate gradient
  buffers. Forgetting this is a silent memory and time cost.
- **The test-set is touched once per epoch for reporting and never for any decision.**
  No early stopping on test, no hyperparameter choice from test. Where a decision needs
  data, it uses a validation split carved from train. State this in the docs — it is the
  methodological point that separates a real result from a self-deceiving one.
- **Image input at predict time is decoded from PNG/JPEG** (stdlib `image/*`),
  converted to greyscale, resized to 28×28 by area-averaging, and — critically —
  **matched to MNIST's convention: white digit on black background, centred by centre of
  mass**. MNIST is not raw scans; it is size-normalised and centred, and a model trained
  on it fails on anything that is not. The preprocessing is a named, tested function in
  `internal/data`, because feature 60's canvas must apply the *same* one.
- **A training run must be reproducible.** `--seed` fixes initialisation and shuffling;
  the same seed and config produce the same final accuracy. Asserted by a short test on
  the committed subset.

## Implementation steps
1. **`internal/model/format.go`** — `Save(m nn.Module, hdr Header, w io.Writer)` and
   `Load(r io.Reader) (nn.Module, Header, error)`, the header structs, the magic/version
   constants, and the validation described above. Round-trip tests (save → load →
   identical parameters bit-for-bit), malformed-input tests, and `FuzzLoadModel`.
2. **`internal/model/registry.go`** — architecture registry, `Register(name, builder)`,
   `Build(name, cfg)`, `List()`. `internal/models/mlp.go` registers `"mlp"`.
3. **`internal/train/loop.go`** — `Trainer{Model, Optimizer, Loss, Reporter}` with
   `Fit(train, val Dataset, cfg Config) (Result, error)`. Metrics: loss, accuracy,
   examples/sec, epoch duration. `Evaluate(ds)` under `NoGrad`.
4. **`internal/train/metrics.go`** — running mean loss, top-1 accuracy, and a
   **confusion matrix**, rendered as a labelled 10×10 grid. The confusion matrix is
   worth building: it turns "97 %" into "it confuses 4 and 9, and 3 and 5", which is the
   first genuinely interesting thing the project says about what the network learned.
5. **`internal/data/image.go`** — `PrepareImage(img image.Image) (*tensor.Tensor, error)`:
   greyscale, invert if the background is light, crop to the ink bounding box, scale to
   fit a 20×20 box preserving aspect, centre by centre of mass in a 28×28 field, scale to
   `[0,1]`. Each step is MNIST's documented preprocessing; cite it in the comment. Test
   against the committed subset by round-tripping a rendered digit back through it.
6. **`mindhippo train`** — flags: `--arch` (default `mlp`), `--data`, `--epochs`,
   `--batch`, `--lr`, `--seed`, `--out`, `--val-split`, `--format`. Prints a
   `nn.Summary()` before starting, a per-epoch metric line during, and a confusion
   matrix plus a saved-model path at the end.
7. **`mindhippo predict`** — `--model`, an image path or `-` for stdin, `--top-k`.
   Prints the predicted class and confidence; `--format=json` emits the full probability
   vector. Accepts a raw 28×28 IDX index too (`--dataset-index N`), which makes it
   testable without any image file.
8. **`mindhippo model inspect|list`** — `inspect` prints the header and provenance
   **without loading the weights** (that is the whole reason the header is at the front
   and self-describing), plus parameter count and file size. `list` scans a directory.
9. **`doc.go` for `train`** — what an epoch is, what a batch is, why the loss goes down
   and the accuracy up but not monotonically, what overfitting looks like in the two
   curves, and why the test set is not allowed to influence anything.

## Acceptance criteria
- `mindhippo train mlp --seed 42` reaches **≥97 % test accuracy** and writes a `.mh`
  file. The run is reproducible: the same seed gives the same final accuracy.
- `mindhippo model inspect digits.mh` prints architecture, provenance, and metrics
  without reading the payload.
- Save → load → predict yields **bit-identical** outputs to the in-memory model.
- `FuzzLoadModel` runs clean; every hand-written malformed file errors without panic and
  without a large allocation.
- `mindhippo predict --model digits.mh --dataset-index 0` correctly classifies at least
  9 of the first 10 test images.
- `mindhippo predict --model digits.mh digit.png` works on a real PNG of a hand-drawn
  digit.
- The confusion matrix renders and its row/column sums equal the test-set class counts.
- A fast test on the committed 200-example subset trains a small net to ≥90 % within a
  fixed epoch budget, in under 10 seconds, in `make test`.
- `make` green.

## Constraints
- Standard library (`image`, `image/png`, `image/jpeg` included) plus the internal
  packages and cobra. Nothing else.
- Full-dataset training is **never** in `make test` — only the committed subset.
- No convolutions here. The MLP must be honest, so feature 70's comparison means
  something.
- No HTTP, no web assets — features 50 and 60.
- No new tensor ops without gradcheck tests.

## Verify
```console
make dataset
go -C src run ./cmd/mindhippo train mlp --seed 42 --out ../digits.mh
go -C src run ./cmd/mindhippo model inspect ../digits.mh
go -C src run ./cmd/mindhippo predict --model ../digits.mh --dataset-index 0
go -C src test ./internal/model/ ./internal/train/ -race -cover
go -C src test ./internal/model/ -run FuzzLoadModel -fuzz FuzzLoadModel -fuzztime 30s
make
```
