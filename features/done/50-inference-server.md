# Feature 50 — Inference server & HTTP API

## Context
Feature 40 produced a `.mh` file that classifies handwritten digits, reachable from a Go
CLI. This stage makes it reachable from **anything** — curl, a browser, another
language, the web console feature 60 builds on top of this.

This is the "AI API" the project set out to build. Worth noticing what it is *not*: it
is a normal HTTP server that happens to run matrix multiplications. There is no queue,
no GPU scheduler, no token accounting, no provider behind it. A request comes in, a
forward pass runs, JSON goes out. Once the model exists, serving it is ordinary web
engineering — which is itself a useful thing to have demonstrated.

## Goal
`mindhippo serve` loads every `.mh` file in a directory into a registry and exposes
them over a versioned HTTP API — `GET /v1/models`, `GET /v1/models/{name}`,
`POST /v1/models/{name}/predict` — with the keephippo JSON envelope, health and ready
probes, and the **OpenAPI spec served as Swagger UI at `/swagger`**.

## Design decisions (settled — do not relitigate)
- **The server never trains.** It loads immutable artefacts and runs forward passes
  under `tensor.NoGrad` (master §4). No endpoint mutates a model. This is what makes the
  server safe to run concurrently and fast to start, and it is a hard boundary.
- **Route on `net/http`'s method-aware `ServeMux`** (Go 1.22+ patterns like
  `POST /v1/models/{name}/predict`). No router dependency — the standard library has
  done this natively for years now, and the project's dependency budget is cobra.
- **The envelope mirrors keephippo** so the two hippos read alike:
  ```json
  { "data": { ... }, "warnings": [] }
  { "errors": ["model not found: digits"] }
  ```
  with keephippo's status-code discipline: 400 malformed, 404 unknown model, 413 too
  large, 415 wrong content type, 422 well-formed but wrong shape, 500 internal.
- **Input accepts three encodings**, negotiated by `Content-Type`, all landing on the
  same tensor:
  1. `application/json` with `{"pixels": [784 floats in 0..1]}` — the raw form.
  2. `application/json` with `{"image": "data:image/png;base64,…"}` — what feature 60's
     canvas sends.
  3. `image/png` or `image/jpeg` as a raw body — what `curl --data-binary` sends.

  All three route through **feature 40's `data.PrepareImage`**, unchanged. The
  preprocessing must be the identical code path the training pipeline used, or the
  model will appear broken in the browser while passing every test (feature 30's
  train/serve skew warning, made concrete).
- **The response is the full picture, not just the answer**: predicted class, its
  confidence, the complete probability vector with class labels, and inference duration
  in microseconds. A prediction API that returns only the argmax is one that cannot be
  debugged, and feature 60 needs the whole vector for its bar chart anyway.
- **Concurrency: models are read-only after load, so a forward pass is safe in parallel**
  — *provided* no tensor is mutated. Feature 10 established that ops allocate their
  outputs; this stage adds a test that hammers one model from many goroutines under
  `-race` and asserts identical results. If that test fails, the bug is in `tensor`, and
  it is a bug worth finding here rather than in production.
- **Loopback by default** (master §7). `--addr` defaults to `127.0.0.1:8300`; a
  non-loopback bind prints a prominent warning at startup. `MINDHIPPO_ADDR` /
  `MINDHIPPO_MODELS` env fallbacks.
- **Limits on everything**: `MaxBytesReader` on bodies (default 4 MiB), `ReadTimeout`,
  `WriteTimeout`, `IdleTimeout`, and bounded decoded image dimensions (reject before
  allocating — an image header claiming 50 000 × 50 000 must not be decoded).
- **Structured logging via `log/slog`**, one line per request: method, path, status,
  duration, model, and predicted class. No request bodies in logs.
- **Graceful shutdown** on SIGINT/SIGTERM with a drain timeout.
- **The OpenAPI spec is authored by hand and is part of the API** (master §2.6). It is
  embedded with `go:embed` alongside a vendored Swagger UI bundle, and the rule — *any
  endpoint change updates `openapi.yaml` in the same change* — is enforced by a test
  that asserts every registered route appears in the spec.
- **No authentication.** Loopback, educational, single-user. Saying so explicitly is the
  decision; adding auth later is a stage, not a patch.

## Implementation steps
1. **`internal/model/registry.go` (extended)** — `LoadDir(dir)` scanning for `*.mh`,
   loading each, keying by filename stem; `Get(name)`, `List()`. Load failures are
   reported per-model and do not abort startup: a broken file should not take the server
   down, and the failure appears in `GET /v1/models` as a model in an `error` state.
2. **`internal/httpapi/server.go`** — `Server{Registry, Logger, Config}`, the mux, the
   timeouts, graceful shutdown, and `Routes()` returning the registered pattern list
   (which the OpenAPI parity test consumes).
3. **`internal/httpapi/envelope.go`** — `respondData`, `respondErrors`, the status-code
   mapping, and a `writeJSON` that sets headers before the body. Table-driven golden
   tests over the envelope shapes, matching keephippo's pattern.
4. **`internal/httpapi/middleware.go`** — request ID, slog access log, panic recovery
   (a panic in a handler returns 500 and logs a stack, never kills the server), body
   size limit, and CORS restricted to loopback origins for the console.
5. **`internal/httpapi/predict.go`** — content-type negotiation, the three input paths,
   `data.PrepareImage`, the forward pass under `NoGrad`, and the response assembly.
   Reject early: wrong shape, wrong length, NaN or out-of-range pixel values.
6. **`internal/httpapi/health.go`** — `GET /v1/health` (process is up) and
   `GET /v1/ready` (at least one model loaded successfully). Distinguishing the two is
   the point; a server that is up with zero models is not ready.
7. **`src/web/swagger/`** — hand-written `openapi.yaml` (OpenAPI 3.0) describing every
   path, request body variant, response schema, and error, plus the vendored Swagger UI
   bundle recorded in `NOTICE` and never hand-edited. Served at `/swagger`.
8. **`mindhippo serve`** — flags `--addr`, `--models`, `--log-level`, `--ui` (reserved
   for feature 60, default true, currently serving a placeholder page that links to
   `/swagger`). On startup, print each loaded model with its architecture, parameter
   count, and accuracy from its provenance header — a startup banner that tells you what
   you are actually serving.
9. **`src/e2e/serve_test.go`** (build-tagged) — train a tiny model on the committed
   subset, serve it on a random port, predict over HTTP through all three input
   encodings, and assert the answers match the in-process model exactly.

## Acceptance criteria
- `mindhippo serve --models .` starts, banners its models, and serves on
  `127.0.0.1:8300`.
- `GET /v1/models` lists models with architecture, parameter count, input shape, class
  labels, and provenance summary.
- `POST /v1/models/digits/predict` returns the correct digit for all three input
  encodings, and the three agree exactly with each other and with `mindhippo predict`.
- Error cases return the right status and a helpful message: unknown model 404, malformed
  JSON 400, wrong pixel count 422, oversized body 413, wrong content type 415.
- `/swagger` renders and its "Try it out" performs a real prediction.
- The OpenAPI parity test passes: every registered route is documented.
- 100 concurrent predictions under `-race` produce identical results and no race report.
- SIGINT drains in-flight requests and exits 0.
- A model file that fails to load leaves the server running and appears in `GET
  /v1/models` with an error state.
- `make` green; `make e2e` green.

## Constraints
- Standard library plus the internal packages and cobra. No router, no middleware
  framework, no JSON library.
- No training, no model mutation, no state that survives a request.
- No authentication (decided above) and no telemetry.
- The web console is feature 60. `/ui` here is a placeholder page only.

## Verify
```console
go -C src run ./cmd/mindhippo serve --models .. &
curl -s localhost:8300/v1/models | jq .
curl -s -X POST localhost:8300/v1/models/digits/predict \
  -H 'content-type: image/png' --data-binary @digit.png | jq .
curl -s -X POST localhost:8300/v1/models/digits/predict \
  -H 'content-type: application/json' -d '{"pixels": [...]}' | jq .
open http://localhost:8300/swagger
make e2e && make
```
