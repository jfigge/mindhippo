# Feature 60 — Web console at `/ui`

## Context
Features 10–50 built a machine-learning runtime and put an HTTP API in front of it. It
works, and it is invisible. `curl` returning `{"class": 7, "confidence": 0.994}` is
correct and completely unpersuasive.

This stage is the payoff — **draw a digit with the mouse and watch the network decide
what it is, live, as you draw**. It is also the best debugging tool the project will
have: the moment you can see the 28×28 downsample the network actually receives, every
preprocessing bug becomes obvious, and every wrong answer becomes explicable rather than
mysterious.

## Goal
An embedded web console at `/ui` where you draw a digit on a canvas, see the prediction
update in real time with a probability bar chart, see the preprocessed 28×28 input the
model is actually given, and browse the loaded models and their provenance — served from
the same binary with no build step and no network dependency.

## Design decisions (settled — do not relitigate)
- **No UI framework, no bundler, no CDN.** Vanilla ES modules, plain CSS custom
  properties, embedded with `go:embed`, exactly as keephippo's `/ui` does. Every asset
  is served from the binary; the console works with the machine offline. A hard,
  permanent constraint carried in `CLAUDE.md`.
- **Two panes, one page.** Left: the drawing canvas and its controls. Right: the
  prediction — the winning digit rendered large, a horizontal probability bar per class,
  and the 28×28 preprocessed thumbnail. Feature 90 adds a chat pane as a third view
  behind a tab; the layout must anticipate that without building it.
- **The canvas is 280×280** (ten times the model input, so downsampling is a clean 10:1
  area average) with a round brush of ~20 px, white on black — matching MNIST's
  convention so what you draw resembles what the model was trained on.
- **Prediction is debounced, not per-pixel.** Predict ~150 ms after the pointer stops
  moving, and cancel in-flight requests when a new stroke starts (`AbortController`). A
  request per mousemove is both wasteful and visually noisy.
- **The client sends the raw 280×280 canvas as a PNG data URL** and lets the *server*
  preprocess with `data.PrepareImage`. It would be easy to downsample in JavaScript;
  it would also be a second implementation of the preprocessing, guaranteed to drift
  from the Go one, and that drift is precisely feature 30's train/serve skew warning.
  **One preprocessing implementation, in Go, used by training, the CLI, and the
  console.** The server returns the preprocessed 28×28 in the response so the client can
  display it without recomputing it.
- **The bar chart shows all ten classes, always**, sorted by class index not by
  probability, so the bars do not jump around as you draw. The winner is highlighted.
  Low confidence is shown honestly — no threshold that hides uncertainty.
- **Pointer events with `setPointerCapture`**, matching the chiphippo drag discipline, so
  drawing works with mouse, trackpad, touch, and stylus, and a stroke that leaves the
  canvas mid-drag still ends correctly.
- **Design tokens in `styles/theme.css`**, dark by default with a light variant via
  `prefers-color-scheme`, plus explicit `[data-theme]` overrides — the sibling
  convention. Class naming: `prefix-name` for elements, `block--modifier` for state.
- **The hidden-layer activation strip is in scope** and is the stage's most interesting
  extra: render the 128 hidden-unit activations as a small heatmap strip that changes as
  you draw. It costs one extra field in the predict response (`--include-activations`,
  off by default) and it makes the phrase "hidden layer" mean something concrete.
- **Accessibility is not optional.** Keyboard-reachable controls, an ARIA live region
  announcing the prediction, visible focus rings, and a text fallback stating the
  probabilities for anyone who cannot see the chart.
- **No analytics, no fonts from a CDN, no external requests of any kind.** A strict
  `script-src 'self'` CSP enforces it, and a test asserts the header is set.

## Implementation steps
1. **`src/web/` layout** — `index.html`, `styles/theme.css`, `styles/app.css`,
   `scripts/app.js`, `scripts/canvas.js`, `scripts/predict.js`, `scripts/chart.js`,
   `scripts/models.js`, and `icons/`. `src/web/web.go` holds the `go:embed` directive
   and the file server, mirroring keephippo's `src/web/web.go`.
2. **`canvas.js`** — a `DrawCanvas` class: pointer-capture stroke drawing with
   quadratic smoothing between points (raw line segments look jagged at brush size 20),
   `clear()`, `isEmpty()`, `toDataURL()`, and an `onchange` callback. DOM-free geometry
   helpers split out and unit-tested with `node --test`, per the sibling pure-logic/DOM
   discipline.
3. **`predict.js`** — the API client: debounce, `AbortController` cancellation, error
   surfacing, and a small state machine (`idle → pending → ok | error`) so the UI can
   show a spinner without flicker.
4. **`chart.js`** — the probability bars, rendered as DOM elements with CSS transitions
   (not canvas, so they are inspectable and accessible), plus the activation heatmap
   strip.
5. **`models.js`** — the model browser: a list from `GET /v1/models` with architecture,
   parameter count, training accuracy, dataset, and seed from the provenance header;
   selecting one switches which model the canvas predicts against. Being able to compare
   the MLP against feature 70's CNN by clicking between them is the reason this exists.
6. **Server-side additions** — extend feature 50's predict response with
   `preprocessed` (the 28×28 as a base64 PNG or a flat array) and optional
   `activations`; add the `--include-activations` request flag; serve `/ui` from the
   embedded FS with the CSP header; redirect `/` to `/ui`. **Update `openapi.yaml` in
   the same change** (master §2.6).
7. **The empty state and the honest state.** With no models loaded, `/ui` explains how
   to train one and links to `/swagger` — it does not show a broken canvas. When
   confidence is low, the UI says so plainly rather than asserting a digit.
8. **`make ui`** — a verification target mirroring keephippo's: assert every expected
   asset exists and every `<script>`/`<link>` in `index.html` resolves to a real embedded
   file. Cheap, and it catches the "renamed a file, forgot the tag" failure that
   `go:embed` otherwise turns into a blank page.
9. **Docs images** — capture a screenshot of the console classifying a hand-drawn digit
   into `docs/images/` for the README and the eventual user guide.

## Acceptance criteria
- `mindhippo serve` then opening `http://127.0.0.1:8300/ui` shows the console; `/`
  redirects to it.
- Drawing a digit produces a correct prediction within ~200 ms of the pointer stopping,
  for all ten digits drawn by hand.
- The 28×28 preprocessed thumbnail is displayed and visibly matches what was drawn —
  centred, scaled, white-on-black.
- The bar chart shows all ten probabilities, sums to ~1.0, and the highlighted winner
  matches the large digit readout.
- Clear resets canvas, chart, and readout to the empty state.
- The model browser lists every loaded model with real provenance, and switching models
  changes which one predicts.
- The activation strip updates as the drawing changes.
- Drawing works with mouse, trackpad, and touch; a stroke dragged off-canvas ends
  cleanly.
- Keyboard-only operation reaches every control; the prediction is announced in an ARIA
  live region.
- With no models loaded, the console explains what to do instead of erroring.
- No network request leaves the origin (verified in devtools); the CSP header is
  asserted by a test.
- `make ui` and `make` green.

## Constraints
- No framework, no bundler, no npm dependency in the app path, no CDN.
- **No preprocessing logic in JavaScript.** The canvas is captured raw and sent; Go
  preprocesses. One implementation only.
- No new model types — feature 70 owns the CNN.
- No chat UI — feature 90. Leave the tab seam, build nothing behind it.

## Verify
```console
make build && ./build/mindhippo serve --models .
open http://127.0.0.1:8300/ui        # draw 0-9; each should be recognised
make ui
node --test src/web/scripts/*.test.js
make
```
