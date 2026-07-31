# testdata

Committed test fixtures. Everything here is small, reviewable, and reproducible —
nothing in this directory is a mystery blob.

Planned contents:

| Path | Added by | What it is |
|------|----------|------------|
| `mnist-subset/` | feature 30 | A deterministic, class-balanced **200-example** slice of MNIST (100 train / 100 test) in real IDX format, ~160 KB. It lets the test suite exercise genuine data without a download and without taking a minute. The generator that produces it is documented in `internal/data`, so the fixture can be regenerated and diffed rather than trusted. |
| `models/` | feature 40 | Tiny `.mh` files for format round-trip tests, plus hand-written malformed files that the loader must reject cleanly. |
| `images/` | feature 40 | A handful of hand-drawn digit PNGs for the preprocessing and `predict` tests. |

**The full MNIST dataset is never committed.** It lives in the git-ignored `data/`
directory at the repo root and is fetched with `make dataset`.
