# scripts

Support tooling invoked by the [`Makefile`](../Makefile). Nothing here is part of
the mindhippo binary.

| Script | Added by | What it does |
|--------|----------|--------------|
| `coverage.sh` | feature 00 | `make cover` — aggregates a Go coverage profile by package and fails if any package under `internal/` is below the project minimum (90%). `go test -cover` reports the number but cannot fail on it, and an unenforced coverage rule decays. Packages with no executable statements are exempt automatically. |
| `fetch-mnist.sh` | feature 30 | `make dataset` — downloads the four MNIST IDX files into the git-ignored `data/mnist/`, prints the source and licence, verifies SHA-256, and gunzips. The only thing in this project that touches the network. |
| `release.sh` | feature 150 | `make release VERSION=x.y.z` — tags and publishes, mirroring the sibling projects' release flow. |

Shell scripts are POSIX `sh` where possible, `set -euo pipefail` where bash is
warranted, and they fail loudly rather than half-succeeding.
