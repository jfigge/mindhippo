# scripts

Support tooling invoked by the [`Makefile`](../Makefile). Nothing here is part of
the mindhippo binary.

| Script | Added by | What it does |
|--------|----------|--------------|
| `coverage.sh` | feature 00 | `make cover` — aggregates a Go coverage profile by package and fails if any package under `internal/` is below the project minimum (90%). `go test -cover` reports the number but cannot fail on it, and an unenforced coverage rule decays. Packages with no executable statements are exempt automatically. |

**Dataset fetching is not a script here.** `make dataset` runs
`mindhippo dataset fetch`, so the download, the SHA-256 verification, and the
atomic extraction live in `internal/data/fetch.go` where they are covered by
tests. A shell script would have been a second implementation of the checksum
check — the one part that must not be wrong — with no way to test it.
| `release.sh` | feature 150 | `make release VERSION=x.y.z` — tags and publishes, mirroring the sibling projects' release flow. |

Shell scripts are POSIX `sh` where possible, `set -euo pipefail` where bash is
warranted, and they fail loudly rather than half-succeeding.
