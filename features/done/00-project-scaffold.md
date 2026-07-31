# Feature 00 — Project scaffold & build system

## Context
The repo holds only `features/`. Everything else must be created. This stage stands up
the **skeleton** every later stage drops into, copying the proven engineering setup from
the sibling **keephippo** (`/Users/jason/src/go/projects/keephippo`) — the closest
precedent, since it is the other Go hippo with the same `src/`-rooted module, embedded
`/ui`, and Makefile-driven pipeline. Strip it to a mindhippo-sized shell: no storage,
no barrier, no seal, no secrets domain code at all.

There is no maths in this stage — no tensors, no networks, nothing that learns. Just a
binary that reports its own version, a green pipeline, and the conventions locked so
stage 10 can start on the tensor engine without stopping to argue about layout.

## Goal
A cloneable repo where `make` runs clean → fmt → lint → test → build green, `make build`
produces `build/mindhippo`, and `./build/mindhippo info` prints version, branch, commit,
and build time from `-ldflags`-injected metadata — with CI green on a fresh checkout.

## Design decisions (settled — do not relitigate)
- **Mirror keephippo's structure exactly** where it is not domain-specific: root
  `Makefile` as the authoritative command list, the Go module rooted at **`src/`**
  (`go -C src ...` from the Makefile), `internal/version` for ldflags metadata,
  `internal/command` for the cobra CLI, `scripts/` for tooling, `.github/workflows/`
  for CI. Do **not** copy keephippo's domain packages or its signing/release plumbing
  beyond the no-op shape.
- **Apache-2.0**, not keephippo's MPL-2.0. keephippo is MPL only because of its
  Vault clean-room obligation; mindhippo has no such constraint and Apache-2.0 matches
  chiphippo and resthippo. New Go files carry the SPDX header:
  ```go
  // Copyright (c) the mindhippo authors
  // SPDX-License-Identifier: Apache-2.0
  ```
- **Module `github.com/jfigge/mindhippo`, Go 1.26**, with a `toolchain` directive.
- **Dependencies: `spf13/cobra` and nothing else.** This is the whole dependency budget
  for the foreseeable project. `CGO_ENABLED=0` builds must work on every platform.
- **Default port 8300.** keephippo owns 8200; the hippos do not collide. Env fallbacks
  are `MINDHIPPO_ADDR` / `MINDHIPPO_MODELS`.
- **Tooling matches keephippo:** gofumpt for formatting, golangci-lint v2 (`default:
  standard` + `misspell`), govulncheck, `go test -race -cover`. `lint` and `vuln`
  degrade to a warning when the tool is absent locally; CI runs them for real.
- **The directory tree is created now, even where empty**, each with a `doc.go`
  carrying the SPDX header and a package comment stating what the package *will* hold.
  An empty directory that CI cannot see is an empty directory that drifts.

## Implementation steps
1. **Module & lint config.** `src/go.mod` — module `github.com/jfigge/mindhippo`,
   `go 1.26.0`, `toolchain go1.26.4`, requiring `spf13/cobra`. `src/.golangci.yml`
   copied from keephippo's (v2 schema, `default: standard`, `misspell`, gofumpt
   formatter, errcheck exclusions for `fmt.Fprint*`).
2. **Package tree with `doc.go` placeholders.** Create `src/internal/{version,command,
   tensor,nn,data,model,train,httpapi,text,chat,models}`, `src/web/`, `src/testdata/`,
   `src/e2e/`. Every package gets a `doc.go` with the SPDX header and a package comment
   naming the stage that fills it in (e.g. *"Package tensor implements n-dimensional
   float32 arrays and reverse-mode automatic differentiation. Filled in by feature 10."*).
3. **`internal/version`.** Exported `Version`, `Commit`, `Branch`, `BuildTime` string
   vars defaulting to `"dev"`/`"none"`, set via `-X`. A `String()` and an `Info()`
   returning a struct that marshals to JSON for `--format=json`.
4. **`internal/command`.** A cobra root command `mindhippo` with a description that
   states what the project is, plus `version` (prints the version string) and `info`
   (prints version + branch + commit + build time + Go version, honouring
   `--format=json`). Register a persistent `--format` flag (`text`|`json`) on the root
   so every later command inherits it.
5. **`cmd/mindhippo/main.go`.** Thin — `command.Execute()`, exit non-zero on error.
   Errors print to stderr, never panic to the user.
6. **Makefile.** Port keephippo's structure verbatim in shape: `GO`/`MODULE`/`BIN`/
   `SRC`/`BUILD_DIR`/`DIST_DIR`/`VERPKG` vars, `GOBIN` on `PATH`, ldflags injection
   from `git describe`, `-include dev.env` / `release.env`, `.DEFAULT_GOAL := all`,
   self-documenting `help` via `## ` comments. Targets: `all` (clean → fmt → lint →
   test → build), `help`, `version`, `info`, `install`, `dev`, `fmt`, `fmt-check`,
   `lint`, `test`, `e2e`, `vuln`, `build`, `build-{mac,linux,win}`, `dist-{mac,linux,
   win}`, `dataset` (stub until stage 30), `train` (stub until 40), `clean`.
7. **CI.** `.github/workflows/ci.yml` — on push to `main`/`release` and on PR:
   setup-go from `src/go.mod`, install tools, then `fmt-check → lint → test → build →
   vuln`. `.github/workflows/codeql.yml` for Go analysis. `.github/dependabot.yml` for
   gomod + actions. **Pin every action by commit SHA** (keephippo does; copy its pins).
8. **Legal & governance.** `LICENSE` (Apache-2.0 full text), `NOTICE` (project
   attribution + the cobra dependency + a placeholder section for dataset provenance
   that stage 30 fills in), `DCO` (copied from keephippo), `CONTRIBUTING.md` (DCO
   sign-off workflow, SPDX header policy, the `make` gate), `SECURITY.md` (private
   vulnerability reporting; note this is an educational project).
9. **`README.md`.** Badges (CI · CodeQL · License · platforms). A lead paragraph making
   the premise unmistakable — *from scratch, pure Go, no framework, no GPU, no hosted
   LLM*. The stage table from `ROADMAP.md` with state columns. A quick start. An
   explicit **"what this is not"** section (§9 of the master plan). The honesty rule
   about chat quality stated up front, not buried.
10. **`CLAUDE.md`.** What the project is, the layout, the Makefile commands, and the
    conventions that must survive contact with an agent: pure-stdlib maths, no hosted
    model, mandatory gradcheck, determinism/seeding, float32-with-float64-accumulators,
    SPDX headers, the OpenAPI-in-the-same-change rule, and **do not commit
    automatically** (with `Bash(git commit:*)` denied in `.claude/settings.json`,
    matching keephippo).
11. **Config & env.** `.gitignore` (build/, dist/, data/, dev.env, release.env,
    coverage, editor/OS noise — but **track `features/`**, as chiphippo does),
    `.editorconfig` (copy keephippo's), `dev.env.example`, `release.env.example`.
12. **A real test.** `internal/version` gets a test asserting the defaults and the JSON
    shape, and `internal/command` gets one executing `version` and `info` against a
    captured buffer — so `go test ./... -race -cover` has something true to run from
    commit one.

## Acceptance criteria
- `make help`, `make version`, `make info` print sensible output.
- `make` (full default pipeline) is green.
- `./build/mindhippo version` prints the git-derived version; `./build/mindhippo info`
  prints version, branch, commit, build time, and Go version; `--format=json` on `info`
  emits valid JSON.
- `CGO_ENABLED=0 make build` succeeds.
- CI is green on a fresh checkout: fmt-check, lint, race tests, build, govulncheck,
  CodeQL.
- Every `.go` file carries the Apache-2.0 SPDX header.
- `go list ./...` shows every planned package, each with a `doc.go` naming its stage.

## Constraints
- No maths, no HTTP server, no web assets in this stage — those are 10 and 50/60. The
  packages exist as documented placeholders only.
- No dependency beyond cobra.
- Do not commit; stage and report (see `CLAUDE.md`).

## Verify
```console
make                          # clean → fmt → lint → test → build, all green
./build/mindhippo version
./build/mindhippo info
./build/mindhippo info --format=json | jq .
CGO_ENABLED=0 make build      # static build works
go -C src list ./...          # every planned package present
```
