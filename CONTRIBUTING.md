# Contributing to mindhippo

Thanks for your interest. mindhippo is an educational build — a machine-learning
runtime written from scratch in pure Go so that every step from a pixel to a
prediction can be read, stepped through, and understood. Contributions that keep
it that way are very welcome.

## The one rule that shapes everything

**The mathematics is first-party and standard-library only.** No PyTorch, no
TensorFlow, no gonum, no BLAS binding, no cgo, and no hosted language model at
runtime. If a change would introduce a numerical dependency, it is the wrong
change for this project — the dependency is the thing the project exists to not
have.

Third-party packages are acceptable for plumbing outside the maths (today that
is `spf13/cobra`, and nothing else). Any addition needs an entry in
[`NOTICE`](NOTICE) and a line in `features/master-feature.md` §2.1.

## Before you open a pull request

```console
make          # clean → fmt → lint → test → build — must be green
make cover    # ≥90% per package under internal/ — a gate, not a target
make vuln     # govulncheck
```

`fmt`, `lint`, and `test` are the completion gate for **every** change, including
one-line ones. A change that has not been formatted, linted, and tested is not
finished.

Plus, where they apply:

- **New differentiable operation?** It needs a **numerical gradient check** —
  analytic gradient compared against a central finite difference. A wrong
  gradient does not crash; it silently learns nothing, and gradcheck is the only
  reliable way to catch it. An op without a gradcheck test is an incomplete op.
- **New or changed HTTP endpoint?** Update `src/web/swagger/openapi.yaml` **in
  the same change**. The spec is part of the API, not documentation of it.
- **Anything with randomness?** It draws from an explicitly passed `*rand.Rand`,
  never the global source, and the result must be reproducible from a seed.
- **File getting long?** Split it. One file holds one coherent concern; past ~300
  lines that is rarely still true, and past 500 it is not. There is no `util.go`,
  `helpers.go`, or `common.go` here — a helper with no obvious home means a
  concept has not been named yet.
- **New Go file?** It carries the SPDX header:

  ```go
  // Copyright (c) the mindhippo authors
  // SPDX-License-Identifier: Apache-2.0
  ```

## Working from the feature plans

Work is organised as numbered stages under [`features/`](features/), implemented
in order, one at a time. [`features/master-feature.md`](features/master-feature.md)
settles the architecture and the conventions no stage may contradict;
[`features/ROADMAP.md`](features/ROADMAP.md) is the index.

If you are picking up a stage, read its plan file first — the design decisions in
it are settled, and the acceptance criteria are the definition of done. When a
stage lands, its plan moves to `features/done/`.

## Commits: DCO sign-off

Every commit must be signed off under the
[Developer Certificate of Origin](DCO):

```console
git commit -s -m "your message"
```

This appends a `Signed-off-by:` line certifying you have the right to submit the
work under the project's licence. Commits without it will be asked to amend.

Work on feature branches and open pull requests against `main`.

## Style

- Formatting is `gofumpt`; linting is `golangci-lint`. `make fmt` before you push.
- **Package docs explain the mathematics, not just the code.** This repository is
  a teaching artefact. A `doc.go` that says what a package does without saying
  what it *is* has done half the job.
- Comments state derivatives in maths before the code states them in Go.
- Clarity beats speed everywhere except the stage that is explicitly about speed
  (feature 140), and even there the naive implementation stays in the repo as the
  reference the fast path is tested against.

## Licence

By contributing, you agree that your contributions are licensed under the
Apache License 2.0, as in [LICENSE](LICENSE).
