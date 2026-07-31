# docs

Written documentation for humans. (The per-stage *build plans* live in
[`../features/`](../features/), not here.)

| File | Added by | What it is |
|------|----------|------------|
| `ARCHITECTURE.md` | feature 10 | How the four layers fit together — tensor, nn, lifecycle, surfaces — and the reasoning behind the autograd design. Grows as stages land. |
| `USER_GUIDE.md` | feature 150 | The single Markdown source for the in-repo guide and the hosted `website/docs/`, covering every CLI command and the web console. |
| `images/` | feature 60 | Screenshots for the README and the guide, starting with the console classifying a hand-drawn digit. |

Package-level explanation lives in the code, in `doc.go` — a package's own
documentation should say what its mathematics *is*, not just what its code does.
Read `internal/tensor/doc.go` first; it carries the worked example that explains
the whole engine.
