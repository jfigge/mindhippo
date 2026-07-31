# Security Policy

## Scope and expectations

mindhippo is an **educational project**. It is not audited, and it is not
intended to run untrusted workloads or face the public internet. That said, it
binds a network port, parses binary model files, and decodes user-supplied
images — so it has a real, if small, attack surface, and reports about it are
welcome.

The threat model the project takes seriously:

| Surface | Concern |
|---|---|
| `.mh` model loading | A malformed or hostile file must error cleanly — never panic, never allocate unbounded memory. Every offset, length, and shape is validated against the actual file size before allocation, and the loader is fuzz-tested. |
| IDX dataset parsing | Same discipline: validate the declared dimensions against the real byte count before allocating. |
| Image decoding | Bounded dimensions, rejected before decode. An image header claiming 50 000 × 50 000 must not be decoded. |
| HTTP endpoints | Body size caps, read/write timeouts, panic recovery that returns 500 rather than killing the process. |

Deliberate design choices that are **not** vulnerabilities:

- **The server has no authentication.** It binds `127.0.0.1` by default and is
  meant for local use. Binding a non-loopback address prints a warning; doing so
  and exposing it is a deployment decision, not a defect.
- **A `.mh` file cannot execute code.** Architectures are selected by *name* from
  a fixed compile-time registry; no structure is ever constructed from file
  contents. This is intentional and worth preserving — a report that model
  loading *can* be made to execute something would be a serious finding.
- **mindhippo makes no outbound network calls** except an explicit
  `mindhippo dataset fetch`, which prints its URL and verifies a SHA-256 before
  use. There is no telemetry and no auto-update.

## Reporting a vulnerability

Please report privately through GitHub's **private vulnerability reporting** on
this repository (Security ▸ Report a vulnerability) rather than opening a public
issue.

Include what you did, what happened, and what you expected — a reproducer file or
request is ideal. You will get an acknowledgement within a few days. Given the
project's educational nature there is no formal SLA, but panics, unbounded
allocations, and anything that turns data into execution will be treated as
priority work.

## Supported versions

The most recent release, and `main`. There are no long-term support branches.
