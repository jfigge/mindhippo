# Changelog

One line per change, newest first: add it under Unreleased in the
commit that makes the change. `make release VERSION=x.y.z` turns Unreleased
into that version's section, and hippoherd.com shows every version from 1.0.0.

Mind Hippo has no release yet. When `make release` is wired (ROADMAP stage
150), it stamps this file with `sh scripts/changelog.sh release "$VERSION"`
before its "Release vX" commit, as the rest of the herd's do.

## Unreleased
