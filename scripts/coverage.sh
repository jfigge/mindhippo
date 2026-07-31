#!/bin/sh
# Per-package test coverage for internal/, with the project's minimum enforced.
#
# Invoked by `make cover`. Reads a Go coverage profile and aggregates it by
# package, because `go test -cover` reports a per-package number but has no way
# to fail the build on one — and an unenforced coverage rule decays.
#
# Packages with no executable statements (the doc.go-only placeholders that hold
# a stage's seat until it is implemented) contribute no lines to the profile and
# are therefore exempt automatically, with no list to maintain.
#
# Usage: coverage.sh <profile> <minimum-percent>

set -eu

PROFILE="${1:?usage: coverage.sh <profile> <minimum-percent>}"
MIN="${2:?usage: coverage.sh <profile> <minimum-percent>}"

if [ ! -s "$PROFILE" ]; then
	echo "coverage: profile '$PROFILE' is missing or empty" >&2
	exit 1
fi

awk -v min="$MIN" '
# Profile lines are: <file>:<start>.<col>,<end>.<col> <statements> <count>
NR > 1 {
	split($1, parts, ":")
	file = parts[1]

	# Package is the file path minus its final element.
	slash = 0
	for (i = length(file); i > 0; i--) {
		if (substr(file, i, 1) == "/") { slash = i; break }
	}
	pkg = substr(file, 1, slash - 1)

	total[pkg] += $2
	if ($3 > 0) covered[pkg] += $2
}

END {
	failed = 0
	for (pkg in total) {
		if (total[pkg] == 0) continue
		pct = 100 * covered[pkg] / total[pkg]
		if (pct + 0.05 < min) { mark = "FAIL"; failed = 1 } else { mark = "ok  " }
		printf "%s  %6.1f%%  %s\n", mark, pct, pkg | "sort -k3"
	}
	close("sort -k3")

	if (failed) {
		printf "\ncoverage gate: every package under internal/ must reach %s%% (see CLAUDE.md)\n", min
		exit 1
	}
	printf "\ncoverage gate: all packages at or above %s%%\n", min
}
' "$PROFILE"
