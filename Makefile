# mindhippo — authoritative command list.
# `make help` for a summary. Default target: clean → fmt → lint → test → build.
#
# The Go application source lives under ./src (the module root); everything else
# in the repo is project/support tooling. Go commands run with `-C $(SRC)`.

GO         ?= go
MODULE     := github.com/jfigge/mindhippo
BIN        := mindhippo
SRC        := src
PKG        := ./cmd/mindhippo
BUILD_DIR  := $(CURDIR)/build
DIST_DIR   := $(CURDIR)/dist
DATA_DIR   := $(CURDIR)/data
VERPKG     := $(MODULE)/internal/version

# Minimum per-package statement coverage for internal/, enforced by `make cover`
# and by CI. See CLAUDE.md — it is a gate, not an aspiration.
COVER_MIN    := 90
COVERPROFILE := $(BUILD_DIR)/coverage.out

# Make tools installed by `make install` (gofumpt, golangci-lint, govulncheck)
# discoverable even when the Go bin dir is not on the user's PATH.
GOBIN := $(shell $(GO) env GOBIN)
ifeq ($(strip $(GOBIN)),)
GOBIN := $(shell $(GO) env GOPATH)/bin
endif
export PATH := $(GOBIN):$(PATH)

# ---- version metadata (injected via -ldflags) ----
# VERSION defaults to the git description; override it for a release:
#   make release VERSION=1.2.3
# Each falls back cleanly in a repo with no commits and on a detached HEAD.
# (Note `symbolic-ref` rather than `rev-parse --abbrev-ref`: the latter prints
# "HEAD" on stdout *and* exits non-zero before the first commit, so the `||`
# fallback would append a second word and produce a malformed -X flag.)
VERSION    ?= $(strip $(shell git describe --tags --always --dirty 2>/dev/null || echo dev))
COMMIT     := $(strip $(shell git rev-parse --short HEAD 2>/dev/null || echo none))
BRANCH     := $(strip $(shell git symbolic-ref --short HEAD 2>/dev/null || git rev-parse --short HEAD 2>/dev/null || echo none))
BUILD_TIME := $(strip $(shell date -u +%Y-%m-%dT%H:%M:%SZ))
LDFLAGS    := -s -w \
	-X $(VERPKG).Version=$(VERSION) \
	-X $(VERPKG).Commit=$(COMMIT) \
	-X $(VERPKG).Branch=$(BRANCH) \
	-X $(VERPKG).BuildTime=$(BUILD_TIME)

# cgo is scoped per target rather than exported globally, because builds and
# race-detector tests want opposite settings.
#
# The shipped binary has no cgo: it must be one static file on every platform,
# and CGO_ENABLED=0 is what guarantees a dependency never quietly introduces
# one. The race detector, however, *requires* cgo on Linux — on macOS it links
# internally and works without, which is exactly why exporting CGO_ENABLED=0
# globally passed locally and failed in CI on every push.
#
# A race-instrumented test binary is not a shipped artifact, so there is no
# conflict: only the build targets need to be cgo-free.
BUILD_ENV := CGO_ENABLED=0
TEST_ENV  := CGO_ENABLED=1

# Optional env files (git-ignored). release.env holds signing creds; when it is
# absent, the sign-* targets degrade to unsigned no-ops.
-include dev.env
-include release.env

.DEFAULT_GOAL := all

.PHONY: all help version info install dev debug fmt fmt-check lint test cover e2e vuln \
	build build-mac build-linux build-win dist-mac dist-linux dist-win \
	sign-mac sign-win release dataset dataset-info train fuzz ui docs site clean

# ---- meta ----
all: clean fmt lint test build ## Full pipeline: clean → fmt → lint → test → build

help: ## List all targets
	@grep -hE '^[a-zA-Z0-9_.-]+:.*## ' $(MAKEFILE_LIST) \
		| sort \
		| awk 'BEGIN{FS=":.*## "}{printf "  \033[36m%-13s\033[0m %s\n", $$1, $$2}'

version: ## Print the version string
	@echo "$(VERSION)"

info: ## Print version + branch + commit + build time
	@echo "version:    $(VERSION)"
	@echo "branch:     $(BRANCH)"
	@echo "commit:     $(COMMIT)"
	@echo "build time: $(BUILD_TIME)"
	@echo "go:         $$($(GO) version)"

# ---- dev ----
install: ## Download deps and install dev tools (gofumpt, golangci-lint, govulncheck)
	$(GO) -C $(SRC) mod download
	$(GO) install mvdan.cc/gofumpt@latest
	$(GO) install github.com/golangci/golangci-lint/v2/cmd/golangci-lint@latest
	$(GO) install golang.org/x/vuln/cmd/govulncheck@latest

debug: ## Run the inference server from source (arrives in feature 50)
	$(GO) -C $(SRC) run $(PKG) serve

dev: debug ## Alias for debug

# ---- quality ----
fmt: ## Format code (gofumpt if available, else gofmt)
	@if command -v gofumpt >/dev/null 2>&1; then \
		gofumpt -w $(SRC) ; \
	else \
		echo "gofumpt not installed; using gofmt (run 'make install' for gofumpt)"; \
		$(GO) -C $(SRC) fmt ./... ; \
	fi

fmt-check: ## Fail if any file is unformatted
	@if command -v gofumpt >/dev/null 2>&1; then FMT=gofumpt; else FMT=gofmt; echo "gofumpt not installed; falling back to gofmt"; fi; \
	out=$$($$FMT -l $(SRC) 2>/dev/null); \
	if [ -n "$$out" ]; then echo "Unformatted files:"; echo "$$out"; exit 1; fi; \
	echo "formatting OK"

lint: ## Run golangci-lint (skipped with a warning if not installed)
	@if command -v golangci-lint >/dev/null 2>&1; then \
		cd $(SRC) && golangci-lint run ; \
	else \
		echo "golangci-lint not installed; skipping (run 'make install'). CI runs it for real."; \
	fi

test: ## Run unit tests with the race detector + coverage
	$(TEST_ENV) $(GO) -C $(SRC) test ./... -race -cover

cover: ## Per-package coverage for internal/ with the $(COVER_MIN)% gate enforced
	@mkdir -p $(BUILD_DIR)
	@$(GO) -C $(SRC) test ./internal/... -covermode=atomic -coverprofile=$(COVERPROFILE) >/dev/null
	@./scripts/coverage.sh $(COVERPROFILE) $(COVER_MIN)

e2e: ## Run the end-to-end integration suite (arrives in feature 50)
	$(TEST_ENV) $(GO) -C $(SRC) test -tags=e2e -race -count=1 ./e2e/...

vuln: ## Run govulncheck (skipped with a warning if not installed)
	@if command -v govulncheck >/dev/null 2>&1; then \
		cd $(SRC) && govulncheck ./... ; \
	else \
		echo "govulncheck not installed; skipping (run 'make install'). CI runs it for real."; \
	fi

# ---- build (host platform, unsigned, fast) ----
build: ## Build the binary for the host OS/arch → build/mindhippo
	$(BUILD_ENV) $(GO) -C $(SRC) build -trimpath -ldflags "$(LDFLAGS)" -o $(BUILD_DIR)/$(BIN) $(PKG)

build-mac: ## Build darwin amd64 + arm64
	$(BUILD_ENV) GOOS=darwin GOARCH=amd64 $(GO) -C $(SRC) build -trimpath -ldflags "$(LDFLAGS)" -o $(BUILD_DIR)/$(BIN)-darwin-amd64 $(PKG)
	$(BUILD_ENV) GOOS=darwin GOARCH=arm64 $(GO) -C $(SRC) build -trimpath -ldflags "$(LDFLAGS)" -o $(BUILD_DIR)/$(BIN)-darwin-arm64 $(PKG)

build-linux: ## Build linux amd64 + arm64
	$(BUILD_ENV) GOOS=linux GOARCH=amd64 $(GO) -C $(SRC) build -trimpath -ldflags "$(LDFLAGS)" -o $(BUILD_DIR)/$(BIN)-linux-amd64 $(PKG)
	$(BUILD_ENV) GOOS=linux GOARCH=arm64 $(GO) -C $(SRC) build -trimpath -ldflags "$(LDFLAGS)" -o $(BUILD_DIR)/$(BIN)-linux-arm64 $(PKG)

build-win: ## Build windows amd64 + arm64
	$(BUILD_ENV) GOOS=windows GOARCH=amd64 $(GO) -C $(SRC) build -trimpath -ldflags "$(LDFLAGS)" -o $(BUILD_DIR)/$(BIN)-windows-amd64.exe $(PKG)
	$(BUILD_ENV) GOOS=windows GOARCH=arm64 $(GO) -C $(SRC) build -trimpath -ldflags "$(LDFLAGS)" -o $(BUILD_DIR)/$(BIN)-windows-arm64.exe $(PKG)

# ---- dist (archives) ----
dist-mac: build-mac ## Archive darwin builds into dist/
	@mkdir -p $(DIST_DIR)
	@cd $(BUILD_DIR) && for a in $(BIN)-darwin-amd64 $(BIN)-darwin-arm64; do tar -czf $(DIST_DIR)/$$a.tar.gz $$a; done
	@echo "wrote dist/*.tar.gz"

dist-linux: build-linux ## Archive linux builds into dist/
	@mkdir -p $(DIST_DIR)
	@cd $(BUILD_DIR) && for a in $(BIN)-linux-amd64 $(BIN)-linux-arm64; do tar -czf $(DIST_DIR)/$$a.tar.gz $$a; done
	@echo "wrote dist/*.tar.gz"

dist-win: build-win ## Archive windows builds into dist/
	@mkdir -p $(DIST_DIR)
	@cd $(BUILD_DIR) && for a in $(BIN)-windows-amd64.exe $(BIN)-windows-arm64.exe; do zip -q $(DIST_DIR)/$${a%.exe}.zip $$a; done
	@echo "wrote dist/*.zip"

# ---- signing (reads release.env; no-op when creds absent) ----
sign-mac: ## codesign + notarize macOS artifacts (no-op if creds absent)
	@if [ -z "$(MACOS_SIGN_IDENTITY)" ]; then \
		echo "sign-mac: no signing identity (release.env absent); skipping (unsigned)"; \
	else \
		echo "sign-mac: would codesign+notarize with '$(MACOS_SIGN_IDENTITY)' (release pipeline)"; \
	fi

sign-win: ## Authenticode-sign Windows artifacts (no-op if creds absent)
	@if [ -z "$(WINDOWS_CERT_FILE)" ]; then \
		echo "sign-win: no signing cert (release.env absent); skipping (unsigned)"; \
	else \
		echo "sign-win: would Authenticode-sign with '$(WINDOWS_CERT_FILE)' (release pipeline)"; \
	fi

# ---- release ----
release: ## Cut a release: make release VERSION=1.2.3 (arrives with the website stage)
	@echo "release: not wired yet — see features/ROADMAP.md stage 150"
	@exit 1

# ---- machine learning ----
dataset: ## Fetch MNIST into data/ (verifies SHA-256; the only network call)
	$(GO) -C $(SRC) run $(PKG) dataset fetch --dir $(DATA_DIR)

dataset-info: ## Describe the fetched dataset (make dataset-info SHOW=3 to draw examples)
	$(GO) -C $(SRC) run $(PKG) dataset info --dir $(DATA_DIR) --show $(or $(SHOW),0)

train: build ## Train the digit classifier on MNIST → build/digits.mh
	@mkdir -p $(BUILD_DIR)
	$(BUILD_DIR)/$(BIN) train $(or $(ARCH),mlp) --data $(DATA_DIR) \
		--seed $(or $(SEED),42) --out $(BUILD_DIR)/digits.mh

fuzz: ## Fuzz the model-file loader, the only parser of untrusted input
	$(GO) -C $(SRC) test ./internal/model/ -run FuzzLoad -fuzz FuzzLoad -fuzztime $(or $(FUZZTIME),30s)

ui: ## Verify the embedded console assets and run the browser-side unit tests
	$(GO) -C $(SRC) test ./web/ -count=1
	@command -v node >/dev/null 2>&1 \
		&& (cd $(SRC)/web/scripts && node --test) \
		|| echo "node not installed; skipping the browser-side unit tests. CI runs them."

# ---- docs & site ----
docs: ## Build the user guide (arrives in feature 150)
	@echo "docs: not wired yet — arrives with feature 150"

site: ## Build the website (arrives in feature 150)
	@echo "site: not wired yet — arrives with feature 150"

# ---- housekeeping ----
clean: ## Remove build/ and dist/
	@rm -rf $(BUILD_DIR) $(DIST_DIR)
	@echo "cleaned"
