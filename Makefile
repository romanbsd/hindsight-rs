# Builds the Rust server binaries and the web UI (hindsight-control-plane, used unmodified
# from the pinned reference submodule; see docs/11-http-api.md).
#
#   make            # both
#   make agent      # target/$(PROFILE)/hindsight-{api,worker,admin}
#   make ui         # hindsight/hindsight-control-plane/standalone (run: node standalone/server.js)
#   make PROFILE=dev agent
#   make test       # Rust tests (default + all features) and the UI's vitest suite
#   make coverage   # Rust coverage (cargo-llvm-cov): summary + target/llvm-cov/html/index.html

CARGO   ?= cargo
NPM     ?= npm
PROFILE ?= release

REF := hindsight
UI  := $(REF)/hindsight-control-plane

.PHONY: all agent ui test test-agent test-ui coverage clean

all: agent ui

agent:
	$(CARGO) build --locked --profile $(PROFILE) --package hindsight --bins

$(REF)/package.json:
	git submodule update --init $(REF)

# npm workspaces live at the submodule root: the UI build first builds the TS client
# (hindsight-clients/typescript) it depends on.
$(REF)/node_modules/.package-lock.json: $(REF)/package-lock.json | $(REF)/package.json
	cd $(REF) && $(NPM) ci

ui: $(REF)/node_modules/.package-lock.json
	cd $(REF) && $(NPM) run build -w @vectorize-io/hindsight-control-plane

test: test-agent test-ui

test-agent:
	$(CARGO) test --locked --workspace
	$(CARGO) test --locked --workspace --all-features

test-ui: $(REF)/node_modules/.package-lock.json
	cd $(REF) && $(NPM) test -w @vectorize-io/hindsight-control-plane

# ponytail: Rust only. The UI is unmodified reference code; its coverage isn't ours to track.
coverage:
	$(CARGO) llvm-cov --locked --workspace --all-features --no-report
	$(CARGO) llvm-cov report --html
	$(CARGO) llvm-cov report --summary-only

clean:
	$(CARGO) clean
	rm -rf $(UI)/.next $(UI)/standalone
