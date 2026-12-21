# Builds the Rust server binaries and the web UI (hindsight-control-plane, used unmodified
# from the pinned reference submodule; see docs/11-http-api.md).
#
#   make            # both
#   make agent      # target/$(PROFILE)/hindsight-{api,worker,admin,mcp-local}
#   make ui         # hindsight/hindsight-control-plane/standalone (run: node standalone/server.js)
#   make PROFILE=dev agent
#   make test       # Rust tests (default + all features) and the UI's vitest suite
#   make coverage   # Rust coverage (cargo-llvm-cov): summary + target/llvm-cov/html/index.html
#   make test-live / coverage-live  # disposable PostgreSQL 18 and text2date weights
#   make systest    # release binaries and pinned Python acceptance stories

CARGO   ?= cargo
NPM     ?= npm
PROFILE ?= release

# Read reviewed skip names from ignored-test reasons; fail on inventory drift.
LIVE_TEST_ARGS = --ignored --test-threads=1

REF := hindsight
UI  := $(REF)/hindsight-control-plane

.PHONY: all agent ui test test-agent test-ui test-live systest coverage coverage-live coverage-report clean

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

test-live:
	@skips=$$(python3 scripts/live_test_args.py) && \
	  $(CARGO) test --locked --workspace --all-features -- $(LIVE_TEST_ARGS) $$skips

systest:
	$(CARGO) build --locked --release --package hindsight --bins
	python3 scripts/systest.py

# Rust only. The unmodified reference UI has its own coverage. Serial execution
# keeps process-wide runtime metric assertions independent of other tests.
coverage:
	$(CARGO) llvm-cov --locked --workspace --all-features --html -- --test-threads=1
	$(CARGO) llvm-cov report --summary-only

coverage-live:
	$(CARGO) llvm-cov clean --workspace --locked
	$(CARGO) llvm-cov --locked --workspace --all-features --no-report -- --test-threads=1
	@skips=$$(python3 scripts/live_test_args.py) && \
	  $(CARGO) llvm-cov --locked --workspace --all-features --no-report -- $(LIVE_TEST_ARGS) $$skips
	$(MAKE) coverage-report

coverage-report:
	$(CARGO) llvm-cov report --html
	$(CARGO) llvm-cov report --summary-only

clean:
	$(CARGO) clean
	rm -rf $(UI)/.next $(UI)/standalone
