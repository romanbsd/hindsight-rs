# Rust Engineering Guidelines

Build correct, secure, efficient, idiomatic Rust that is easy to understand, test, and change. Prefer simplicity over cleverness. Treat these as defaults; honor stricter repository requirements and document justified exceptions.

## 1. Workflow

- Read existing code, manifests, CI, tests, and local instructions before editing.
- Make the smallest coherent change; preserve behavior and public API compatibility unless explicitly changing them. Avoid unrelated refactors, churn, and new dependencies.
- Fix root causes, not symptoms. Add regression tests for bugs. Do not leave placeholders, silently skip failures, or claim unverified results.
- The Python server in `hindsight/` is the reference implementation. Match its behavior unless `docs/19-deviations.md` lists the difference. Any change that makes Rust behave differently from the reference (removed feature, changed default, different API/DB/config/LLM-visible behavior, deliberately skipped edge case a user could notice) must add or update a row in `docs/19-deviations.md` in the same change, and cite the row id (`D-NNN`) in the spec, code comment, or test that implements it. An unlisted difference is a bug.
- Use the Rust 1.100.1 default pinned in `rust-toolchain.toml`. The workspace supports Rust 1.100 patch releases. Follow the project's edition, target platforms, and feature policy.

## 2. Design and idioms

- Follow Rust API conventions and rustfmt. Use descriptive names, cohesive modules, small focused functions, and explicit interfaces. Keep visibility and public API surface minimal.
- Make invalid states unrepresentable: use enums, newtypes, validated constructors, and exhaustive matching. Prefer domain types to primitive flags, magic values, or loosely typed maps.
- Prefer composition and concrete types; introduce traits, generics, macros, or dynamic dispatch only when they provide clear value. Avoid speculative abstractions and unnecessary dependencies between layers.
- Separate business logic from I/O and external services; inject dependencies at meaningful boundaries for testability. Avoid mutable global state.
- Use ownership deliberately: borrow when ownership is unnecessary, accept slices and string slices where appropriate, and take ownership when storing or consuming data. Let lifetimes be inferred where possible. Avoid gratuitous cloning, heap allocation, shared ownership, and interior mutability.
- Prefer idiomatic iterators, pattern matching, and standard library facilities. Choose a straightforward loop when it is clearer.

## 3. Correctness, safety, and errors

- Default to safe Rust. Introduce unsafe only when necessary, minimize its scope, document safety invariants and obligations at each boundary, and test them with appropriate tooling (e.g., Miri). Prefer a safe public interface.
- Return `Result` for recoverable failures and `Option` for absence. Use `?` and meaningful typed errors at library boundaries; add actionable context at application boundaries. Preserve error sources. Do not swallow errors.
- Avoid unwrap, expect, unchecked indexing, and panic on fallible production paths or external input. Panics are for genuine invariant violations; document why an invariant holds. Assertions and unwrap are acceptable in tests.
- Validate untrusted input at boundaries; handle empty, malformed, oversized, and adversarial data. Set resource limits. Handle integer overflow, narrowing casts, UTF-8, paths, and time arithmetic explicitly where relevant.
- Use RAII/Drop and scoped ownership for cleanup; handle partial failures and cancellation. Do not rely on Drop for required fallible cleanup or async shutdown.

## 4. Performance and concurrency

- Choose appropriate algorithms and data structures first. Avoid unnecessary allocation, cloning, copying, serialization, and repeated work. Preallocate when sizes are known and stream large inputs.
- Profile realistic release builds before micro-optimizing; benchmark performance-sensitive changes and verify latency, throughput, memory, or allocations as appropriate. Do not trade safety or readability for unmeasured gains.
- Use concurrency only where justified. Bound queues, workers, retries, and in-flight requests; provide backpressure, timeouts, cancellation, and graceful shutdown.
- In async code, never block executor threads with synchronous I/O or heavy computation; use appropriate blocking workers. Avoid holding locks across await unless deliberately required and safe. Keep critical sections short.
- Prefer ownership and message passing to shared mutable state when practical. Ensure tasks have clear lifetimes and errors are observed; avoid unbounded spawning, deadlocks, and unintentional detached tasks.

## 5. Security and dependencies

- Never hardcode or log secrets or sensitive data. Use least privilege, validated configuration, secure defaults, and established cryptographic libraries. Do not invent cryptography.
- Treat external I/O as fallible. Use bounded retries with backoff/jitter only for transient, retry-safe operations. Make side effects explicit and preserve data integrity.
- Prefer std and existing dependencies. Justify new crates; assess maintenance, security, licensing, transitive cost, and MSRV. Enable only needed features; avoid unnecessary default features.
- Follow repository lockfile policy; default to committing `Cargo.lock` for reproducible builds. Keep dependency changes intentional. Audit dependencies and licenses in CI (e.g., cargo-audit, cargo-deny).

## 6. Tests and documentation

- Test observable behavior, not implementation details: unit tests for logic, integration tests for contracts, and end-to-end tests for critical flows. Cover errors, edge cases, and regressions; keep tests deterministic and isolated.
- Use property-based tests, fuzzing, concurrency testing, or Miri when risk warrants, especially for parsers, unsafe code, and synchronization primitives.
- Document public APIs with rustdoc: purpose, contracts, examples, errors, panics, and safety requirements where applicable. Comments explain why, constraints, and non-obvious decisions, not what obvious code does.
- Use structured, contextual logging/metrics where appropriate. Libraries should not initialize global loggers or dictate application policy.

## 7. Quality gates

Before completion, run the repository's prescribed checks. Baseline for a typical Cargo workspace:

```sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo test --workspace
cargo test --workspace --all-features
RUSTDOCFLAGS='-D warnings' cargo doc --workspace --no-deps
```

- Use the supported feature/target matrix instead of --all-features when features are incompatible; also test default and minimal configurations where applicable. Verify MSRV and cross-platform targets in CI as promised.
- Keep compilation and Clippy warning-free. Never broadly suppress lints or weaken tests to make checks pass; narrow exceptions require justification.
- Coverage: run `make coverage` (needs `cargo-llvm-cov`; all features, whole workspace) for any change to logic. It prints a per-file summary and writes `target/llvm-cov/html/index.html`. Check the changed files: every new or changed branch, error path, and edge case should be exercised by a test; uncovered lines need either a test or a stated reason in the change description (e.g. needs a live provider, covered by system tests). Do not add tests that only execute code without asserting behavior to raise the number. Report the coverage of the changed files when completing the task.
- Run relevant security checks, benchmarks, and specialized tests for the change. Report exact checks run, failures, and any remaining verification gaps.
