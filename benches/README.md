# `combu-corpus` Pure-Rust Benchmark & Verification Harness

Standalone Pure-Rust benchmark suite (`benches/rust-bench/`, isolated from the `std`-only root workspace so root `Cargo.lock` stays at zero external crates).

All timings are measured **in-process via `std::time::Instant`** (median, min, max of N timed runs after 1 warm-up) with **zero Python or subprocess/import overhead**.

## Reproduction

```bash
# 1. Build the std-only combu-corpus CLI
cargo build --release

# 2. Build the Pure-Rust benchmark & verification binaries
cargo build --manifest-path benches/rust-bench/Cargo.toml --release

# 3. Run independent accuracy, brute-force parity & Jaccard sweep verification
#    (falls back to deterministic synthetic corpora if --en-src/--ja-src/--decontam-src are omitted)
./benches/rust-bench/target/release/verify_accuracy

# 4. Run full comparative benchmark suite (vs Polars Rust, MinHash-128 Rust, aho-corasick Rust)
./benches/rust-bench/target/release/bench_suite --en-docs 50000 --ja-docs 300000 --repeats 3

# 5. Re-render sharp-corner SVG dashboard directly from JSON
./benches/rust-bench/target/release/render_chart
```

To run against local corpora, pass `--en-src <path> --ja-src <path> --decontam-src <path>` or set `COMBU_BENCH_EN_SRC`, `COMBU_BENCH_JA_SRC`, and `COMBU_BENCH_DECONTAM`.

Outputs:
- `docs/results/benchmark_results.json`
- `docs/results/accuracy_results.json`
- `docs/assets/corpus_benchmark_suite.svg`
- Summary report: `docs/BENCHMARKS.md`
