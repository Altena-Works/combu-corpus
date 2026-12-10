# `combu-corpus` Benchmark Harness

Reproducible comparative benchmark harness comparing `combu-corpus` against public open-source projects: `Polars`, Hugging Face `datasets`, Hugging Face `datatrove`, and `datasketch` MinHash LSH.

## Reproduction

```bash
# 1. Build combu-corpus in release mode
cargo build --release

# 2. Create an isolated benchmark virtualenv (Python 3.12 via uv)
uv venv --python 3.12 benches/.venv
uv pip install --python benches/.venv/Scripts/python.exe \
  datatrove datasets polars datasketch xxhash psutil regex nltk orjson

# 3. Run all benchmark tracks (A: E2E EN+JA, B: Near-Dedup, C: Decontam Scaling, D: Cold Start)
#    Optional: pass --en-src / --ja-src / --decontam-src (or COMBU_BENCH_* env vars) to use local corpora;
#    otherwise deterministic synthetic EN/JA shards are generated automatically.
benches/.venv/Scripts/python.exe benches/run_benchmarks.py --en-docs 10000 --ja-docs 100000 --repeats 3

# 4. Run full accuracy & precision verification suite (normalization, OPH-64 F1, decontam TPR/FPR, 1T==16T determinism)
benches/.venv/Scripts/python.exe benches/verify_accuracy.py

# 5. Re-render sharp-corner CTOK-style SVG dashboard
benches/.venv/Scripts/python.exe benches/render_chart.py
```

Outputs are written to:
- `docs/results/benchmark_results.json`
- `docs/assets/corpus_benchmark_suite.svg`
- Summary report: `docs/BENCHMARKS.md`

Both `run_benchmarks.py` and `verify_accuracy.py` run completely standalone with deterministic synthetic data when no external corpus paths are supplied.
