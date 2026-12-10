# `combu-corpus` Benchmark Harness

Reproducible comparative benchmark harness comparing `combu-corpus` against `Polars`, Hugging Face `datatrove`, Hugging Face `datasets`, `datasketch` MinHash LSH, and the in-house Mitsuse Python stdlib baseline.

## Reproduction

```bash
# 1. Build combu-corpus in release mode
cargo build --release

# 2. Create an isolated benchmark virtualenv (Python 3.12 via uv)
uv venv --python 3.12 benches/.venv
uv pip install --python benches/.venv/Scripts/python.exe \
  datatrove datasets polars datasketch xxhash psutil regex nltk orjson

# 3. Run all tracks (A: E2E EN+JA, B: Near-Dedup, C: Decontam Scaling, D: Cold Start)
benches/.venv/Scripts/python.exe benches/run_benchmarks.py --en-docs 10000 --ja-docs 100000 --repeats 3

# 4. Re-render SVG dashboard
benches/.venv/Scripts/python.exe benches/render_chart.py
```

Outputs are written to:
- `docs/results/benchmark_results.json`
- `docs/assets/corpus_benchmark_suite.svg`
- Summary report: `docs/BENCHMARKS.md`

If the local FineWeb-Edu / Japanese Wikipedia files are not present, `run_benchmarks.py` automatically generates deterministic synthetic EN/JA shards and benchmark items so every track runs out of the box.
