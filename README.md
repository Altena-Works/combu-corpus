<h1 align="center">combu-corpus</h1>

<p align="center">
  <img alt="Version v0.1.0" src="https://img.shields.io/badge/version-v0.1.0-35505B?style=for-the-badge&labelColor=182D36">
  <img alt="Rust std-only" src="https://img.shields.io/badge/Rust-std--only-35505B?style=for-the-badge&labelColor=182D36&logo=rust&logoColor=white">
  <a href="LICENSE"><img alt="License Apache-2.0" src="https://img.shields.io/badge/License-Apache--2.0-35505B?style=for-the-badge&labelColor=182D36"></a>
  <a href="https://github.com/Altena-Works/combu-corpus/actions/workflows/ci.yml"><img alt="CI" src="https://img.shields.io/github/actions/workflow/status/Altena-Works/combu-corpus/ci.yml?branch=main&style=for-the-badge&labelColor=182D36&color=35505B&label=CI&logo=githubactions&logoColor=white"></a>
  <a href="docs/BENCHMARKS.md"><img alt="Docs Benchmarks" src="https://img.shields.io/badge/Docs-Benchmarks-35505B?style=for-the-badge&labelColor=182D36&logo=readthedocs&logoColor=white"></a>
  <a href="https://github.com/sponsors/4ltena"><img alt="Sponsor 4ltena" src="https://img.shields.io/badge/Sponsor-4ltena-35505B?style=for-the-badge&labelColor=182D36&logo=githubsponsors&logoColor=white"></a>
</p>

<p align="center">
  <strong>English</strong> · <a href="README.ja.md" lang="ja">日本語</a>
</p>

Zero-dependency (`std`-only) Pure-Rust raw text preprocessing, deduplication, benchmark decontamination, and weighted corpus mixing pipeline.

Reads local `.txt` / `.jsonl` corpora and emits standard UTF-8 JSONL splits (`train.jsonl`, `val.jsonl`) with a JSON manifest (`dataset_manifest.json`). Existing PyTorch training loops can consume the Pure-Rust CLI seamlessly via the thin adapter in [`wrappers/pytorch/`](wrappers/pytorch/README.md).

```text
raw .txt / .jsonl
  │
  ▼  combu-corpus clean   (normalize → clean → quality gate → decontam → SHA-256 + OPH-64 MinHash LSH → train/val split)
clean train.jsonl / val.jsonl + dataset_manifest.json
  │
  ▼  combu-corpus mix     (weighted multi-domain corpus mixing with deterministic seed)
mixed.jsonl + mix_manifest.json
  │
  ▼  [optional] wrappers/pytorch  (thin PyTorch IterableDataset / DataLoader adapter over combu-corpus CLI)
```

## Pure-Rust Benchmark Highlights

Measured **in-process in Pure Rust** (`std::time::Instant`, median of 3 runs after warm-up, **zero Python or subprocess overhead**) on Windows 11 x64 (Ryzen 9 9950X, 16C/32T) over real FineWeb-Edu EN (50k docs, 234.1 MiB) and Japanese Wikipedia (300k docs, 58.0 MiB). Full methodology, `1T` baselines, accuracy Jaccard curves, and trade-offs: **[`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)**.

![combu-corpus Pure-Rust Comparative Benchmark Suite](docs/assets/corpus_benchmark_suite.svg)

| Track (16T Pure Rust, In-Process) | `combu-corpus` | Rust Baseline | Notes |
|---|---:|---:|---|
| **EN FineWeb-Edu** (50k docs, 234.1 MiB) | **633.9 MiB/s** (full) · **884.2 MiB/s** (filter+exact) | 545.0 MiB/s (`Polars 0.46` eager filter+exact) | **`1.62×` faster** (filter+exact), faster even with full decontam + OPH-128 |
| **JA Wikipedia** (300k docs, 58.0 MiB) | **277.1 MiB/s** (full+AJIMEE) · **428.1 MiB/s** (filter+exact) | 211.8 MiB/s (`Polars 0.46` eager filter+exact) | **`2.02×` faster** (filter+exact), **`1.31×` faster** even with full AJIMEE decontam + OPH-128 |
| **Near-Dedup** (5k base + 1k ID-tracked dups) | **1,410.7 MiB/s** (**`998/1000` = 99.8%**) | 94.1 MiB/s (reference `MinHash-128` Rust, `996/1000`) | **`15.0×` faster at 16T** (`17.3×` faster at 1T) with **higher recall** (`99.8%` vs `99.6%`) |
| **Decontam** (10k EN docs vs 1k–10k patterns) | **3,945–4,224 MiB/s** (`hits=421`) | 2,773–2,852 MiB/s (`aho-corasick 1`, `hits=421`) | **`1.38×–1.52×` faster at 16T** (`1.83×–1.95×` at 1T); exact hit parity |
| **Binary Footprint** | **691 KiB** (`0` external crates) | 31,521 KiB (`200+` crates) | `std`-only single executable |

## Repository Layout

```text
combu-corpus/
├── .github/workflows/ci.yml           # Cross-platform Pure-Rust CI (fmt, clippy, unit + accuracy tests)
├── Cargo.toml                         # Root Rust workspace (std-only, zero external deps)
├── crates/
│   ├── combu-corpus/                  # Core library (normalize, clean, quality, dedup, decontam, split, io, sha256)
│   └── combu-corpus-cli/              # CLI binary: `combu-corpus` (clean, mix, decontam-check, inspect)
├── wrappers/
│   └── pytorch/                       # Thin PyTorch DataLoader / IterableDataset adapter calling the Rust binary
├── benches/
│   └── rust-bench/                    # Isolated Pure-Rust comparative benchmark, accuracy verifier & SVG renderer
└── docs/
    ├── BENCHMARKS.md                  # Full Pure-Rust comparative benchmark & accuracy report
    ├── assets/                        # Rendered sharp-corner SVG dashboard
    └── results/                       # Raw JSON benchmark & accuracy measurements
```

## Features

- **Zero external dependencies**: Pure Rust `std` only (`691 KiB` single binary, offline build, runtime SHA-NI hardware acceleration).
- **Deterministic multi-threading (`--threads N`)**: Overlapped reader + persistent worker pool (reusable scratch buffers, 1 MiB raw byte chunks) + background writer with **bit-exact SHA-256 parity** (`1T == 8T == 16T`).
- **CJK-variant-safe Unicode normalization (`--norm safe`)**: Folds fullwidth ASCII & halfwidth katakana (with dakuten/handakuten composition), strips control/zero-width/BOM characters, while **preserving true NFKC-decomposing CJK compatibility ideographs** (20-char audit sample in `U+F900..U+FA2B`).
- **Structural cleaning**: EN/JA web boilerplate removal, HTML tag/entity cleanup, Wikipedia markup & mega-parenthetical stripping (`--wiki-clean`), optional URL stripping & PII redaction (`--redact-pii`).
- **Domain-aware quality gates**: Built-in `auto`, `general-en`, `general-ja`, `short-ja`, and `code` profiles (automatic code/math symbol-ratio relaxation, rolling N-gram repetition ceiling, single-char run filter).
- **Exact + Full-Document Near Deduplication**: FIPS 180-4 SHA-256 exact dedup + **128-bin Densified One-Permutation MinHash (OPH-128)** with 8-band LSH over the full document (CJK 2-gram / ASCII 4-gram adaptive shingles; `99.8%` ID-tracked recall, `0.0%` distinct-base FP).
- **`O(L)` Cache-Resident Bloom + Rolling Rabin-Karp Benchmark Decontamination**: Indexes `.txt`, `.tsv`, `.jsonl`, and `.json` evaluation files into a 256 KiB L2-resident 2-hash Bloom pre-filter + exact rolling N-gram hash sets (**exact 0 FN / 0 FP parity** against independent brute-force & `aho-corasick` references).
- **Deterministic Split, Mixing & Leakage Audit**: Hash-based `train.jsonl` / `val.jsonl` separation, weighted multi-domain mixing (`combu-corpus mix`), and CI-ready zero-leakage auditing (`combu-corpus decontam-check`, exit code 3 on any hit).
- **Thin PyTorch Compatibility**: [`wrappers/pytorch/`](wrappers/pytorch/README.md) wraps the compiled Rust binary as a streaming `torch.utils.data.IterableDataset` so all heavy text cleaning/dedup/decontam stays in Pure Rust.

## Quick Start

```bash
cargo build --release
cargo test

# 1. Clean + deduplicate + decontaminate raw .txt / .jsonl (16 threads, deterministic)
./target/release/combu-corpus clean \
  --input raw_ja.txt \
  --out-dir clean_ja \
  --profile general-ja \
  --wiki-clean \
  --decontam eval/bench.json,eval/eval_items.jsonl \
  --decontam-ngram 13 \
  --val-ratio 0.01 \
  --threads 16

# 2. Verify 0.00% benchmark leakage on the emitted split (exit code 3 if any hit)
./target/release/combu-corpus decontam-check \
  --input clean_ja/train.jsonl \
  --decontam eval/bench.json,eval/eval_items.jsonl \
  --ngram 13

# 3. Mix domain shards with deterministic weights
./target/release/combu-corpus mix \
  --source en:0.40:clean_en/train.jsonl \
  --source ja:0.20:clean_ja/train.jsonl \
  --source code:0.25:clean_code/train.jsonl \
  --source math:0.15:clean_math/train.jsonl \
  --out mixed.jsonl \
  --manifest mix_manifest.json \
  --seed 42
```

See [README.ja.md](README.ja.md) for Japanese documentation and [docs/BENCHMARKS.md](docs/BENCHMARKS.md) for full benchmark results.
