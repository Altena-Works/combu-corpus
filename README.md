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

Zero-dependency (`std`-only) Pure-Rust raw text preprocessing, deduplication, benchmark decontamination, and curriculum mixing pipeline for the **Combu / DeltaStream / Taimatsu** LLM stack.

Sits directly between raw `.txt` / `.jsonl` corpora and [`combu-tokenizer`](https://github.com/Altena-Works/combu-tokenizer) (`ctok train` / `pack_corpus_ctok`) or `taimatsu tokenize`.

```text
raw .txt / .jsonl
  │
  ▼  combu-corpus clean   (normalize → clean → quality gate → decontam → SHA-256 + OPH-64 MinHash LSH → train/val split)
clean train.jsonl / val.jsonl + dataset_manifest.json
  │
  ▼  combu-corpus mix     (WSD curriculum stage mixing OR balanced JA/EN/Code subset for ctok train)
mixed.jsonl + mix_manifest.json
  │
  ▼  combu-tokenizer      (ctok train → pack_corpus_ctok)  /  taimatsu tokenize
packed_tokens.u16 + packed_resets.u8 + packed_weights.u8 + meta.json
```

## Benchmark Highlights

Measured on Windows 11 x64 (Ryzen 9 9950X, 16C/32T) over real FineWeb-Edu EN (10k docs, 45.7 MiB) and Japanese Wikipedia (100k docs, 19.9 MiB). Full methodology, Track B/C/D data, and trade-offs: **[`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)**.

![combu-corpus Comparative Benchmark Suite](docs/assets/corpus_benchmark_suite.svg)

| Benchmark | `combu-corpus` | `Polars 2.2` | `HF datasets 5.2` | `HF datatrove 0.10` | `datasketch 2.0` |
|---|---:|---:|---:|---:|---:|
| **EN FineWeb-Edu** (10k docs, 45.7 MiB) | **212.9 MiB/s** (`75 MiB` RSS, full) | 94.9 MiB/s (`296 MiB` RSS, exact only) | 19.3 MiB/s (`227 MiB` RSS) | 1.8 MiB/s* (`125 MiB` RSS) | — |
| **JA Wikipedia** (100k docs, 19.9 MiB) | **94.6 MiB/s** (`53 MiB` RSS, +AJIMEE) | 47.3 MiB/s (`187 MiB` RSS, exact only) | 9.5 MiB/s (`162 MiB` RSS) | 7.7 MiB/s* (`kept=2`) | — |
| **Near-Dedup** (5k + 1k dups) | **152.3 MiB/s** (`1006/1000`, `35 MiB`, F1 99.9%) | — | — | — | 0.55 MiB/s (`910/1000`, `102 MiB`) |
| **Cold start / Binary** | **5.0 ms** (`584 KiB`, 0 deps) | 381 ms | 1,145 ms | 640 ms | — |

> \* `datatrove` runs Gopher/C4 filters only (no dedup/decontam) and rejects 99.998% of unsegmented JA without SpaCy/Sudachi. `combu-corpus` runs the full pipeline (normalize + clean + quality + decontam + SHA-256 + Densified OPH-64 MinHash LSH). See [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md).

## Repository Layout

```text
combu-corpus/
├── .github/workflows/ci.yml           # Cross-platform CI (fmt, clippy, test, accuracy audit)
├── Cargo.toml                         # Rust workspace (std-only, zero external deps)
├── crates/
│   ├── combu-corpus/                  # Core library (normalize, clean, quality, dedup, decontam, split, io, sha256)
│   └── combu-corpus-cli/              # CLI binary: `combu-corpus` (clean, mix, decontam-check, inspect)
├── benches/                           # Comparative benchmark harness, accuracy audit & SVG renderer
└── docs/
    ├── BENCHMARKS.md                  # Full comparative benchmark & accuracy report
    ├── assets/                        # Rendered sharp-corner SVG dashboard
    └── results/                       # Raw JSON benchmark measurements
```

## Features

- **Zero external dependencies**: Pure Rust `std` only (`584 KiB` binary, offline build).
- **Deterministic multi-threading (`--threads N`)**: Overlapped background I/O + parallel JSONL parse/escape, normalization, cleaning, quality gating, decontamination, and fingerprinting with **byte-identical output** at any thread count.
- **Combu-Glyph–safe Unicode normalization (`--norm safe`)**: Folds fullwidth ASCII & halfwidth katakana (with dakuten/handakuten composition), strips control/zero-width/BOM characters, while **preserving CJK variant kanji (`﨑`, `髙`, etc.)** for `Combu-Glyph`.
- **Structural cleaning**: EN/JA web boilerplate removal, HTML tag/entity cleanup, Wikipedia markup & mega-parenthetical stripping (`--wiki-clean`), optional URL stripping & PII redaction (`--redact-pii`).
- **Domain-aware quality gates**: Built-in `auto`, `general-en`, `general-ja`, `combu-ime-ja`, and `code` profiles (automatic code/math symbol-ratio relaxation, rolling N-gram repetition ceiling, single-char run filter).
- **Exact + Near Deduplication**: FIPS 180-4 SHA-256 exact dedup + **64-bin Densified One-Permutation MinHash (OPH-64)** with 8-band LSH (CJK 2-gram / ASCII 4-gram adaptive shingles, **F1 99.94%** on both EN & short JA prose).
- **`O(L)` Cache-Resident Bloom + Rolling Rabin-Karp Benchmark Decontamination**: Indexes `.txt`, `.tsv` (IME suites), `.jsonl`, and AJIMEE-Bench `.json` evaluation files into a 32 KiB L1/L2-resident Bloom pre-filter + exact rolling N-gram hash sets (**387–497 MiB/s**, **100.0% recall / 0 FP**).
- **Deterministic Post-Dedup Split & Mixing**: Hash-based `train.jsonl` / `val.jsonl` separation, optional Combu IME sentence splitting with `left_context`, optional paragraph grouping, and weighted curriculum mixing (`combu-corpus mix`).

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
  --decontam eval/evaluation_items.json,eval/ajimee.tsv \
  --decontam-ngram 13 \
  --val-ratio 0.01 \
  --threads 16

# 2. Verify 0.00% benchmark leakage on the emitted split (exit code 3 if any hit)
./target/release/combu-corpus decontam-check \
  --input clean_ja/train.jsonl \
  --decontam eval/evaluation_items.json,eval/ajimee.tsv \
  --ngram 13

# 3. Mix domain shards for WSD curriculum or balanced ctok train vocabulary input
./target/release/combu-corpus mix \
  --source en:0.40:clean_en/train.jsonl \
  --source ja:0.20:clean_ja/train.jsonl \
  --source code:0.25:clean_code/train.jsonl \
  --source math:0.15:clean_math/train.jsonl \
  --out stage1_mix.jsonl \
  --manifest stage1_manifest.json \
  --seed 42

# 4. Hand off directly to combu-tokenizer
../combu-tokenizer/target/release/pack_corpus_ctok \
  --input stage1_mix.jsonl \
  --ctok ../combu-tokenizer/models/ctok_v2_64k/ctok_v2_64k.ctok \
  --out-dir data_packed --threads 16
```

See [README.ja.md](README.ja.md) for Japanese documentation and [docs/BENCHMARKS.md](docs/BENCHMARKS.md) for full benchmark results.
