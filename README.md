# `combu-corpus`

Zero-dependency (`std`-only) Pure-Rust raw text preprocessing, deduplication, benchmark decontamination, and curriculum mixing pipeline for the **Combu / DeltaStream / Taimatsu** LLM stack.

Sits directly between raw `.txt` / `.jsonl` corpora and [`combu-tokenizer`](../combu-tokenizer) (`ctok train` / `pack_corpus_ctok`) or [`taimatsu`](../../taimatsu) (`taimatsu tokenize`).

```text
raw .txt / .jsonl
  │
  ▼  combu-corpus clean   (normalize → clean → quality gate → decontam → SHA-256 + SimHash dedup → train/val split)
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

| Benchmark | `combu-corpus` (16T) | `combu-corpus` (1T) | `Polars 2.2` (16T) | `HF datasets 5.2` (1P) | `HF datatrove 0.10` (1W) | Python stdlib (1T) |
|---|---:|---:|---:|---:|---:|---:|
| **EN FineWeb-Edu** (filter + exact) | **114.3 MiB/s** (`84 MiB` RSS) | 28.9 MiB/s (`17 MiB` RSS) | 99.5 MiB/s (`292 MiB` RSS) | 21.0 MiB/s (`239 MiB` RSS) | 1.93 MiB/s* | — |
| **EN FineWeb-Edu** (full: +decontam +SimHash) | **86.3 MiB/s** (`93 MiB` RSS) | 16.7 MiB/s (`22 MiB` RSS) | — | — | — | 1.90 MiB/s (`45 MiB` RSS) |
| **JA Wikipedia** (filter + exact) | **95.9 MiB/s** (`483k doc/s`) | 33.2 MiB/s (`15 MiB` RSS) | 50.6 MiB/s (`188 MiB` RSS) | 9.3 MiB/s (`162 MiB` RSS) | 8.08 MiB/s* | — |
| **JA Wikipedia** (full: +AJIMEE +SimHash) | **63.6 MiB/s** (`320k doc/s`) | 17.7 MiB/s (`29 MiB` RSS) | — | — | — | 1.59 MiB/s (`42 MiB` RSS) |
| **Near-Dedup** (5k + 1k dups vs `datasketch`) | **69.6 MiB/s** (`952/1000`) | 13.5 MiB/s (`952/1000`) | — | — | — | `datasketch`: 0.58 MiB/s (`910/1000`) |
| **Cold start / Binary** | **4.83 ms** (`480 KiB`) | **4.83 ms** (`480 KiB`) | 356 ms | 1,065 ms | 604 ms | 54 ms |

> \* `datatrove` runs Gopher/C4 filters only (no dedup/decontam) and drops 99.998% of unsegmented JA without SpaCy/Sudachi. See [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) for full details.

## Repository Layout

```text
combu-corpus/
├── Cargo.toml                         # Rust workspace (std-only, zero external deps)
├── crates/
│   ├── combu-corpus/                  # Core library (normalize, clean, quality, dedup, decontam, split, io, sha256)
│   └── combu-corpus-cli/              # CLI binary: `combu-corpus` (clean, mix, decontam-check, inspect)
├── benches/                           # Comparative benchmark harness & SVG renderer
└── docs/
    ├── BENCHMARKS.md                  # Full comparative benchmark report
    ├── assets/                        # Rendered SVG dashboard
    └── results/                       # Raw JSON benchmark measurements
```

## Features

- **Zero external dependencies**: Pure Rust `std` only (`480 KiB` binary, offline build).
- **Deterministic multi-threading (`--threads N`)**: Parallel batch normalization, cleaning, quality gating, rolling Rabin-Karp decontamination, and SHA-256/SimHash fingerprinting with **byte-identical output** at any thread count.
- **Combu-Glyph–safe Unicode normalization (`--norm safe`)**: Folds fullwidth ASCII & halfwidth katakana (with dakuten/handakuten composition), strips control/zero-width/BOM characters, while **preserving CJK variant kanji (`﨑`, `髙`, etc.)** for `Combu-Glyph`.
- **Structural cleaning**: EN/JA web boilerplate removal, HTML tag/entity cleanup, Wikipedia markup & mega-parenthetical stripping (`--wiki-clean`), optional URL stripping & PII redaction (`--redact-pii`).
- **Domain-aware quality gates**: Built-in `auto`, `general-en`, `general-ja`, `combu-ime-ja`, and `code` profiles (automatic code/math symbol-ratio relaxation, N-gram repetition ceiling, single-char run filter).
- **Exact + Near Deduplication**: FIPS 180-4 SHA-256 exact dedup + 64-bit SimHash with 4-band × 16-bit pigeonhole LSH (exact Hamming distance `<= 3`, 0 false negatives).
- **`O(L)` Rolling Rabin-Karp Benchmark Decontamination**: Indexes `.txt`, `.tsv` (IME suites), `.jsonl`, and AJIMEE-Bench `.json` evaluation files into normalized exact + rolling N-gram hash sets (`+4.1%` time across a `100×` increase in benchmark items).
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
