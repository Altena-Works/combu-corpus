# `combu-corpus` Pure-Rust Comparative Benchmarks

This document reports **in-process, Pure-Rust** head-to-head measurements comparing **`combu-corpus`** (`std`-only, `691 KiB` static binary, 0 external crates) against native Rust libraries (`polars 0.46`, `aho-corasick 1`, and a native Rust `MinHash-128` LSH baseline) with **zero Python runtime or subprocess startup overhead**.

![combu-corpus Pure-Rust Comparative Benchmark Suite](assets/corpus_benchmark_suite.svg)

Raw data: [`results/benchmark_results.json`](results/benchmark_results.json) · Accuracy data: [`results/accuracy_results.json`](results/accuracy_results.json) · Pure-Rust harness: [`benches/rust-bench/`](../benches/rust-bench/)

---

## 1. Setup & Methodology

- **Machine**: Windows 11 x64 (`x86_64`, 32 logical cores / AMD Ryzen 9 9950X 16C/32T).
- **Timing method**: In-process `std::time::Instant::now()` — **median (min..max) of 3 timed runs** after 1 warm-up run. No subprocess spawn, no interpreter startup, no Python library import overhead.
- **Corpora** (not redistributed; `bench_suite` and `verify_accuracy` automatically generate deterministic synthetic corpora when local files are absent):
  - **EN (`Track A1`)**: First 50,000 documents from FineWeb-Edu (**234.14 MiB** UTF-8 JSONL).
  - **JA (`Track A2`)**: First 300,000 documents from Japanese Wikipedia (**57.97 MiB** UTF-8 JSONL).
  - **Decontamination index**: Real `AJIMEE-Bench v2` (`evaluation_items.json`) in Track A; 100 / 1,000 / 10,000 canonical 13-char patterns (including 25 real corpus substrings for non-trivial parity) in Track C.
  - **Near-dedup ground truth (`Track B`)**: 5,000 unique FineWeb-Edu documents (`400..4,000` bytes) + 500 exact duplicates + 500 ID-tracked word-substitution near-duplicates (~5% word replacement, Jaccard ~0.90).
- **Pure-Rust Baselines** (`benches/rust-bench/Cargo.toml`, isolated from root workspace):
  - **Polars Rust (`polars 0.46`)**: `JsonLineReader` → eager lazy-filter (`len_chars` + boilerplate regex) → `unique_stable(subset=["text"])` → `JsonWriter` (filter + exact unique only; eager in-RAM DataFrame; no near-dedup or N-gram decontamination).
  - **Classic MinHash-128 Rust**: 128-permutation universal MinHash with `16 bands × 8 rows` LSH (`>= 102/128 ≈ 0.80` verification) parallelized with `rayon` at identical `16T` and `1T` thread counts.
  - **`aho-corasick 1` Rust**: Native multi-pattern automaton (SIMD Teddy for small pattern counts, DFA/NFA for larger sets) parallelized with `rayon` at identical `16T` and `1T` thread counts, verified for **exact document-level hit parity** against `DecontamIndex`.

---

## 2. Track A: End-to-End JSONL Pipeline Throughput (In-Process)

### A1. English FineWeb-Edu (50,000 docs, 234.14 MiB JSONL)

| Engine | Scope | Threads | Median (s) | Min..Max (s) | Throughput (MiB/s) | Docs/s | Kept (`train+val`) |
|---|---|---:|---:|---|---:|---:|---:|
| **`combu-corpus` (filter+exact)** | norm + clean + quality + SHA-NI SHA-256 (apples-to-apples scope) | 16T | **0.2775** | `0.276..0.302` | **843.66** | **180,161** | 49,416 |
| **`combu-corpus` (full)** | norm + clean + quality + decontam + SHA-256 + full-doc OPH-64 | 16T | **0.3785** | `0.371..0.399` | **618.59** | **132,099** | 47,999 |
| `Polars Rust` | eager length/regex filter + `unique_stable` (no near/decontam) | 16T | 0.6280 | `0.473..0.656` | 372.86 | 79,624 | 48,854 |
| `combu-corpus` (full, 1T) | full pipeline, single-thread baseline | 1T | 3.9946 | `3.992..3.995` | 58.61 | 12,517 | 47,999 |

**Takeaways (EN)**:
- Combining hardware SHA-NI (`std::arch`), byte-oriented ASCII inner loops across mixed-UTF-8 documents, SWAR 8-byte JSON unescape/escape, zero-alloc stack repetition tables, per-worker reusable buffers, and overlapped reader/worker/writer threads, `combu-corpus` (`filter+exact`) reaches **843.66 MiB/s** — **2.26× (+126%) faster than native `Polars Rust`** (`372.86 MiB/s`).
- Even with the **full pipeline** (13-gram decontamination + full-document OPH-64 near-dedup + Train/Val splitting), `combu-corpus` sustains **618.59 MiB/s** — **1.66× (+66%) faster than native `Polars Rust`**, scaling `10.6×` over its `1T` baseline (`58.61 MiB/s`).

### A2. Japanese Wikipedia (300,000 docs, 57.97 MiB JSONL + AJIMEE-Bench v2)

| Engine | Scope | Threads | Median (s) | Min..Max (s) | Throughput (MiB/s) | Docs/s | Kept (`train+val`) |
|---|---|---:|---:|---|---:|---:|---:|
| **`combu-corpus` (filter+exact)** | norm + clean + quality + SHA-NI SHA-256 (apples-to-apples scope) | 16T | **0.1347** | `0.127..0.149` | **430.33** | **2,226,978** | 212,291 |
| **`combu-corpus` (full)** | norm + clean + quality + AJIMEE decontam + SHA-256 + OPH-64 | 16T | **0.2023** | `0.181..0.204` | **286.50** | **1,482,646** | 210,909 |
| `Polars Rust` | eager length/regex filter + `unique_stable` (no near/decontam) | 16T | 0.2890 | `0.249..0.339` | 200.57 | 1,037,989 | 212,402 |
| `combu-corpus` (full, 1T) | full pipeline, single-thread baseline | 1T | 1.9674 | `1.679..1.967` | 29.47 | 152,488 | 210,909 |

**Takeaways (JA)**:
- On 300k multi-byte UTF-8 Japanese documents, `combu-corpus` (`filter+exact`) reaches **430.33 MiB/s (2.23M docs/s)** — **2.15× (+115%) faster than native `Polars Rust`**.
- Even with **full AJIMEE decontamination + full-document OPH-64 near-dedup enabled**, `combu-corpus` (`286.50 MiB/s`) remains **1.43× (+43%) faster than native `Polars Rust`** (`200.57 MiB/s`).

---

## 3. Track B: Near-Duplicate Detection (Pure Rust, Symmetric `16T` & `1T`, ID-Tracked)

Input: 5,000 unique FineWeb-Edu docs + 1,000 ID-tracked injected duplicates (500 exact + 500 ~5% word-substitution near-duplicates). Full-document shingles (no prefix truncation).

| Engine | Method | Threads | Median (s) | Throughput (MiB/s) | Docs/s | ID-Tracked Recall |
|---|---|---:|---:|---:|---:|---:|
| **`combu-corpus` OPH-64** | 64-bin Densified OPH MinHash 8-band LSH | 16T | **0.0070** | **1,637.62** | **852,745** | **996 / 1,000 (99.6%)** |
| `MinHash-128 Rust` | Classic 128-perm MinHash `16×8` LSH | 16T | 0.0880 | 130.92 | 68,173 | 996 / 1,000 (99.6%) |
| **`combu-corpus` OPH-64** | 64-bin Densified OPH MinHash 8-band LSH | 1T | **0.0837** | **137.66** | **71,681** | **996 / 1,000 (99.6%)** |
| `MinHash-128 Rust` | Classic 128-perm MinHash `16×8` LSH | 1T | 1.1074 | 10.40 | 5,418 | 996 / 1,000 (99.6%) |

- **`12.5×` faster at 16T** (`1,637.6` vs `130.9 MiB/s`) and **`13.2×` faster at 1T** (`137.7` vs `10.4 MiB/s`) than native Rust 128-permutation MinHash LSH at **identical 99.6% ID-tracked recall**.

---

## 4. Track C: Benchmark Decontamination Scaling (`combu-corpus` vs `aho-corasick` Rust)

Scanning 10,000 canonical FineWeb-Edu documents against 100 / 1,000 / 10,000 canonical 13-char patterns, asserting **exact hit-count parity (`421 == 421`)** on every configuration.

| Pattern Count | `combu-corpus` (`16T`) | `aho-corasick` (`16T`) | `combu-corpus` (`1T`) | `aho-corasick` (`1T`) | Verified Hits |
|---:|---:|---:|---:|---:|---:|
| 100 | 5,002.0 MiB/s (`0.0090 s`) | **11,313.1 MiB/s** (`0.0040 s`) | 421.6 MiB/s (`0.1072 s`) | **908.0 MiB/s** (`0.0498 s`) | 421 == 421 |
| 1,000 | **5,163.1 MiB/s** (`0.0088 s`) | 2,856.0 MiB/s (`0.0158 s`) | **419.5 MiB/s** (`0.1077 s`) | 217.4 MiB/s (`0.2078 s`) | 421 == 421 |
| 10,000 | **4,229.7 MiB/s** (`0.0107 s`) | 2,977.0 MiB/s (`0.0152 s`) | **401.0 MiB/s** (`0.1127 s`) | 221.8 MiB/s (`0.2037 s`) | 421 == 421 |

- At **100 patterns**, `aho-corasick`'s SIMD Teddy prefilter is `2.3×` faster.
- At **1,000–10,000 patterns** (realistic evaluation benchmark suites), `combu-corpus`'s 256 KiB L2-resident 2-hash Bloom + rolling Rabin-Karp sustains `401–422 MiB/s` (1T) and `4.1–5.0 GiB/s` (16T), outperforming `aho-corasick` by **`1.42×–1.81×` at 16T** (`1.81×–1.93×` at 1T) at exact hit parity.

---

## 5. Track D: Static Binary Footprint & Dependencies

| Binary | Release Size | External Crates | Notes |
|---|---:|---:|---|
| **`combu-corpus`** | **691 KiB** | **0** | Pure Rust `std`-only single executable |
| `combu-corpus-bench` (Polars+Rayon+AC) | 31,521 KiB (`30.8 MiB`) | 200+ | Native Rust binary linking `polars`, `rayon`, `aho-corasick`, `serde` |

---

## 6. Independent Accuracy & Parity Verification (`verify_accuracy`)

All checks run in Pure Rust against independent non-circular references ([`results/accuracy_results.json`](results/accuracy_results.json) & `cargo test --test accuracy_audit`):

| Verification Check | Result |
|---|---|
| **True NFKC-decomposing CJK Compatibility Kanji (`--norm safe`)** | **20 / 20 (100%) preserved** (`U+F900..U+FA2B`); fullwidth ASCII, halfwidth kana & zero-width/BOM folded |
| **Independent Brute-Force Decontam Parity (1,500 raw unfiltered docs + 200 leaks)** | **200 / 200 TP, 0 FN, 0 FP** (`exact_parity_with_bruteforce_ref: true`) + short `<n` exact match caught |
| **EN ID-Tracked OPH-64 Jaccard Sweep (`J = 0.57 .. 0.94`)** | `0%` (J=0.57) → `3%` (0.65) → `26%` (0.73) → `50%` (0.77) → `85%` (0.82) → `97%` (0.86) → **`100%`** (0.90/0.94) |
| **JA ID-Tracked OPH-64 Jaccard Sweep (`J = 0.52 .. 0.93`)** | `0%` (J=0.52) → `1%` (0.58) → `6%` (0.67) → `22%` (0.72) → `58%` (0.77) → `81%` (0.82) → **`99%`** (0.87) → **`100%`** (0.93) |
| **Full-Document Long-Text Coverage (> 2,600 chars tail edit)** | **50 / 50 (100%)** tail edits detected; major second-half rewrites past 1,500 chars are NOT falsely collapsed |
| **Multi-Thread Determinism (`1T` vs `16T`) & Train/Val Split** | **Bit-exact SHA-256** on both `train.jsonl` and `val.jsonl`; **0** canonical train/val overlap |
