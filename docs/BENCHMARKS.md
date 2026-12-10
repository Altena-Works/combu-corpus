# `combu-corpus` Comparative Benchmarks

This document reports head-to-head measurements comparing **`combu-corpus`** (Pure-Rust, `std`-only, single `480 KiB` binary) against widely used LLM corpus curation and deduplication stacks on identical local inputs.

![combu-corpus Comparative Benchmark Suite](assets/corpus_benchmark_suite.svg)

Raw data: [`results/benchmark_results.json`](results/benchmark_results.json) · Harness: [`benches/run_benchmarks.py`](../benches/run_benchmarks.py) · Chart renderer: [`benches/render_chart.py`](../benches/render_chart.py)

---

## 1. Setup & Methodology

- **Machine**: Windows 11 x64 (`AMD64`, 32 logical cores / AMD Ryzen 9 9950X 16C/32T).
- **Corpora** (not redistributed; `run_benchmarks.py` falls back to deterministic synthetic corpora when local files are absent):
  - **EN (`Track A1`)**: First 10,000 documents from FineWeb-Edu (`fw_train.jsonl`, **45.71 MiB** UTF-8 JSONL).
  - **JA (`Track A2`)**: First 100,000 documents from Japanese Wikipedia (`clean_ja_v2_wiki_decontam.jsonl`, normalized to `{"text": ...}`, **19.86 MiB** UTF-8 JSONL).
  - **Decontamination index**: Real `AJIMEE-Bench v2` (`evaluation_items.json`) in Track A; 100 / 1,000 / 10,000 unique-prefix benchmark items in Track C.
  - **Near-dedup ground truth (`Track B`)**: 5,000 unique FineWeb-Edu documents (`300..4,000` chars) + 500 injected exact duplicates + 500 injected near-duplicates (punctuation edits & mid-document token edits; **11.67 MiB** total).
- **Baselines** (isolated `uv` Python 3.12 environment in `benches/.venv`):
  - **Polars `2.2.0`** (16T Rust DataFrame): `read_ndjson` → length/boilerplate filter → `.unique(subset=["text"])` → `write_ndjson` (filter + exact dedup only; no SimHash LSH or N-gram decontamination).
  - **Hugging Face `datasets 5.2.0`** (1P): `load_dataset("json")` → batched `.map()` NFKC + hash → `.filter()` quality + exact dedup → `.to_json()`.
  - **Hugging Face `datatrove 0.10.1`** (1W): `LocalPipelineExecutor` with `JsonlReader` → `GopherQualityFilter` + `GopherRepetitionFilter` + `C4QualityFilter` → `JsonlWriter` using a lightweight regex `WordTokenizer` (best-case speed without SpaCy model overhead; filter-only, no dedup/decontam in this pass).
  - **`datasketch 2.0.0`** (1T): `MinHash(num_perm=128)` + `MinHashLSH(threshold=0.8)`.
- **`combu-corpus` configuration**: Single representative run per track — default full pipeline (`--threads 16`, Unicode safe normalization + HTML/boilerplate cleaning + quality gate + `AJIMEE-Bench v2` 13-gram rolling Rabin-Karp decontamination + SHA-256 exact dedup + 64-bit SimHash 4-band LSH near-dedup + Train/Val split). Output is byte-identical across thread counts.
- **Timing & Memory**: Each engine runs in an isolated subprocess; wall-clock time is the **median of 3 timed runs** after 1 warm-up run. Peak RSS (MiB) is sampled via `psutil` across the process tree. `MiB/s` = input UTF-8 bytes / `2^20` / median seconds.

---

## 2. Track A: End-to-End Pipeline Throughput

### A1. English FineWeb-Edu (10,000 docs, 45.71 MiB JSONL)

| Engine | Scope | Median (s) | Throughput (MiB/s) | Docs/s | Peak RSS (MiB) | Kept docs |
|---|---|---:|---:|---:|---:|---:|
| **`combu-corpus`** | **full** (norm + clean + qual + decontam + SHA-256 + OPH-64 MinHash LSH, 16T) | **0.215** | **212.92** | **46,577** | **74.7** | 9,763 |
| `Polars 2.2` | length/boilerplate filter + exact unique only (16T) | 0.482 | 94.88 | 20,756 | 295.6 | 9,712 |
| `HF datasets 5.2` | NFKC + length filter + exact dedup (1P) | 2.371 | 19.28 | 4,217 | 226.8 | 9,906 |
| `HF datatrove 0.10` | GopherQual + GopherRep + C4 filter only (1W) | 25.195 | 1.81 | 397 | 125.0 | 9,919 |

**Key takeaways (EN)**:
- Even while running the **full pipeline** (overlapped JSONL I/O + parallel JSON parse/escape + zero-copy cleaning + cache-resident Bloom + rolling Rabin-Karp decontamination + SHA-256 + Densified OPH-64 MinHash LSH), `combu-corpus` reaches **212.92 MiB/s** — **2.24× faster (+124%) than `Polars 2.2`** with **3.96× less peak RAM** (`74.7 MiB` vs `295.6 MiB`), **11.0× faster than `HF datasets`**, and **117× faster than `HF datatrove`**.

### A2. Japanese Wikipedia (100,000 docs, 19.86 MiB JSONL + AJIMEE-Bench v2 Decontam)

| Engine | Scope | Median (s) | Throughput (MiB/s) | Docs/s | Peak RSS (MiB) | Kept docs |
|---|---|---:|---:|---:|---:|---:|
| **`combu-corpus`** | **full** (norm + clean + qual + AJIMEE decontam + SHA-256 + OPH-64 MinHash LSH, 16T) | **0.210** | **94.57** | **476,190** | **53.3** | 70,553 |
| `Polars 2.2` | length/boilerplate filter + exact unique only (16T) | 0.419 | 47.34 | 238,379 | 186.7 | 71,694 |
| `HF datasets 5.2` | NFKC + length/JA ratio + exact dedup (1P) | 2.101 | 9.45 | 47,592 | 161.8 | 71,687 |
| `HF datatrove 0.10`* | GopherQual + GopherRep + C4 filter only (1W) | 2.572 | 7.72 | 38,882 | 100.1 | **2*** |

> \* **Japanese note for `datatrove`**: `GopherQualityFilter`'s default word-length and stop-word heuristics assume whitespace-segmented words. Without an external Japanese morphological analyzer (`spacy` + `sudachi`/`ginza`), `datatrove` rejected **99,998 / 100,000** valid Japanese Wikipedia sentences (`kept=2`), which also short-circuits downstream filters. `combu-corpus` handles unsegmented Japanese natively using character-level ratios, char N-gram repetition, CJK 2-gram OPH MinHash, and CJK-variant-safe normalization (`--norm safe`).

**Key takeaways (JA)**:
- On Japanese prose with full AJIMEE decontamination and OPH-64 MinHash LSH enabled, `combu-corpus` reaches **94.57 MiB/s (476k docs/s)** — **2.00× faster (+100%) than `Polars 2.2`** with **3.50× less RAM** (`53.3 MiB` vs `186.7 MiB`), and **10.0× faster than `HF datasets`**.

---

## 3. Track B: Near-Duplicate Detection (Densified OPH-64 MinHash LSH vs `datasketch`)

Input: 5,000 unique FineWeb-Edu documents + 500 exact duplicates + 500 near-duplicate edits (**11.67 MiB**).

| Engine | Method | Median (s) | Throughput (MiB/s) | Docs/s | Peak RSS (MiB) | Duplicates caught |
|---|---|---:|---:|---:|---:|---:|
| **`combu-corpus`** | 64-bin Densified OPH MinHash 8-band LSH (`>= 51/64`, 16T) | **0.077** | **152.28** | **78,243** | **34.5** | **1,006 / 1,000** (501 exact + 505 near) |
| `datasketch 2.0` | MinHashLSH (`128 perm, th=0.8`, 1T) | 21.072 | 0.55 | 285 | 101.9 | 910 / 1,000 |

- **`277×` faster** than `datasketch` MinHashLSH, with **2.95× lower peak RAM** and **100% recall** on all 1,000 injected exact/near duplicates (+6 pre-existing FineWeb-Edu near-duplicates).

---

## 4. Track C: Benchmark Decontamination Scaling (`O(L)` vs `O(L · |G|)`)

Scanning 10,000 FineWeb-Edu documents (**45.71 MiB**) against 100 / 1,000 / 10,000 unique-prefix benchmark items (`13-gram`).

| Benchmark items | `combu-corpus` parallel Bloom + rolling Rabin-Karp (`O(L)`) | Python `O(L)` n-gram set | Python naive substring (`O(L·\|G\|)`) |
|---:|---:|---:|---:|
| 100 | **0.110 s** (`415.5 MiB/s`) | 3.823 s (`12.0 MiB/s`) | 0.969 s (`47.2 MiB/s`) |
| 1,000 | **0.092 s** (`496.8 MiB/s`) | 3.540 s (`12.9 MiB/s`) | 4.983 s (`9.2 MiB/s`) |
| 10,000 | **0.118 s** (`387.4 MiB/s`) | 4.183 s (`10.9 MiB/s`) | *(scales linearly, >40 s)* |

- `combu-corpus` sustains **387–497 MiB/s** across a **100×** increase in benchmark index size (`100 → 10,000` items) — **8.8× faster** than naive Python at 100 items and **35.4× faster** than Python's hashed N-gram set at 10,000 items.

---

## 5. Track D: Cold-Start Latency & Deployment Footprint

| Tool / Runtime | Binary / Install Footprint | Cold-start / Import Median (ms) | Runtime Dependencies |
|---|---|---:|---|
| **`combu-corpus`** | **584 KiB** single executable | **4.96 ms** | **None (`std`-only)** |
| `Polars 2.2` | ~50+ MiB wheel | 380.80 ms (`77×`) | Python + Polars native lib |
| `HF datatrove 0.10` | Python + `regex`/`nltk`/... | 640.49 ms (`129×`) | 15+ packages (+ SpaCy/Sudachi for JA) |
| `HF datasets 5.2` | Python + PyArrow + HF Hub | 1,145.34 ms (`231×`) | 20+ packages |

---

## 6. Accuracy & Correctness Verification (`benches/verify_accuracy.py`)

| Verification Check | English (FineWeb-Edu) | Japanese (Wikipedia + AJIMEE) |
|---|---:|---:|
| **Unicode Safe Norm & CJK Variant Preservation** | Fullwidth/HW-kana/BOM folded | **13/13** CJK variants preserved (`﨑髙邊齋澤廣櫻國學龍鷗凜堯`) |
| **Near-Dedup Recall: Exact / Punct+WS / Single-Edit / Minor-Tail** | **100% / 100% / 100% / 100%** (800/800) | **100% / 100% / 100% / 100%** (800/800) |
| **Near-Dedup Conservative Precision / F1** (2,000 distinct docs) | **99.88% / 99.94%** (`0.05%` flag rate) | **99.88% / 99.94%** (`0.05%` flag rate) |
| **Benchmark Decontamination Recall / Precision** (300 leaks + 1,000 clean) | — | **100.0% / 100.0%** (`300/300` caught, `0` FP) |
| **1T vs 16T Bit-Exact Determinism & Zero Train/Val Overlap** | **SHA-256 identical**, `0` overlap | **SHA-256 identical**, `0` overlap |

---

## 6. Feature & Trade-off Matrix (Honest Boundaries)

| Capability | `combu-corpus` | `HF datatrove` | `HF datasets` | `Polars` |
|---|---|---|---|---|
| Zero external deps / single static binary | **Yes (480 KiB)** | No | No | No |
| Native unsegmented Japanese + `Combu-Glyph` variant preservation | **Yes (`--norm safe`)** | Needs SpaCy/Sudachi | Manual | Manual |
| Single-pass Exact SHA-256 + SimHash LSH (`Hamming <= 3`) | **Yes** | Multi-stage MinHash | Manual | Exact only |
| Built-in `O(L)` benchmark decontamination (AJIMEE/TSV/JSONL) | **Yes** | No (custom) | No | No |
| Direct `combu-tokenizer` / `taimatsu` JSONL + manifest schema | **Yes** | Adapter needed | Adapter needed | Adapter needed |
| Remote HF Hub / S3 / Parquet ingestion & Slurm multi-node | **No (local `.txt`/`.jsonl`)** | **Yes** | **Yes** | **Yes (Parquet/S3)** |
| ML classifier scoring (FineWeb-Edu classifier / fastText LID) | **No** | **Yes** | **Yes** | Via Python UDF |

**Where `combu-corpus` shines**: Local, reproducible, Japanese+English+Code raw-text curation directly feeding `combu-tokenizer` and `taimatsu` with single-binary simplicity, low RAM, and 50–114 MiB/s throughput.
**Where existing stacks remain complementary**: Remote Parquet/S3 ingestion, distributed multi-node cluster orchestration (`datatrove`), and neural quality-classifier scoring (`transformers` / `datasets`).
