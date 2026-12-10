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
| **`combu-corpus`** | **full** (norm + clean + qual + decontam + SHA-256 + SimHash LSH, 16T) | **0.183** | **249.67** | **54,615** | **75.2** | 9,788 |
| `Polars 2.2` | length/boilerplate filter + exact unique only (16T) | 0.414 | 110.37 | 24,143 | 291.2 | 9,712 |
| `HF datasets 5.2` | NFKC + length filter + exact dedup (1P) | 2.217 | 20.62 | 4,510 | 236.9 | 9,906 |
| `HF datatrove 0.10` | GopherQual + GopherRep + C4 filter only (1W) | 23.963 | 1.91 | 417 | 124.4 | 9,919 |

**Key takeaways (EN)**:
- Even while running the **full pipeline** (overlapped JSONL I/O + parallel JSON parse/escape + zero-copy cleaning + cache-resident Bloom + rolling Rabin-Karp decontamination + SHA-256 + 8-way SWAR SimHash LSH), `combu-corpus` reaches **249.67 MiB/s** — **2.26× faster (+126%) than `Polars 2.2`** with **3.87× less peak RAM** (`75.2 MiB` vs `291.2 MiB`), **12.1× faster than `HF datasets`**, and **131× faster than `HF datatrove`**.

### A2. Japanese Wikipedia (100,000 docs, 19.86 MiB JSONL + AJIMEE-Bench v2 Decontam)

| Engine | Scope | Median (s) | Throughput (MiB/s) | Docs/s | Peak RSS (MiB) | Kept docs |
|---|---|---:|---:|---:|---:|---:|
| **`combu-corpus`** | **full** (norm + clean + qual + AJIMEE decontam + SHA-256 + SimHash LSH, 16T) | **0.205** | **96.93** | **488,043** | **44.6** | 70,945 |
| `Polars 2.2` | length/boilerplate filter + exact unique only (16T) | 0.405 | 49.00 | 246,731 | 191.9 | 71,694 |
| `HF datasets 5.2` | NFKC + length/JA ratio + exact dedup (1P) | 2.004 | 9.91 | 49,900 | 160.7 | 71,687 |
| `HF datatrove 0.10`* | GopherQual + GopherRep + C4 filter only (1W) | 2.407 | 8.25 | 41,539 | 100.2 | **2*** |

> \* **Japanese note for `datatrove`**: `GopherQualityFilter`'s default word-length and stop-word heuristics assume whitespace-segmented words. Without an external Japanese morphological analyzer (`spacy` + `sudachi`/`ginza`), `datatrove` rejected **99,998 / 100,000** valid Japanese Wikipedia sentences (`kept=2`), which also short-circuits downstream filters. `combu-corpus` handles unsegmented Japanese natively using character-level ratios, char N-gram repetition, char 4-gram SimHash, and CJK-variant-safe normalization (`--norm safe`).

**Key takeaways (JA)**:
- On Japanese prose with full AJIMEE decontamination and SimHash LSH enabled, `combu-corpus` reaches **96.93 MiB/s (488k docs/s)** — **1.98× faster (+98%) than `Polars 2.2`** with **4.30× less RAM** (`44.6 MiB` vs `191.9 MiB`), and **9.8× faster than `HF datasets`**.

---

## 3. Track B: Near-Duplicate Detection (SimHash LSH vs `datasketch` MinHash LSH)

Input: 5,000 unique FineWeb-Edu documents + 500 exact duplicates + 500 near-duplicate edits (**11.67 MiB**).

| Engine | Method | Median (s) | Throughput (MiB/s) | Docs/s | Peak RSS (MiB) | Duplicates caught |
|---|---|---:|---:|---:|---:|---:|
| **`combu-corpus`** | 64-bit SWAR SimHash 4-band LSH (`Hamming <= 3`, 16T) | **0.057** | **206.45** | **106,093** | **31.8** | **949 / 1,000** (501 exact + 448 near) |
| `datasketch 2.0` | MinHashLSH (`128 perm, th=0.8`, 1T) | 20.095 | 0.58 | 299 | 102.5 | 910 / 1,000 |

- **`356×` faster** than `datasketch` MinHashLSH, with **3.22× lower peak RAM** and higher duplicate recall (`94.9%` vs `91.0%`).

---

## 4. Track C: Benchmark Decontamination Scaling (`O(L)` vs `O(L · |G|)`)

Scanning 10,000 FineWeb-Edu documents (**45.71 MiB**) against 100 / 1,000 / 10,000 unique-prefix benchmark items (`13-gram`).

| Benchmark items | `combu-corpus` parallel Bloom + rolling Rabin-Karp (`O(L)`) | Python `O(L)` n-gram set | Python naive substring (`O(L·\|G\|)`) |
|---:|---:|---:|---:|
| 100 | **0.079 s** (`578.6 MiB/s`) | 3.684 s (`12.4 MiB/s`) | 0.943 s (`48.5 MiB/s`) |
| 1,000 | **0.075 s** (`609.5 MiB/s`) | 3.446 s (`13.3 MiB/s`) | 4.855 s (`9.4 MiB/s`) |
| 10,000 | **0.096 s** (`476.1 MiB/s`) | 4.013 s (`11.4 MiB/s`) | *(scales linearly, >40 s)* |

- `combu-corpus` sustains **476–610 MiB/s** across a **100×** increase in benchmark index size (`100 → 10,000` items) — **11.9× faster** than naive Python at 100 items and **41.8× faster** than Python's hashed N-gram set at 10,000 items.

---

## 5. Track D: Cold-Start Latency & Deployment Footprint

| Tool / Runtime | Binary / Install Footprint | Cold-start / Import Median (ms) | Runtime Dependencies |
|---|---|---:|---|
| **`combu-corpus`** | **588 KiB** single executable | **3.98 ms** | **None (`std`-only)** |
| `Polars 2.2` | ~50+ MiB wheel | 314.49 ms (`79×`) | Python + Polars native lib |
| `HF datatrove 0.10` | Python + `regex`/`nltk`/... | 538.99 ms (`135×`) | 15+ packages (+ SpaCy/Sudachi for JA) |
| `HF datasets 5.2` | Python + PyArrow + HF Hub | 950.58 ms (`239×`) | 20+ packages |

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
