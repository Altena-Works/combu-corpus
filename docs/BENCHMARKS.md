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
  - **Mitsuse Python stdlib baseline (1T)**: Pure-Python reference implementing `mitsuse_150m_dsv2/build_clean_dataset.py` (NFKC + boilerplate + quality gate + AJIMEE 13-gram decontam + SHA-256 + 48-bit SimHash).
  - **`datasketch 2.0.0`** (1T): `MinHash(num_perm=128)` + `MinHashLSH(threshold=0.8)`.
- **Timing & Memory**: Each engine runs in an isolated subprocess; wall-clock time is the **median of 3 timed runs** after 1 warm-up run. Peak RSS (MiB) is sampled via `psutil` across the process tree. `MiB/s` = input UTF-8 bytes / `2^20` / median seconds.

---

## 2. Track A: End-to-End Pipeline Throughput

### A1. English FineWeb-Edu (10,000 docs, 45.71 MiB JSONL)

| Engine | Scope | Median (s) | Throughput (MiB/s) | Docs/s | Peak RSS (MiB) | Kept docs |
|---|---|---:|---:|---:|---:|---:|
| **`combu-corpus` (filter+exact, 16T)** | filter + exact SHA-256 | **0.400** | **114.34** | **25,013** | 84.2 | 9,788 |
| `Polars 2.2` (16T Rust DF) | length/boilerplate + exact unique | 0.459 | 99.53 | 21,772 | 292.1 | 9,712 |
| **`combu-corpus` (full, 16T)** | norm + clean + qual + decontam + SHA-256 + SimHash LSH | **0.530** | **86.32** | **18,882** | 92.8 | 9,788 |
| **`combu-corpus` (full, 4T)** | full | 0.942 | 48.53 | 10,617 | 79.9 | 9,788 |
| **`combu-corpus` (filter+exact, 1T)** | filter + exact SHA-256 | 1.579 | 28.94 | 6,332 | **16.7** | 9,788 |
| `HF datasets 5.2` (1P) | NFKC + length + exact dedup | 2.175 | 21.02 | 4,599 | 239.0 | 9,906 |
| **`combu-corpus` (full, 1T)** | full | 2.736 | 16.71 | 3,655 | 21.5 | 9,788 |
| `HF datatrove 0.10` (1W) | GopherQual + GopherRep + C4 filter only | 23.739 | 1.93 | 421 | 125.4 | 9,919 |
| `Mitsuse Python baseline` (1T) | full (NFKC + qual + decontam + SHA-256 + SimHash48) | 24.002 | 1.90 | 417 | 44.8 | 9,893 |

**Key takeaways (EN)**:
- On the apples-to-apples filter + exact-dedup path, `combu-corpus` (16T) is **1.15× faster than Polars 2.2 (16T)** while using **3.47× less peak RAM** (`84.2 MiB` vs `292.1 MiB`), and **1.38× faster than `HF datasets` at 1T** with **14.3× less RAM** (`16.7 MiB` vs `239.0 MiB`).
- On the full pipeline (adding rolling Rabin-Karp decontamination and exact-Hamming SimHash LSH), `combu-corpus` is **8.8× faster at 1T** and **45.3× faster at 16T** than the Python baseline, and **8.7× (1T) / 44.8× (16T) faster** than `HF datatrove` (1W).
- Output at `1T`, `4T`, and `16T` is **100% deterministic and byte-identical** (`kept=9,788`).

### A2. Japanese Wikipedia (100,000 docs, 19.86 MiB JSONL + AJIMEE-Bench v2 Decontam)

| Engine | Scope | Median (s) | Throughput (MiB/s) | Docs/s | Peak RSS (MiB) | Kept docs |
|---|---|---:|---:|---:|---:|---:|
| **`combu-corpus` (filter+exact, 16T)** | filter + exact SHA-256 | **0.207** | **95.94** | **483,092** | 22.7 | 70,960 |
| **`combu-corpus` (full, 16T)** | full + AJIMEE 13-gram decontam + SimHash LSH | **0.312** | **63.55** | **320,000** | 37.8 | 70,946 |
| `Polars 2.2` (16T Rust DF) | length/boilerplate + exact unique | 0.393 | 50.59 | 254,712 | 188.2 | 71,694 |
| **`combu-corpus` (full, 4T)** | full | 0.472 | 42.05 | 211,730 | 34.9 | 70,946 |
| **`combu-corpus` (filter+exact, 1T)** | filter + exact SHA-256 | 0.598 | 33.21 | 167,224 | **14.8** | 70,960 |
| **`combu-corpus` (full, 1T)** | full | 1.121 | 17.71 | 89,190 | 29.4 | 70,946 |
| `HF datasets 5.2` (1P) | NFKC + length/JA ratio + exact dedup | 2.145 | 9.26 | 46,618 | 161.5 | 71,687 |
| `HF datatrove 0.10` (1W)* | GopherQual + GopherRep + C4 filter only | 2.459 | 8.08 | 40,665 | 100.7 | **2*** |
| `Mitsuse Python baseline` (1T) | full | 12.528 | 1.59 | 7,982 | 42.0 | 71,682 |

> \* **Japanese note for `datatrove`**: `GopherQualityFilter`'s default word-length and stop-word heuristics assume whitespace-segmented words. Without an external Japanese morphological analyzer (`spacy` + `sudachi`/`ginza`), `datatrove` rejected **99,998 / 100,000** valid Japanese Wikipedia sentences (`kept=2`), which also artificially short-circuits downstream filters. `combu-corpus` handles unsegmented Japanese natively using character-level ratios, char N-gram repetition, char 4-gram SimHash, and CJK-variant-safe normalization (`--norm safe`).

**Key takeaways (JA)**:
- On Japanese short/medium prose, `combu-corpus` (16T filter+exact) reaches **95.94 MiB/s (483k docs/s)** — **1.90× faster than Polars 2.2 (16T)** with **8.3× less RAM** (`22.7 MiB` vs `188.2 MiB`).
- Even with full AJIMEE decontamination + SimHash LSH enabled, `combu-corpus` (16T) sustains **63.55 MiB/s (320k docs/s)** — **40.1× faster than the Python baseline** and **6.9× faster than `HF datasets`**.

---

## 3. Track B: Near-Duplicate Detection (SimHash LSH vs `datasketch` MinHash LSH)

Input: 5,000 unique FineWeb-Edu documents + 500 exact duplicates + 500 near-duplicate edits (**11.67 MiB**).

| Engine | Median (s) | Throughput (MiB/s) | Docs/s | Peak RSS (MiB) | Duplicates caught |
|---|---:|---:|---:|---:|---:|
| **`combu-corpus` SimHash 4-band LSH (16T)** | **0.168** | **69.64** | **35,800** | 45.0 | **952 / 1,000** (501 exact + 451 near) |
| **`combu-corpus` SimHash 4-band LSH (1T)** | 0.867 | 13.45 | 6,917 | **16.2** | **952 / 1,000** (501 exact + 451 near) |
| `datasketch 2.0` MinHashLSH (`128 perm, th=0.8`, 1T) | 19.992 | 0.58 | 300 | 102.6 | 910 / 1,000 |

- **`23.1×` faster at 1T (`119×` faster at 16T)** than `datasketch` MinHashLSH, with **6.3× lower peak RAM** at 1T and higher recall on punctuation & single-token edits (`95.2%` vs `91.0%`).

---

## 4. Track C: Benchmark Decontamination Scaling (`O(L)` vs `O(L · |G|)`)

Scanning 10,000 FineWeb-Edu documents (**45.71 MiB**) against 100 / 1,000 / 10,000 unique-prefix benchmark items (`13-gram`).

| Benchmark items | `combu-corpus` rolling Rabin-Karp (`O(L)`) | Python `O(L)` n-gram set | Python naive substring (`O(L·\|G\|)`) |
|---:|---:|---:|---:|
| 100 | **0.890 s** (`51.4 MiB/s`) | 3.730 s (`12.3 MiB/s`) | 1.820 s (`25.1 MiB/s`) |
| 1,000 | **0.908 s** (`50.3 MiB/s`) | 3.506 s (`13.0 MiB/s`) | 4.912 s (`9.3 MiB/s`) |
| 10,000 | **0.927 s** (`49.3 MiB/s`) | 4.078 s (`11.2 MiB/s`) | *(scales linearly, >40 s)* |

- Scaling the benchmark index **100×** (from 100 to 10,000 items) increases `combu-corpus` scan time by only **+4.1%** (`0.890 s → 0.927 s`), staying **4.4× faster** than Python's hashed N-gram set and **5.4×+ faster** than naive substring scanning at 1,000 items.

---

## 5. Track D: Cold-Start Latency & Deployment Footprint

| Tool / Runtime | Binary / Install Footprint | Cold-start / Import Median (ms) | Runtime Dependencies |
|---|---|---:|---|
| **`combu-corpus`** | **479.5 KiB** single executable | **4.83 ms** | **None (`std`-only)** |
| Python 3.12 stdlib (`json/re/hashlib`) | Python runtime | 54.06 ms (`11.2×`) | Python interpreter |
| `Polars 2.2` | ~50+ MiB wheel | 356.28 ms (`73.8×`) | Python + Polars native lib |
| `HF datatrove 0.10` | Python + `regex`/`nltk`/`spacy`/... | 604.18 ms (`125×`) | 15+ packages (+ SpaCy/Sudachi for JA) |
| `HF datasets 5.2` | Python + PyArrow + HF Hub | 1,065.14 ms (`221×`) | 20+ packages |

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
