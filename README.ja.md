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
  <a href="README.md">English</a> · <strong>日本語</strong>
</p>

**Combu / DeltaStream / Taimatsu** 向けの、外部クレート依存ゼロ（`std` のみ）Pure-Rust コーパス前処理パイプラインです。
生の `.txt` / `.jsonl` から [`combu-tokenizer`](https://github.com/Altena-Works/combu-tokenizer)（`ctok train` / `pack_corpus_ctok`）および `taimatsu tokenize` に渡す前段の工程を一貫して担当します。

## 責務の境界

| ステージ | 担当 | 内容 |
|---|---|---|
| **上流前処理** | **`combu-corpus`** | 正規化・ノイズ/HTML/ボイラープレート/PII 除去・品質ゲート・SHA-256＋OPH-64 MinHash 重複排除・ベンチマーク n-gram デコンタミ・Train/Val 分離・ドメイン配合 |
| **語彙学習・パック** | **`combu-tokenizer`** | `ctok train`（語彙・`.glyph` 構築）・`pack_corpus_ctok`（マルチスレッド BPE・`REV_BOS`・漢字 1.8× 重み・`.u16`/`.u8` パッキング） |
| **事前学習・評価** | **`taimatsu`** | 学習・`taimatsu eval-ppl`・`taimatsu export` |

## 既存プロジェクトとの比較ベンチマーク概要

Windows 11 x64（Ryzen 9 9950X, 16C/32T）上で、実コーパス（FineWeb-Edu EN 10,000 文書 / 45.7 MiB、日本語 Wikipedia 100,000 文書 / 19.9 MiB、AJIMEE-Bench v2）を用いて計測しました。全トラックの詳細・制約・再現手順は **[`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)** を参照してください。

![combu-corpus Comparative Benchmark Suite](docs/assets/corpus_benchmark_suite.svg)

| ベンチマーク | `combu-corpus` | `Polars 2.2` | `HF datasets 5.2` | `HF datatrove 0.10` | `datasketch 2.0` |
|---|---:|---:|---:|---:|---:|
| **EN FineWeb-Edu**（10k 文書, 45.7 MiB） | **212.9 MiB/s**（RSS 75 MiB, フル） | 94.9 MiB/s（RSS 296 MiB, 完全一致のみ） | 19.3 MiB/s（RSS 227 MiB） | 1.8 MiB/s*（RSS 125 MiB） | — |
| **JA Wikipedia**（100k 文書, 19.9 MiB） | **94.6 MiB/s**（RSS 53 MiB, +AJIMEE） | 47.3 MiB/s（RSS 187 MiB, 完全一致のみ） | 9.5 MiB/s（RSS 162 MiB） | 7.7 MiB/s*（`kept=2`） | — |
| **近傍重複排除**（5k + 重複 1k） | **152.3 MiB/s**（1006/1000, RSS 35 MiB, F1 99.9%） | — | — | — | 0.55 MiB/s（910/1000, RSS 102 MiB） |
| **コールドスタート / サイズ** | **5.0 ms**（584 KiB, 依存 0） | 381 ms | 1,145 ms | 640 ms | — |

> \* `datatrove` はフィルタのみ（重複排除・デコンタミなし）。日本語は外部形態素解析器（SpaCy/Sudachi）なしでは分かち書き前提の Gopher フィルタで 99.998% が棄却されます。`combu-corpus` は標準フルパイプライン（正規化＋清掃＋品質ゲート＋デコンタミ＋SHA-256＋Densified OPH-64 MinHash LSH）での計測値です。

## 主な機能

1. **決定論的マルチスレッド並列処理（`--threads N`）**
   - バックグラウンド先行読込＋JSONL パース/エスケープ・正規化・クレンジング・品質ゲート・デコンタミ・指紋計算を全並列化しつつ、`1T` と `16T` で **1 バイト単位まで完全一致** する出力を保証。
2. **Unicode 正規化（`--norm raw|safe|compat`）**
   - `safe`（既定）：全角英数→半角、半角カナ（濁点・半濁点結合含む）→全角カナ、制御文字・ゼロ幅文字・BOM を整理しつつ、**`Combu-Glyph` が活かす異体字（`﨑`, `髙` 等）を保持**。
3. **ノイズ・構造クレンジング**
   - 日英ボイラープレート行除去（プライバシーポリシー、Cookie 警告、無断転載禁止等）、HTML タグ・エンティティ復元、Wikipedia 整形（`--wiki-clean`）、URL インライン除去（`--strip-urls`）、メール/IPv4 マスク（`--redact-pii`）。
4. **ドメイン別品質ゲート（`--profile`）**
   - `auto` / `general-en` / `general-ja` / `combu-ime-ja` / `code`
   - 文字数・日本語比率・記号率（コード/数式シグナル検出時は自動緩和）・連続同一文字・ローリング Rabin-Karp 反復率（8-gram / 6-gram）。
5. **完全一致 + 近傍重複排除（Exact + Near-Dedup）**
   - 自前 FIPS 180-4 SHA-256 完全一致排除＋**64-bin Densified One-Permutation MinHash（OPH-64）＋ 8-band LSH**（日本語 2-gram / 英語 4-gram 適応シャイングルにより、日英ともに **F1 99.94%**）。
6. **$O(L)$ Bloom + ローリング Rabin-Karp ベンチマーク・デコンタミネーション**
   - `.txt` / `.tsv`（Combu IME スイート）/ `.jsonl` / AJIMEE-Bench `evaluation_items.json` を 32 KiB L1/L2 常駐 Bloom フィルタ＋厳密 N-gram ハッシュ集合に格納し、**387–497 MiB/s・再現率 100.0% / 誤検出 0** で高速除外。
7. **再現性のある Train/Val 分離・カリキュラム配合・監査**
   - 重複排除後の SHA-256 に基づく決定論的 `train.jsonl` / `val.jsonl` 分割と `dataset_manifest.json` 出力。
   - `combu-corpus mix` による WSD ステージ配合および `ctok train` 向け多言語サブセット作成。
   - `combu-corpus decontam-check` によるリーク 0% 監査（混入検出時は終了コード `3`）。

## ビルドと実行

```bash
cargo build --release
cargo test

# 1. 生テキスト → クリーン JSONL（汎用日本語・Wikipedia 向け・16スレッド）
./target/release/combu-corpus clean \
  --input raw_wiki.txt \
  --txt-split paragraphs \
  --out-dir clean_ja \
  --profile general-ja \
  --wiki-clean \
  --decontam eval/evaluation_items.json \
  --decontam-ngram 13 \
  --threads 16

# 2. Combu IME 向け（文分割 + left_context 48文字 + 8-gram デコンタミ）
./target/release/combu-corpus clean \
  --input raw_ja.txt \
  --out-dir clean_ime \
  --profile combu-ime-ja \
  --require-kanji \
  --split-sentences-lc 48 \
  --decontam eval/ajimee.tsv,eval/dev500.tsv \
  --decontam-ngram 8 \
  --threads 16

# 3. リーク監査
./target/release/combu-corpus decontam-check \
  --input clean_ja/train.jsonl \
  --decontam eval/evaluation_items.json \
  --ngram 13

# 4. ドメイン配合（WSD Stage 1 や ctok train 用サブセット）
./target/release/combu-corpus mix \
  --source en:0.40:clean_en/train.jsonl \
  --source ja:0.20:clean_ja/train.jsonl \
  --source code:0.25:clean_code/train.jsonl \
  --out mixed.jsonl \
  --manifest mix_manifest.json
```

## ディレクトリ構成

- `crates/combu-corpus/`: コアライブラリ（`normalize`, `clean`, `quality`, `dedup`, `decontam`, `split`, `io`, `sha256`）
- `crates/combu-corpus-cli/`: CLI バイナリ（`combu-corpus`）
- `benches/`: 比較ベンチマークハーネス（[`benches/README.md`](benches/README.md)）
- `docs/`: ベンチマークレポート（[`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)）・SVG チャート・生データ JSON
