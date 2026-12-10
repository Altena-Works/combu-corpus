# `combu-corpus`

**Combu / DeltaStream / Taimatsu** 向けの、外部クレート依存ゼロ（`std` のみ）Pure-Rust コーパス前処理パイプラインです。
生の `.txt` / `.jsonl` から [`combu-tokenizer`](../combu-tokenizer)（`ctok train` / `pack_corpus_ctok`）および [`taimatsu`](../../taimatsu)（`taimatsu tokenize`）に渡す前段の工程を一貫して担当します。

## 責務の境界

| ステージ | 担当 | 内容 |
|---|---|---|
| **上流前処理** | **`combu-corpus`** | 正規化・ノイズ/HTML/ボイラープレート/PII 除去・品質ゲート・SHA-256＋SimHash 重複排除・ベンチマーク n-gram デコンタミ・Train/Val 分離・ドメイン配合 |
| **語彙学習・パック** | **`combu-tokenizer`** | `ctok train`（語彙・`.glyph` 構築）・`pack_corpus_ctok`（マルチスレッド BPE・`REV_BOS`・漢字 1.8× 重み・`.u16`/`.u8` パッキング） |
| **事前学習・評価** | **`taimatsu`** | `mitsuse_train`・`taimatsu eval-ppl`・`taimatsu export` |

## 既存プロジェクトとの比較ベンチマーク概要

Windows 11 x64（Ryzen 9 9950X, 16C/32T）上で、実コーパス（FineWeb-Edu EN 10,000 文書 / 45.7 MiB、日本語 Wikipedia 100,000 文書 / 19.9 MiB、AJIMEE-Bench v2）を用いて計測しました。全トラックの詳細・制約・再現手順は **[`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)** を参照してください。

![combu-corpus Comparative Benchmark Suite](docs/assets/corpus_benchmark_suite.svg)

| ベンチマーク | `combu-corpus` (16T) | `combu-corpus` (1T) | `Polars 2.2` (16T) | `HF datasets 5.2` (1P) | `HF datatrove 0.10` (1W) | Python stdlib (1T) |
|---|---:|---:|---:|---:|---:|---:|
| **EN FineWeb-Edu**（フィルタ＋完全重複排除） | **114.3 MiB/s**（RSS 84 MiB） | 28.9 MiB/s（RSS 17 MiB） | 99.5 MiB/s（RSS 292 MiB） | 21.0 MiB/s（RSS 239 MiB） | 1.93 MiB/s* | — |
| **EN FineWeb-Edu**（フル：+デコンタミ+SimHash） | **86.3 MiB/s**（RSS 93 MiB） | 16.7 MiB/s（RSS 22 MiB） | — | — | — | 1.90 MiB/s（RSS 45 MiB） |
| **JA Wikipedia**（フィルタ＋完全重複排除） | **95.9 MiB/s**（483k doc/s） | 33.2 MiB/s（RSS 15 MiB） | 50.6 MiB/s（RSS 188 MiB） | 9.3 MiB/s（RSS 162 MiB） | 8.08 MiB/s* | — |
| **JA Wikipedia**（フル：+AJIMEE+SimHash） | **63.6 MiB/s**（320k doc/s） | 17.7 MiB/s（RSS 29 MiB） | — | — | — | 1.59 MiB/s（RSS 42 MiB） |
| **近傍重複排除**（5k+1k 重複 vs `datasketch`） | **69.6 MiB/s**（952/1000） | 13.5 MiB/s（952/1000） | — | — | — | `datasketch`: 0.58 MiB/s（910/1000） |
| **コールドスタート / サイズ** | **4.83 ms**（480 KiB） | **4.83 ms**（480 KiB） | 356 ms | 1,065 ms | 604 ms | 54 ms |

> \* `datatrove` はフィルタのみ（重複排除・デコンタミなし）。日本語は外部形態素解析器（SpaCy/Sudachi）なしでは分かち書き前提の Gopher フィルタで 99.998% が棄却されます。

## 主な機能

1. **決定論的マルチスレッド並列処理（`--threads N`）**
   - 正規化・クレンジング・品質ゲート・デコンタミ・SHA-256/SimHash 指紋計算をバッチ並列化しつつ、`1T` と `16T` で**1 バイト単位まで完全一致**する出力を保証。
2. **Unicode 正規化（`--norm raw|safe|compat`）**
   - `safe`（既定）：全角英数→半角、半角カナ（濁点・半濁点結合含む）→全角カナ、制御文字・ゼロ幅文字・BOM を整理しつつ、**`Combu-Glyph` が活かす異体字（`﨑`, `髙` 等）を保持**。
3. **ノイズ・構造クレンジング**
   - 日英ボイラープレート行除去（プライバシーポリシー、Cookie 警告、無断転載禁止等）、HTML タグ・エンティティ復元、Wikipedia 整形（`--wiki-clean`）、URL インライン除去（`--strip-urls`）、メール/IPv4 マスク（`--redact-pii`）。
4. **ドメイン別品質ゲート（`--profile`）**
   - `auto` / `general-en` / `general-ja` / `combu-ime-ja` / `code`
   - 文字数・日本語比率・記号率（コード/数式シグナル検出時は自動緩和）・連続同一文字・文字 N-gram 反復率（8-gram / 6-gram）。
5. **完全一致 + 近傍重複排除（Exact + Near-Dedup）**
   - 自前 FIPS 180-4 SHA-256 による完全一致排除＋64-bit SimHash 4-band × 16-bit LSH によるハミング距離 `<= 3` の厳密近傍重複排除（見落とし 0）。
6. **$O(L)$ ローリング Rabin-Karp ベンチマーク・デコンタミネーション**
   - `.txt` / `.tsv`（Combu IME スイート）/ `.jsonl` / AJIMEE-Bench `evaluation_items.json` を自動読み込みし、ベンチマーク件数が 100 倍（100→10,000 件）になっても走査時間増 `+4.1%` で高速除外。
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
