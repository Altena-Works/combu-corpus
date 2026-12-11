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

外部クレート依存ゼロ（`std` のみ）の **Pure-Rust** コーパス前処理・重複排除・ベンチマークデコンタミ・配合パイプラインです。
生の `.txt` / `.jsonl` から標準的な UTF-8 JSONL（`train.jsonl` / `val.jsonl`）およびマニフェスト（`dataset_manifest.json`）を生成します。既存の PyTorch 学習パイプラインとは、本体に依存を持ち込まない薄型アダプタ（[`wrappers/pytorch/`](wrappers/pytorch/README.md)）で接続できます。

## Pure-Rust 比較ベンチマーク概要

Python ライブラリやサブプロセス起動オーバーヘッドを完全に排除し、**Pure-Rust インプロセス計測**（`std::time::Instant`、ウォームアップ 1 回後 3 回中央値）でネイティブ Rust クレート（`Polars 0.46` / `MinHash-128` / `aho-corasick 1`）と比較しました。環境: Windows 11 x64（Ryzen 9 9950X, 16C/32T）、実コーパス（FineWeb-Edu EN 50,000 文書 / 234.1 MiB、日本語 Wikipedia 300,000 文書 / 58.0 MiB、AJIMEE-Bench v2）。詳細は **[`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)** を参照してください。

![combu-corpus Pure-Rust Comparative Benchmark Suite](docs/assets/corpus_benchmark_suite.svg)

| トラック（16T Pure-Rust インプロセス計測） | `combu-corpus` | Rust ベースライン比較 | 備考 |
|---|---:|---:|---|
| **EN FineWeb-Edu**（50k 文書, 234.1 MiB） | **633.9 MiB/s**（フル） / **884.2 MiB/s**（filter+exact） | 545.0 MiB/s（`Polars 0.46` メモリ展開・完全一致のみ） | filter+exact で **`1.62×` 高速**、フル処理＋デコンタミ＋OPH-128 込みでも上回る |
| **JA Wikipedia**（300k 文書, 58.0 MiB） | **277.1 MiB/s**（フル+AJIMEE） / **428.1 MiB/s**（filter+exact） | 211.8 MiB/s（`Polars 0.46` 完全一致のみ） | filter+exact で **`2.02×` 高速**、フル処理＋AJIMEE デコンタミ込みでも **`1.31×` 高速** |
| **近傍重複排除**（5k 基礎 + 1k ID 追跡重複） | **1,410.7 MiB/s**（**`998/1000` = 99.8%**） | 94.1 MiB/s（参照 `MinHash-128` Rust, `996/1000`） | **`MinHash-128` を上回る再現率（99.8% vs 99.6%）で 16T `15.0×` 高速**（1T **`17.3×` 高速**） |
| **デコンタミ**（10k EN 文書 × 1k〜10k パターン） | **3,945–4,224 MiB/s**（`hits=421`） | 2,773–2,852 MiB/s（`aho-corasick 1`, `hits=421`） | 1k〜10k 項目で **16T `1.38×–1.52×` 高速**（1T `1.83×–1.95×`）・ヒット数完全一致 |
| **バイナリサイズ / 依存** | **691 KiB**（外部クレート `0`） | 31,521 KiB（`200+` クレート） | `std` のみ単一バイナリ（実行時 SHA-NI ハードウェア加速対応） |

## 主な機能

1. **決定論的マルチスレッド並列処理（`--threads N`）**
   - 先行読込スレッド＋再利用バッファ付き永続ワーカプール（1 MiB 生バイトチャンク）＋非同期書込スレッドの多段オーバーラップにより、`1T` と `16T` で **1 バイト単位まで完全一致** する出力を保証。
2. **Unicode 正規化（`--norm raw|safe|compat`）**
   - `safe`（既定）：全角英数→半角、半角カナ（濁点・半濁点結合含む）→全角カナ、制御文字・ゼロ幅文字・BOM を整理しつつ、**NFKC 分解対象の CJK 互換漢字 20/20（`U+F900..U+FA2B` 等）をそのまま保持**。
3. **ノイズ・構造クレンジング**
   - 日英ボイラープレート行除去、HTML タグ・エンティティ復元、Wikipedia 整形（`--wiki-clean`）、URL インライン除去（`--strip-urls`）、メール/IPv4 マスク（`--redact-pii`）。
4. **ドメイン別品質ゲート（`--profile`）**
   - `auto` / `general-en` / `general-ja` / `short-ja` / `code`
   - 文字数・日本語比率・記号率（コード/数式シグナル検出時は自動緩和）・連続同一文字・ローリング Rabin-Karp 反復率（8-gram / 6-gram）。
5. **完全一致 + 全文近傍重複排除（Exact + Near-Dedup）**
   - 自前 FIPS 180-4 SHA-256 完全一致排除＋**128-bin Densified One-Permutation MinHash（OPH-128）＋ 8-band LSH**（日本語 2-gram / 英語 4-gram 適応シャイングル・先頭打ち切りなしの全文対象、ID追跡再現率 `99.8%`・基礎文書誤検出 `0.0%`）。
6. **$O(L)$ Bloom + ローリング Rabin-Karp ベンチマーク・デコンタミネーション**
   - `.txt` / `.tsv` / `.jsonl` / `.json` の評価データを 256 KiB L2 常駐 2-hash Bloom フィルタ＋厳密 N-gram ハッシュ集合に格納。独立ブルートフォースおよび `aho-corasick` との **完全一致（FN 0 / FP 0）** を検証済み。
7. **Train/Val 分割・重み付きミックス・リーク監査**
   - ハッシュ決定論的 `train.jsonl` / `val.jsonl` 分割、ドメイン比率指定ミックス（`combu-corpus mix`）、CI 向けリーク監査（`combu-corpus decontam-check`、検出時は終了コード 3）。
8. **既存 PyTorch との薄型互換ラッパー（`wrappers/pytorch/`）**
   - 本体（Pure Rust）に Python 依存を持ち込まず、`combu-corpus` バイナリをそのまま `torch.utils.data.IterableDataset` / `DataLoader` へストリーミング供給可能。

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
  --decontam eval/bench.json \
  --decontam-ngram 13 \
  --threads 16

# 2. 短文日本語向け（文分割 + 直前文脈 48文字 + 8-gram デコンタミ）
./target/release/combu-corpus clean \
  --input raw_ja.txt \
  --out-dir clean_short_ja \
  --profile short-ja \
  --require-kanji \
  --split-sentences-lc 48 \
  --decontam eval/eval_items.tsv \
  --decontam-ngram 8 \
  --threads 16

# 3. リーク監査
./target/release/combu-corpus decontam-check \
  --input clean_ja/train.jsonl \
  --decontam eval/bench.json \
  --ngram 13

# 4. 重み付きドメイン配合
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
- `wrappers/pytorch/`: 既存 PyTorch `DataLoader` 向け薄型互換ラッパー（[`wrappers/pytorch/README.md`](wrappers/pytorch/README.md)）
- `benches/rust-bench/`: Pure-Rust 比較ベンチマーク・精度検証・SVG レンダラ（[`benches/README.md`](benches/README.md)）
- `docs/`: ベンチマークレポート（[`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)）・SVG チャート・計測 JSON
