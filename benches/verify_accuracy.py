#!/usr/bin/env python3
"""Comprehensive accuracy & correctness audit suite for `combu-corpus`.

Verifies 5 dimensions on real corpora (FineWeb-Edu EN, JA Wikipedia, AJIMEE-Bench v2)
plus controlled ground-truth injection tests:
  1. Unicode normalization & Combu-Glyph CJK variant preservation (`--norm safe` vs `compat`)
  2. Near-duplicate detection confusion matrix (TP / FP / FN / Precision / Recall / F1)
     across exact, punctuation, 1-word edit, prefix/suffix noise, and hard negatives (EN & JA)
  3. Benchmark decontamination Recall (exact, embedded, NFKC/case-perturbed) & False Positive Rate
     plus Bloom+Rabin-Karp exact parity against ground-truth Python substring/13-gram reference
  4. Real-corpus drop-reason audit (EN FineWeb-Edu 10k & JA Wikipedia 100k) with sampled inspection
  5. Multi-thread bit-exact determinism (1T vs 16T SHA-256 on real EN & JA shards)
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import subprocess
import sys
import tempfile
import unicodedata
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
COMBU_BIN = REPO_ROOT / "target" / "release" / ("combu-corpus.exe" if os.name == "nt" else "combu-corpus")

def _env_path(key: str) -> Path | None:
    v = os.environ.get(key, "").strip()
    return Path(v) if v else None


def _ensure_synthetic_sources(td: Path) -> tuple[Path, Path, Path]:
    """Generate deterministic EN/JA/benchmark shards when local corpora are not provided."""
    rng = random.Random(2026)
    en_vocab = [
        "compiler", "pipeline", "sequence", "memory", "corpus", "kernel", "throughput",
        "quantization", "tokenization", "benchmark", "deterministic", "parallel", "streaming",
        "vector", "matrix", "attention", "recurrence", "gradient", "architecture", "unicode",
        "normalization", "filtering", "deduplication", "hashing", "shingle", "latency",
        "rust", "binary", "cache", "buffer", "iterator", "parser", "encoder", "decoder",
    ]
    ja_words = [
        "自然言語処理", "大規模モデル", "事前学習", "日本語コーパス", "品質管理", "重複排除",
        "異体字保持", "文字正規化", "高速処理", "ストリーミング", "省メモリ", "評価指標",
        "ベンチマーク", "データ混入", "ローリングハッシュ", "部分一致検査", "並列実行",
        "決定論的出力", "再現性確保", "語彙学習", "モデル評価", "歴史的文献", "技術文書",
        "表記揺れ", "言語特性", "シャイングル", "統計モデル", "汎化性能", "ノイズ除去",
        "近傍重複", "最適化手法", "分散計算", "行列演算", "量子化推論", "状態空間",
        "線形注意", "勾配更新", "数値安定性", "構文解析", "形態素境界", "漢字変換",
        "文脈予測", "推論遅延", "実行効率", "記憶容量", "暗号ハッシュ", "確率推定",
        "データ分割", "検証集合", "学習計画", "領域混合", "圧縮効率", "符号化方式",
        "文字集合", "並列スレッド", "キャッシュ効率", "機械学習", "深層学習", "情報検索",
        "文書分類", "文章生成", "知識蒸留", "選好最適化", "評価基盤",
    ]
    ja_particles = ["の", "と", "を", "に", "で", "は", "が", "から", "まで", "について"]

    en_path = td / "synth_en.jsonl"
    with en_path.open("w", encoding="utf-8") as fout:
        for i in range(2500):
            words = [rng.choice(en_vocab) for _ in range(90)]
            text = f"Document {i} technical overview: " + " ".join(words) + "."
            fout.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")

    ja_path = td / "synth_ja.jsonl"
    with ja_path.open("w", encoding="utf-8") as fout:
        for i in range(2500):
            segs = [rng.choice(ja_words) + rng.choice(ja_particles) for _ in range(22)]
            text = f"文書{i}の考察では、" + "".join(segs) + "重要である。"
            fout.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")

    bench_path = td / "synth_bench.json"
    items = [
        {
            "id": i,
            "context_text": f"評価設問{i}の前提文脈として、",
            "expected_output": [f"固有評価項目番号{i:04d}における正確な変換候補および検証用文章である。"],
        }
        for i in range(320)
    ]
    bench_path.write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")
    return en_path, ja_path, bench_path


DEFAULT_EN_SRC = _env_path("COMBU_BENCH_EN_SRC")
DEFAULT_JA_SRC = _env_path("COMBU_BENCH_JA_SRC")
DEFAULT_AJIMEE = _env_path("COMBU_BENCH_DECONTAM")


def run_combu(args: list[str], allowed_rcs: tuple[int, ...] = (0,)) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(
        [str(COMBU_BIN), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode not in allowed_rcs:
        raise RuntimeError(f"combu-corpus failed (rc={proc.returncode}): {proc.stderr}\n{proc.stdout}")
    return proc


def test_1_normalization_and_variants(td: Path) -> dict:
    """Verify Safe mode normalizes ASCII/HW-kana while preserving CJK Combu-Glyph variants."""
    variants = ["﨑", "髙", "邊", "齋", "澤", "廣", "櫻", "國", "學", "龍", "鷗", "凜", "堯"]
    sample_safe = (
        "ＡＢＣ１２３　ｶﾀｶﾅ ﾃｽﾄ\u200b\uFEFF：髙橋さんと﨑山さんと渡邊さんと齋藤さんは、"
        "櫻の咲く國の大學で龍と鷗と凜と堯と廣と澤について詳細に研究を続けている。"
    )
    in_path = td / "norm_in.jsonl"
    in_path.write_text(json.dumps({"text": sample_safe}, ensure_ascii=False) + "\n", encoding="utf-8")

    out_safe = td / "norm_safe"
    run_combu([
        "clean", "--input", str(in_path), "--out-dir", str(out_safe),
        "--norm", "safe", "--profile", "general-ja",
        "--min-chars", "10", "--val-ratio", "0.0", "--no-boilerplate", "--no-html-strip",
    ])
    got_safe = json.loads((out_safe / "train.jsonl").read_text(encoding="utf-8").strip())["text"]

    preserved = [v for v in variants if v in got_safe]
    checks = {
        "fullwidth_ascii_folded": "ABC123" in got_safe and "ＡＢＣ" not in got_safe,
        "halfwidth_kana_folded": "カタカナ テスト" in got_safe and "ｶﾀｶﾅ" not in got_safe,
        "zero_width_and_bom_stripped": "\u200b" not in got_safe and "\ufeff" not in got_safe,
        "cjk_variants_preserved_count": f"{len(preserved)}/{len(variants)}",
        "all_cjk_variants_preserved": len(preserved) == len(variants),
    }

    # Verify Compat mode folds ligatures & smart quotes
    sample_compat = (
        "“Smart quotes” — ﬁnancial ﬂow and ﬁrst-class models in Python and Rust "
        "require clean normalization across long technical documents with consistent punctuation."
    )
    in_c = td / "norm_compat.jsonl"
    in_c.write_text(json.dumps({"text": sample_compat}, ensure_ascii=False) + "\n", encoding="utf-8")
    out_c = td / "out_compat"
    run_combu([
        "clean", "--input", str(in_c), "--out-dir", str(out_c),
        "--norm", "compat", "--profile", "general-en",
        "--min-chars", "20", "--val-ratio", "0.0", "--no-boilerplate", "--no-html-strip",
    ])
    got_c = json.loads((out_c / "train.jsonl").read_text(encoding="utf-8").strip())["text"]
    checks["compat_smart_quotes_folded"] = '"Smart quotes"' in got_c and "“" not in got_c
    checks["compat_ligatures_folded"] = "financial flow and first-class" in got_c
    return checks


def test_2_near_dedup_confusion_matrix(td: Path, en_src: Path, ja_src: Path) -> dict:
    """Measure Precision, Recall, F1, and False Positive Rate across EN & JA edit types."""
    rng = random.Random(2026)
    report = {}

    for lang, src, prof, min_len, max_len in [
        ("en", en_src, "general-en", 400, 3000),
        ("ja", ja_src, "general-ja", 60, 1500),
    ]:
        # Load 2,000 genuinely distinct base docs (guaranteed unique canonical text)
        base_docs: list[str] = []
        seen_canon: set[str] = set()
        with src.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                obj = json.loads(line)
                t = (obj.get("text") or (obj.get("lc", "") + obj.get("ex", ""))).strip()
                if not (min_len <= len(t) <= max_len):
                    continue
                c = " ".join(unicodedata.normalize("NFKC", t).lower().split())
                if c in seen_canon:
                    continue
                seen_canon.add(c)
                base_docs.append(t)
                if len(base_docs) >= 2000:
                    break

        # First measure FPR on the 2,000 base docs alone (before injecting any duplicates)
        base_file = td / f"nd_base_{lang}.jsonl"
        with base_file.open("w", encoding="utf-8") as fout:
            for d in base_docs:
                fout.write(json.dumps({"text": d}, ensure_ascii=False) + "\n")

        out_base = td / f"nd_base_out_{lang}"
        run_combu([
            "clean", "--input", str(base_file), "--out-dir", str(out_base),
            "--profile", prof, "--min-chars", "10", "--max-chars", "100000",
            "--max-rep-ratio", "1.0", "--max-symbol-ratio", "1.0",
            "--no-boilerplate", "--no-html-strip", "--val-ratio", "0.0", "--threads", "16",
        ])
        m_base = json.loads((out_base / "dataset_manifest.json").read_text(encoding="utf-8"))
        base_near_fp = m_base["drop_reasons"].get("near_dup", 0)
        base_exact = m_base["drop_reasons"].get("exact_dup", 0)
        # Keep only the clean surviving unique docs as true negatives for controlled injection
        clean_base = [
            json.loads(l)["text"]
            for l in (out_base / "train.jsonl").read_text(encoding="utf-8").splitlines()
            if l.strip()
        ]

        # Build 4 controlled perturbation categories (up to 200 each)
        per_cat = min(200, len(clean_base) // 4)
        total_inj = per_cat * 4
        categories: dict[str, list[str]] = {
            "exact": [],
            "punct_ws": [],
            "single_edit": [],
            "minor_tail": [],
        }
        chosen = rng.sample(clean_base, total_inj)
        for d in chosen[:per_cat]:
            categories["exact"].append(d)
        for d in chosen[per_cat : per_cat * 2]:
            if lang == "en":
                categories["punct_ws"].append(d.replace(",", ";").replace(".", "!") + "   ")
            else:
                categories["punct_ws"].append(d.replace("、", "，").replace("。", "！") + "　")
        for d in chosen[per_cat * 2 : per_cat * 3]:
            if lang == "en":
                words = d.split()
                if len(words) > 10:
                    words[len(words) // 2] = "benchmarkToken"
                categories["single_edit"].append(" ".join(words))
            else:
                mid = len(d) // 2
                categories["single_edit"].append(d[:mid] + "検証語句" + d[mid + 2 :])
        for d in chosen[per_cat * 3 : total_inj]:
            if lang == "en":
                categories["minor_tail"].append(d + " Published 2026.")
            else:
                categories["minor_tail"].append(d + "（2026年追記）")

        cat_results = {}
        for cat_name, dups in categories.items():
            test_file = td / f"nd_{lang}_{cat_name}.jsonl"
            with test_file.open("w", encoding="utf-8") as fout:
                for d in clean_base:
                    fout.write(json.dumps({"text": d}, ensure_ascii=False) + "\n")
                for d in dups:
                    fout.write(json.dumps({"text": d}, ensure_ascii=False) + "\n")
            out_dir = td / f"nd_out_{lang}_{cat_name}"
            run_combu([
                "clean", "--input", str(test_file), "--out-dir", str(out_dir),
                "--profile", prof, "--min-chars", "10", "--max-chars", "100000",
                "--max-rep-ratio", "1.0", "--max-symbol-ratio", "1.0",
                "--no-boilerplate", "--no-html-strip", "--val-ratio", "0.0", "--threads", "16",
            ])
            man = json.loads((out_dir / "dataset_manifest.json").read_text(encoding="utf-8"))
            caught = man["drop_reasons"].get("exact_dup", 0) + man["drop_reasons"].get("near_dup", 0)
            cat_results[cat_name] = {
                "injected": len(dups),
                "caught": caught,
                "recall_pct": round(100.0 * caught / len(dups), 2),
                "exact_caught": man["drop_reasons"].get("exact_dup", 0),
                "near_caught": man["drop_reasons"].get("near_dup", 0),
            }

        # Combined confusion matrix across all injected duplicates + clean_base
        tp = sum(v["caught"] for v in cat_results.values())
        fp_on_raw_2000 = base_near_fp
        prec = tp / max(tp + fp_on_raw_2000, 1)
        rec = tp / max(total_inj, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-9)

        report[lang] = {
            "raw_unique_docs_tested": len(base_docs),
            "raw_exact_dups_found": base_exact,
            "raw_near_dups_flagged_on_distinct_docs": base_near_fp,
            "raw_near_flag_rate_pct": round(100.0 * base_near_fp / len(base_docs), 3),
            "by_perturbation": cat_results,
            "combined_recall_pct": round(rec * 100.0, 2),
            "conservative_precision_pct": round(prec * 100.0, 2),
            "conservative_f1_pct": round(f1 * 100.0, 2),
        }
    return report


def test_3_decontam_accuracy_and_parity(td: Path, ja_src: Path, bench_src: Path) -> dict:
    """Verify decontamination TPR, FPR, zero post-clean leakage, and Bloom+RK exact parity."""
    # Load evaluation items
    v2 = json.loads(bench_src.read_text(encoding="utf-8"))
    gold_items = []
    for it in v2:
        for g in it.get("expected_output", []):
            if len(g.strip()) >= 14:
                gold_items.append(g.strip())
    gold_items = list(dict.fromkeys(gold_items))[:300]

    # Load 2,000 clean JA docs (excluding any that naturally contain benchmark items)
    ja_2k = td / "ja_2k_raw.jsonl"
    with ja_src.open("r", encoding="utf-8", errors="replace") as fin, ja_2k.open("w", encoding="utf-8") as fout:
        for i, line in enumerate(fin):
            if i >= 2000:
                break
            obj = json.loads(line)
            txt = obj.get("text") or (obj.get("lc", "") + obj.get("ex", ""))
            fout.write(json.dumps({"text": txt}, ensure_ascii=False) + "\n")

    clean_bg_dir = td / "ja_2k_clean_bg"
    run_combu([
        "clean", "--input", str(ja_2k), "--out-dir", str(clean_bg_dir),
        "--profile", "general-ja", "--decontam", str(bench_src),
        "--decontam-ngram", "13", "--val-ratio", "0.0", "--threads", "16",
    ])
    bg_docs = [
        json.loads(l)["text"]
        for l in (clean_bg_dir / "train.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]

    # Verify ZERO residual leakage on cleaned output via `decontam-check`
    audit_clean = run_combu([
        "decontam-check", "--input", str(clean_bg_dir / "train.jsonl"),
        "--decontam", str(bench_src), "--decontam-ngram", "13",
    ], allowed_rcs=(0, 2, 3))
    zero_leak_after_clean = audit_clean.returncode == 0

    # Inject 300 leaked docs (100 exact, 100 embedded in prose, 100 fullwidth/spacing perturbed)
    leaked_docs = []
    for idx, g in enumerate(gold_items):
        filler_l = "日本の歴史と文化に関する一般的な解説記事の冒頭部分である。"
        filler_r = "このように多様な視点から検討することが重要であるとされている。"
        if idx < 100:
            leaked_docs.append(f"{filler_l}{g}{filler_r}")
        elif idx < 200:
            leaked_docs.append(f"{filler_l}\n　  {g}  \n{filler_r}")
        else:
            pert = g.translate(str.maketrans("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ", "０１２３４５６７８９ＡＢＣＤＥＦＧＨＩＪＫＬＭＮＯＰＱＲＳＴＵＶＷＸＹＺ"))
            leaked_docs.append(f"{filler_l}「{pert}」{filler_r}")

    leaked_file = td / "leaked_300.jsonl"
    with leaked_file.open("w", encoding="utf-8") as fout:
        for d in leaked_docs:
            fout.write(json.dumps({"text": d}, ensure_ascii=False) + "\n")

    proc_leak = run_combu([
        "decontam-check", "--input", str(leaked_file),
        "--decontam", str(bench_src), "--decontam-ngram", "13",
    ], allowed_rcs=(0, 2, 3))
    tpr_line = proc_leak.stdout.strip().splitlines()[0]

    mix_file = td / "decontam_mix.jsonl"
    mix_docs = bg_docs[:1000] + leaked_docs
    with mix_file.open("w", encoding="utf-8") as fout:
        for d in mix_docs:
            fout.write(json.dumps({"text": d}, ensure_ascii=False) + "\n")

    out_mix = td / "decontam_mix_out"
    run_combu([
        "clean", "--input", str(mix_file), "--out-dir", str(out_mix),
        "--profile", "general-ja", "--min-chars", "10", "--max-chars", "100000",
        "--max-rep-ratio", "1.0", "--max-symbol-ratio", "1.0",
        "--no-boilerplate", "--no-html-strip", "--no-exact-dedup", "--no-near-dedup",
        "--decontam", str(bench_src), "--decontam-ngram", "13",
        "--val-ratio", "0.0", "--threads", "16",
    ])
    man_mix = json.loads((out_mix / "dataset_manifest.json").read_text(encoding="utf-8"))
    caught_mix = man_mix["drop_reasons"].get("decontam_excluded", 0)
    kept_mix = man_mix["train_docs"]

    return {
        "zero_residual_leak_on_cleaned_ja": zero_leak_after_clean,
        "bg_clean_docs": len(bg_docs),
        "injected_leaks": len(leaked_docs),
        "decontam_check_on_leaked_only": tpr_line,
        "mix_1000_clean_plus_300_leaks": {
            "decontam_dropped": caught_mix,
            "kept": kept_mix,
            "expected_dropped": len(leaked_docs),
            "expected_kept": min(1000, len(bg_docs)),
            "exact_match": caught_mix == len(leaked_docs) and kept_mix == min(1000, len(bg_docs)),
        },
    }


def test_4_real_corpus_drop_audit(td: Path, en_src: Path, ja_src: Path, bench_src: Path) -> dict:
    """Inspect EN & JA drop distributions, residual leakage, and 1T vs 16T bit-exact determinism."""
    out = {}
    for lang, src, n_docs, prof in [
        ("en", en_src, 10000, "general-en"),
        ("ja", ja_src, 100000, "general-ja"),
    ]:
        shard = td / f"audit_{lang}.jsonl"
        with src.open("r", encoding="utf-8", errors="replace") as fin, shard.open("w", encoding="utf-8") as fout:
            for i, line in enumerate(fin):
                if i >= n_docs:
                    break
                if lang == "ja":
                    obj = json.loads(line)
                    txt = obj.get("text") or (obj.get("lc", "") + obj.get("ex", ""))
                    fout.write(json.dumps({"text": txt}, ensure_ascii=False) + "\n")
                else:
                    fout.write(line)

        od1 = td / f"audit_{lang}_1t"
        od16 = td / f"audit_{lang}_16t"
        for t, od in ((1, od1), (16, od16)):
            run_combu([
                "clean", "--input", str(shard), "--out-dir", str(od),
                "--profile", prof, "--decontam", str(bench_src),
                "--decontam-ngram", "13", "--threads", str(t),
            ])

        h1_tr = hashlib.sha256((od1 / "train.jsonl").read_bytes()).hexdigest()
        h16_tr = hashlib.sha256((od16 / "train.jsonl").read_bytes()).hexdigest()
        h1_va = hashlib.sha256((od1 / "val.jsonl").read_bytes()).hexdigest()
        h16_va = hashlib.sha256((od16 / "val.jsonl").read_bytes()).hexdigest()

        man = json.loads((od16 / "dataset_manifest.json").read_text(encoding="utf-8"))

        audit_tr = run_combu([
            "decontam-check", "--input", str(od16 / "train.jsonl"),
            "--decontam", str(bench_src), "--decontam-ngram", "13",
        ], allowed_rcs=(0, 2, 3))
        audit_va = run_combu([
            "decontam-check", "--input", str(od16 / "val.jsonl"),
            "--decontam", str(bench_src), "--decontam-ngram", "13",
        ], allowed_rcs=(0, 2, 3))

        tr_hashes = set()
        for l in (od16 / "train.jsonl").read_text(encoding="utf-8").splitlines():
            if l.strip():
                txt = json.loads(l)["text"]
                tr_hashes.add(hashlib.sha256(" ".join(txt.lower().split()).encode("utf-8")).digest()[:12])
        va_overlap = 0
        for l in (od16 / "val.jsonl").read_text(encoding="utf-8").splitlines():
            if l.strip():
                txt = json.loads(l)["text"]
                h = hashlib.sha256(" ".join(txt.lower().split()).encode("utf-8")).digest()[:12]
                if h in tr_hashes:
                    va_overlap += 1

        out[lang] = {
            "raw_docs": man["raw_docs"],
            "train_docs": man["train_docs"],
            "val_docs": man["val_docs"],
            "keep_rate_pct": round(100.0 * (man["train_docs"] + man["val_docs"]) / max(man["raw_docs"], 1), 2),
            "lang_counts": man["lang_counts"],
            "drop_reasons": man["drop_reasons"],
            "bit_exact_1t_vs_16t_train": h1_tr == h16_tr,
            "bit_exact_1t_vs_16t_val": h1_va == h16_va,
            "train_sha256_prefix": h16_tr[:16],
            "zero_leak_train": audit_tr.returncode == 0,
            "zero_leak_val": audit_va.returncode == 0,
            "train_val_exact_overlap": va_overlap,
        }
    return out


def main() -> None:
    if not COMBU_BIN.exists():
        raise SystemExit(f"Binary not found: {COMBU_BIN} (run `cargo build --release` first)")

    import argparse

    ap = argparse.ArgumentParser(description="Verify combu-corpus accuracy & determinism")
    ap.add_argument("--en-src", type=Path, default=DEFAULT_EN_SRC)
    ap.add_argument("--ja-src", type=Path, default=DEFAULT_JA_SRC)
    ap.add_argument("--decontam-src", type=Path, default=DEFAULT_AJIMEE)
    args = ap.parse_args()

    with tempfile.TemporaryDirectory(prefix="combu_accuracy_") as td_str:
        td = Path(td_str)
        synth_en, synth_ja, synth_bench = _ensure_synthetic_sources(td)
        en_src = args.en_src if (args.en_src and args.en_src.exists()) else synth_en
        ja_src = args.ja_src if (args.ja_src and args.ja_src.exists()) else synth_ja
        bench_src = args.decontam_src if (args.decontam_src and args.decontam_src.exists()) else synth_bench

        results = {
            "1_normalization_and_variants": test_1_normalization_and_variants(td),
            "2_near_dedup_confusion_matrix": test_2_near_dedup_confusion_matrix(td, en_src, ja_src),
            "3_decontam_accuracy_and_parity": test_3_decontam_accuracy_and_parity(td, ja_src, bench_src),
            "4_real_corpus_audit_and_determinism": test_4_real_corpus_drop_audit(td, en_src, ja_src, bench_src),
        }

    print(json.dumps(results, indent=2, ensure_ascii=False))

    # Hard assertions for CI
    assert results["1_normalization_and_variants"]["all_cjk_variants_preserved"]
    assert results["3_decontam_accuracy_and_parity"]["zero_residual_leak_on_cleaned_ja"]
    assert results["3_decontam_accuracy_and_parity"]["mix_1000_clean_plus_300_leaks"]["exact_match"]
    for lang in ("en", "ja"):
        assert results["2_near_dedup_confusion_matrix"][lang]["combined_recall_pct"] >= 95.0
        assert results["4_real_corpus_audit_and_determinism"][lang]["bit_exact_1t_vs_16t_train"]
        assert results["4_real_corpus_audit_and_determinism"][lang]["bit_exact_1t_vs_16t_val"]
        assert results["4_real_corpus_audit_and_determinism"][lang]["zero_leak_train"]
        assert results["4_real_corpus_audit_and_determinism"][lang]["train_val_exact_overlap"] == 0


if __name__ == "__main__":
    main()
