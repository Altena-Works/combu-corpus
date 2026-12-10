#!/usr/bin/env python3
"""Fair, reproducible comparative benchmark suite for `combu-corpus`.

Compares `combu-corpus` (Pure-Rust, zero external dependencies) against widely-used
LLM corpus curation pipelines on identical real corpora (FineWeb-Edu EN & Japanese Wiki):
  - Track A (End-to-End Pipeline):
      * combu-corpus (full: norm + clean + quality + decontam + SHA-256 + SimHash LSH) @ 1T / 4T / 16T
      * combu-corpus (filter + exact dedup only, apples-to-apples) @ 1T / 16T
      * Mitsuse Python stdlib baseline (build_clean_dataset.py logic, 1T)
      * Hugging Face `datatrove` (LocalPipelineExecutor: JsonlReader -> Gopher/C4/FineWeb filters -> JsonlWriter)
      * Hugging Face `datasets` (load_dataset -> map -> filter -> to_json)
      * Polars (Rust-backed DataFrame: read_ndjson -> filter -> unique -> write_ndjson)
  - Track B (Near-Duplicate Detection Quality & Speed):
      * combu-corpus 64-bit SimHash 4-band LSH (Hamming <= 3) vs `datasketch` MinHash LSH (128 perm, th=0.8)
  - Track C (Benchmark Decontamination Scaling: 100 / 1,000 / 10,000 items):
      * combu-corpus O(L) hashed N-gram index vs Python hashed N-gram set vs Python naive substring scan
  - Track D (Cold-Start & Binary Footprint):
      * Binary size & cold CLI invocation time vs Python/HF library import startup time
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import random
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import unicodedata
from pathlib import Path
from typing import Any

import psutil

REPO_ROOT = Path(__file__).resolve().parent.parent
COMBU_BIN = REPO_ROOT / "target" / "release" / ("combu-corpus.exe" if os.name == "nt" else "combu-corpus")
RESULTS_DIR = REPO_ROOT / "docs" / "results"
RESULTS_JSON = RESULTS_DIR / "benchmark_results.json"

DEFAULT_EN_SRC = Path(r"D:\works\projects\research\llm\taimatsu\data\fw_train.jsonl")
DEFAULT_JA_SRC = Path(r"D:\works\pnp\llm-ime\.build\combu_v4\stage1_ja_full_links\clean_ja_v2_wiki_decontam.jsonl")
DEFAULT_AJIMEE = Path(r"D:\works\pnp\llm-ime\.build\eval\AJIMEE-Bench\JWTD_v2\v2\evaluation_items.json")


def run_monitored_subprocess(
    cmd: list[str],
    cwd: Path | None = None,
    allowed_rcs: tuple[int, ...] = (0,),
) -> tuple[float, float, str]:
    """Run a command, returning (elapsed_secs, peak_rss_mib, stdout+stderr)."""
    t0 = time.perf_counter()
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd) if cwd else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    peak_rss = 0
    try:
        ps = psutil.Process(proc.pid)
    except psutil.Error:
        ps = None

    done = threading.Event()

    def poll_mem() -> None:
        nonlocal peak_rss
        while not done.is_set():
            if ps is not None:
                try:
                    rss = ps.memory_info().rss
                    for ch in ps.children(recursive=True):
                        try:
                            rss += ch.memory_info().rss
                        except psutil.Error:
                            pass
                    if rss > peak_rss:
                        peak_rss = rss
                except psutil.Error:
                    pass
            done.wait(0.015)

    t = threading.Thread(target=poll_mem, daemon=True)
    t.start()
    out, err = proc.communicate()
    done.set()
    t.join(timeout=1.0)
    dt = time.perf_counter() - t0
    if proc.returncode not in allowed_rcs:
        raise RuntimeError(f"Command failed (rc={proc.returncode}): {' '.join(cmd)}\nSTDOUT:\n{out}\nSTDERR:\n{err}")
    return dt, peak_rss / (1024.0 * 1024.0), out + err


def prepare_shards(tmp_dir: Path, en_docs: int, ja_docs: int) -> dict[str, Any]:
    """Prepare identical real (or fallback synthetic) EN & JA JSONL shards + benchmark files."""
    en_path = tmp_dir / "en_shard.jsonl"
    ja_path = tmp_dir / "ja_shard.jsonl"
    bench_path = tmp_dir / "eval_bench.json"

    info: dict[str, Any] = {}

    # 1. EN FineWeb-Edu shard
    if DEFAULT_EN_SRC.exists():
        n = 0
        with DEFAULT_EN_SRC.open("r", encoding="utf-8", errors="replace") as fin, en_path.open(
            "w", encoding="utf-8"
        ) as fout:
            for line in fin:
                if n >= en_docs:
                    break
                fout.write(line)
                n += 1
        info["en_source"] = f"FineWeb-Edu (local fw_train.jsonl, first {n:,} docs)"
    else:
        n = en_docs
        with en_path.open("w", encoding="utf-8") as fout:
            for i in range(n):
                txt = (
                    f"Article {i}: Modern state-space and linear-attention sequence models achieve "
                    f"constant O(1) memory during autoregressive decoding while matching transformer "
                    f"quality across reasoning, science, and programming benchmarks. Section {i % 97} "
                    f"examines numerical stability, orthogonalized gradient updates, and clean data curation."
                )
                fout.write(json.dumps({"text": txt}) + "\n")
        info["en_source"] = f"Synthetic EN ({n:,} docs)"
    info["en_docs"] = n
    info["en_bytes"] = en_path.stat().st_size

    # 2. JA Wikipedia shard (normalized to {"text": lc + ex} so every framework reads identical schema!)
    if DEFAULT_JA_SRC.exists():
        n = 0
        with DEFAULT_JA_SRC.open("r", encoding="utf-8", errors="replace") as fin, ja_path.open(
            "w", encoding="utf-8"
        ) as fout:
            for line in fin:
                if n >= ja_docs:
                    break
                try:
                    obj = json.loads(line)
                    txt = (obj.get("lc", "") + obj.get("ex", "")).strip() or obj.get("text", "").strip()
                except Exception:
                    continue
                if not txt:
                    continue
                fout.write(json.dumps({"text": txt}, ensure_ascii=False) + "\n")
                n += 1
        info["ja_source"] = f"Clean-JA Wiki (local clean_ja_v2_wiki_decontam.jsonl, first {n:,} docs)"
    else:
        n = ja_docs
        with ja_path.open("w", encoding="utf-8") as fout:
            for i in range(n):
                txt = (
                    f"第{i}回実験では、日本語の自然言語処理コーパスから重複文書やノイズを除去し、"
                    f"評価ベンチマークとの厳格なデコンタミネーションを行う手順を検証した。"
                )
                fout.write(json.dumps({"text": txt}, ensure_ascii=False) + "\n")
        info["ja_source"] = f"Synthetic JA ({n:,} docs)"
    info["ja_docs"] = n
    info["ja_bytes"] = ja_path.stat().st_size

    # 3. Benchmark file (real AJIMEE-Bench v2 if present)
    if DEFAULT_AJIMEE.exists():
        shutil.copyfile(DEFAULT_AJIMEE, bench_path)
        info["bench_source"] = "AJIMEE-Bench v2 (evaluation_items.json)"
    else:
        items = [{"context_text": f"文脈{i}", "expected_output": [f"評価ベンチマーク秘密文サンプル{i}の正解表記"]} for i in range(200)]
        bench_path.write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")
        info["bench_source"] = "Synthetic eval (200 items)"

    info["en_path"] = en_path
    info["ja_path"] = ja_path
    info["bench_path"] = bench_path
    return info


# ---------------------------------------------------------------------------
# Subprocess worker entrypoints (invoked via `--worker <kind>` for clean RSS & timing)
# ---------------------------------------------------------------------------

def worker_mitsuse_python(args: argparse.Namespace) -> None:
    """Exact Mitsuse `build_clean_dataset.py` stdlib baseline."""
    in_path = Path(args.input)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lang = args.lang
    use_near = not args.no_near
    use_decontam = bool(args.decontam)

    boilerplate_re = re.compile(
        r"(cookies?\s+policy|privacy\s+policy|all\s+rights\s+reserved|click\s+here\s+to\s+subscribe|"
        r"javascript\s+is\s+disabled|sign\s+up\s+for\s+our\s+newsletter|"
        r"プライバシーポリシー|無断転載を禁じます|お問い合わせはこちら|会員登録はこちら)",
        re.IGNORECASE,
    )
    url_re = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)

    bad_grams: set[str] = set()
    if use_decontam and Path(args.decontam).exists():
        v2 = json.loads(Path(args.decontam).read_text(encoding="utf-8"))
        for it in v2:
            for g in it.get("expected_output", []):
                gn = unicodedata.normalize("NFKC", g).strip()
                if len(gn) >= 8:
                    bad_grams.add(gn[:13])

    def norm_text(t: str) -> str:
        t = unicodedata.normalize("NFKC", t)
        t = "".join(ch for ch in t if ch in ("\n", "\t") or ord(ch) >= 32)
        lines = [l.strip() for l in t.splitlines()]
        lines = [l for l in lines if l and not boilerplate_re.search(l)]
        return "\n".join(lines).strip()

    def rep_ratio(t: str, n: int) -> float:
        if len(t) < n * 3:
            return 0.0
        s = t[:2000]
        grams = [s[i : i + n] for i in range(0, len(s) - n + 1, 2)]
        return 1.0 - (len(set(grams)) / len(grams)) if grams else 0.0

    def simhash64_py(t: str) -> int:
        s = t[:1500].lower()
        feats = [s[i : i + 4] for i in range(0, max(1, len(s) - 3), 3)]
        v = [0] * 64
        for f in feats:
            h = int.from_bytes(hashlib.blake2b(f.encode("utf-8"), digest_size=8).digest(), "little")
            for b in range(64):
                v[b] += 1 if (h & (1 << b)) else -1
        out = 0
        for b in range(64):
            if v[b] > 0:
                out |= 1 << b
        return out

    seen_sha: set[bytes] = set()
    seen_sim: set[int] = set()
    kept = 0
    tr_path = out_dir / "train.jsonl"
    va_path = out_dir / "val.jsonl"

    with in_path.open("r", encoding="utf-8", errors="replace") as fin, tr_path.open(
        "w", encoding="utf-8"
    ) as tf, va_path.open("w", encoding="utf-8") as vf:
        for line in fin:
            try:
                raw = json.loads(line).get("text", "")
            except Exception:
                continue
            txt = norm_text(raw)
            n = len(txt)
            if lang == "en":
                if n < 200 or n > 40000:
                    continue
                urls = len(url_re.findall(txt))
                if urls > 5 and urls / max(n / 500.0, 1.0) > 1.5:
                    continue
                is_cm = any(k in txt for k in ("def ", "class ", "fn ", "import ", "\\frac", "equation", "theorem"))
                sym = sum(1 for c in txt if not c.isalnum() and not c.isspace())
                if sym / n > (0.45 if is_cm else 0.25):
                    continue
                if rep_ratio(txt, 8) > 0.25:
                    continue
            else:
                if n < 40 or n > 8000:
                    continue
                ja_c = sum(1 for c in txt if 0x3040 <= ord(c) <= 0x30FF or 0x4E00 <= ord(c) <= 0x9FFF)
                if ja_c / n < 0.35:
                    continue
                if url_re.search(txt):
                    continue
                if rep_ratio(txt, 6) > 0.25:
                    continue
                if bad_grams and any(g in txt for g in bad_grams):
                    continue

            sha = hashlib.sha256(txt.encode("utf-8")).digest()[:12]
            if sha in seen_sha:
                continue
            if use_near:
                sh = simhash64_py(txt) >> 16
                if sh in seen_sim:
                    continue
                seen_sim.add(sh)
            seen_sha.add(sha)
            rec = json.dumps({"text": txt, "lang": lang}, ensure_ascii=False) + "\n"
            if (sha[0] & 0x7F) == 0:
                vf.write(rec)
            else:
                tf.write(rec)
            kept += 1
    print(f"KEPT={kept}")


def worker_datatrove(args: argparse.Namespace) -> None:
    """Hugging Face `datatrove` LocalPipelineExecutor benchmark."""
    from datatrove.executor.local import LocalPipelineExecutor
    from datatrove.pipeline.filters import C4QualityFilter, GopherQualityFilter, GopherRepetitionFilter
    from datatrove.pipeline.readers import JsonlReader
    from datatrove.pipeline.writers import JsonlWriter
    from datatrove.utils.word_tokenizers import WordTokenizer, simple_span_tokenize

    class FastWordTokenizer(WordTokenizer):
        """Lightweight best-case tokenizer (avoids SpaCy/Sudachi overhead so datatrove runs at peak speed)."""

        _WORD_RE = re.compile(r"\w+", re.UNICODE)
        _SENT_RE = re.compile(r"[^.!?\n。！？]+[.!?\n。！？]*")

        def word_tokenize(self, text: str) -> list[str]:
            return self._WORD_RE.findall(text)

        def sent_tokenize(self, text: str) -> list[str]:
            return [m.group(0).strip() for m in self._SENT_RE.finditer(text) if m.group(0).strip()]

        def span_tokenize(self, text: str) -> list[tuple[int, int]]:
            return list(simple_span_tokenize(text, self.sent_tokenize(text)))

    in_path = Path(args.input)
    out_dir = Path(args.out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_dir = out_dir / "logs"

    tok = FastWordTokenizer("en" if args.lang == "en" else "ja")
    lang_code = "en" if args.lang == "en" else "ja"
    pipeline = [
        JsonlReader(str(in_path.parent), glob_pattern=in_path.name, text_key="text"),
        GopherQualityFilter(language=tok, min_doc_words=1 if lang_code == "ja" else 50),
        GopherRepetitionFilter(language=tok),
        C4QualityFilter(
            language=tok,
            filter_no_terminal_punct=False,
            min_num_sentences=-1,
            min_words_per_line=-1,
            remove_citations=True,
            filter_javascript=True,
            filter_curly_bracket=False,
            filter_policy=True,
        ),
        JsonlWriter(str(out_dir / "out"), compression=None),
    ]
    executor = LocalPipelineExecutor(
        pipeline=pipeline,
        tasks=1,
        workers=1,
        logging_dir=str(log_dir),
    )
    executor.run()
    # Count output lines
    kept = 0
    for f in (out_dir / "out").glob("*.jsonl"):
        with f.open("r", encoding="utf-8") as fh:
            kept += sum(1 for _ in fh)
    print(f"KEPT={kept}")


def worker_hf_datasets(args: argparse.Namespace) -> None:
    """Hugging Face `datasets` load_dataset -> map -> filter -> exact dedup -> to_json."""
    from datasets import disable_progress_bar, load_dataset

    disable_progress_bar()
    in_path = Path(args.input)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lang = args.lang
    num_proc = int(args.workers)

    ds = load_dataset("json", data_files=str(in_path), split="train")

    def clean_row(batch: dict[str, list[Any]]) -> dict[str, list[Any]]:
        out_texts = []
        hashes = []
        keep = []
        for t in batch["text"]:
            t = unicodedata.normalize("NFKC", t or "").strip()
            n = len(t)
            ok = (200 <= n <= 40000) if lang == "en" else (40 <= n <= 8000)
            if ok and lang == "ja":
                ja_c = sum(1 for c in t if 0x3040 <= ord(c) <= 0x30FF or 0x4E00 <= ord(c) <= 0x9FFF)
                ok = (ja_c / n) >= 0.35
            out_texts.append(t)
            hashes.append(hashlib.sha256(t.encode("utf-8")).hexdigest()[:24])
            keep.append(ok)
        return {"text": out_texts, "_h": hashes, "_ok": keep}

    ds = ds.map(clean_row, batched=True, batch_size=1000, num_proc=num_proc if num_proc > 1 else None)
    ds = ds.filter(lambda x: x["_ok"])
    seen: set[str] = set()

    def is_unique(ex: dict[str, Any]) -> bool:
        h = ex["_h"]
        if h in seen:
            return False
        seen.add(h)
        return True

    ds = ds.filter(is_unique)
    ds = ds.remove_columns(["_h", "_ok"])
    ds.to_json(str(out_dir / "train.jsonl"), force_ascii=False)
    print(f"KEPT={len(ds)}")


def worker_polars(args: argparse.Namespace) -> None:
    """Polars Rust-backed DataFrame JSONL filter + exact dedup (no near-dedup / no decontam)."""
    os.environ["POLARS_MAX_THREADS"] = str(args.workers)
    import polars as pl

    in_path = Path(args.input)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lang = args.lang

    df = pl.read_ndjson(str(in_path))
    min_c, max_c = (200, 40000) if lang == "en" else (40, 8000)
    bp_pat = r"(?i)(cookie policy|privacy policy|all rights reserved|プライバシーポリシー|無断転載を禁じます)"

    df = (
        df.select(pl.col("text").str.strip_chars().alias("text"))
        .filter(
            pl.col("text").str.len_chars().is_between(min_c, max_c)
            & ~pl.col("text").str.contains(bp_pat)
        )
        .unique(subset=["text"], maintain_order=True)
    )
    df.write_ndjson(str(out_dir / "train.jsonl"))
    print(f"KEPT={df.height}")


def worker_datasketch_lsh(args: argparse.Namespace) -> None:
    """Track B baseline: datasketch MinHash (128 perm) + MinHashLSH (threshold=0.8)."""
    from datasketch import MinHash, MinHashLSH

    in_path = Path(args.input)
    out_path = Path(args.out_dir) / "kept_ids.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    lsh = MinHashLSH(threshold=0.8, num_perm=128)
    kept_indices: list[int] = []
    dups = 0

    with in_path.open("r", encoding="utf-8") as fh:
        for idx, line in enumerate(fh):
            txt = json.loads(line)["text"]
            s = "".join(c for c in txt[:1500].lower() if c.isalnum())
            m = MinHash(num_perm=128)
            for i in range(0, max(1, len(s) - 3), 2):
                m.update(s[i : i + 4].encode("utf-8"))
            if lsh.query(m):
                dups += 1
            else:
                lsh.insert(str(idx), m)
                kept_indices.append(idx)

    out_path.write_text(json.dumps({"kept": len(kept_indices), "dups": dups}), encoding="utf-8")
    print(f"KEPT={len(kept_indices)} DUPS={dups}")


def worker_py_decontam(args: argparse.Namespace) -> None:
    """Track C baseline: Python naive substring scan vs Python hashed N-gram set."""
    in_path = Path(args.input)
    bench_path = Path(args.decontam)
    n_len = int(args.ngram)
    mode = args.mode

    items = [line.strip() for line in bench_path.open("r", encoding="utf-8") if line.strip()]
    hits = 0
    docs = 0

    if mode == "naive":
        grams = {unicodedata.normalize("NFKC", it).lower()[:n_len] for it in items if len(it) >= n_len}
        with in_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                txt = json.loads(line)["text"].lower()
                docs += 1
                if any(g in txt for g in grams):
                    hits += 1
    else:
        gram_set: set[str] = set()
        for it in items:
            s = unicodedata.normalize("NFKC", it).lower()
            for i in range(0, max(0, len(s) - n_len + 1)):
                gram_set.add(s[i : i + n_len])
        with in_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                txt = unicodedata.normalize("NFKC", json.loads(line)["text"]).lower()
                docs += 1
                found = False
                for i in range(0, max(0, len(txt) - n_len + 1)):
                    if txt[i : i + n_len] in gram_set:
                        found = True
                        break
                if found:
                    hits += 1

    print(f"SCANNED={docs} HITS={hits}")


# ---------------------------------------------------------------------------
# Main benchmark orchestrator
# ---------------------------------------------------------------------------

def parse_kept(output: str) -> int:
    m = re.search(r"KEPT=(\d+)", output)
    if m:
        return int(m.group(1))
    m = re.search(r"train=(\d+)", output)
    return int(m.group(1)) if m else 0


def timed_runs(
    cmd: list[str],
    repeats: int,
    warmup: int = 1,
    allowed_rcs: tuple[int, ...] = (0,),
) -> dict[str, Any]:
    for _ in range(warmup):
        run_monitored_subprocess(cmd, allowed_rcs=allowed_rcs)
    times = []
    mems = []
    last_out = ""
    for _ in range(repeats):
        dt, rss, out = run_monitored_subprocess(cmd, allowed_rcs=allowed_rcs)
        times.append(dt)
        mems.append(rss)
        last_out = out
    return {
        "median_s": round(statistics.median(times), 4),
        "min_s": round(min(times), 4),
        "max_s": round(max(times), 4),
        "peak_rss_mib": round(max(mems), 1),
        "kept_docs": parse_kept(last_out),
        "raw_output": last_out.strip(),
    }


def run_track_a(tmp_dir: Path, shard_info: dict[str, Any], repeats: int) -> dict[str, Any]:
    """Track A: End-to-End Pipeline Throughput on EN FineWeb-Edu & JA Wikipedia."""
    py = sys.executable
    script = str(Path(__file__).resolve())
    track_a: dict[str, list[dict[str, Any]]] = {"en": [], "ja": []}

    for lang in ("en", "ja"):
        in_path = shard_info[f"{lang}_path"]
        size_mib = shard_info[f"{lang}_bytes"] / (1024.0 * 1024.0)
        n_docs = shard_info[f"{lang}_docs"]
        prof = "general-en" if lang == "en" else "general-ja"
        bench_p = shard_info["bench_path"]

        cases: list[tuple[str, str, list[str]]] = [
            (
                "combu-corpus (full, 1T)",
                "full (norm+clean+qual+decontam+SHA256+SimHash)",
                [
                    str(COMBU_BIN), "clean",
                    "--input", str(in_path),
                    "--out-dir", str(tmp_dir / f"cc_full_1t_{lang}"),
                    "--profile", prof,
                    "--decontam", str(bench_p),
                    "--decontam-ngram", "13",
                    "--threads", "1",
                ],
            ),
            (
                "combu-corpus (full, 4T)",
                "full (norm+clean+qual+decontam+SHA256+SimHash)",
                [
                    str(COMBU_BIN), "clean",
                    "--input", str(in_path),
                    "--out-dir", str(tmp_dir / f"cc_full_4t_{lang}"),
                    "--profile", prof,
                    "--decontam", str(bench_p),
                    "--decontam-ngram", "13",
                    "--threads", "4",
                ],
            ),
            (
                "combu-corpus (full, 16T)",
                "full (norm+clean+qual+decontam+SHA256+SimHash)",
                [
                    str(COMBU_BIN), "clean",
                    "--input", str(in_path),
                    "--out-dir", str(tmp_dir / f"cc_full_16t_{lang}"),
                    "--profile", prof,
                    "--decontam", str(bench_p),
                    "--decontam-ngram", "13",
                    "--threads", "16",
                ],
            ),
            (
                "combu-corpus (filter+exact, 1T)",
                "filter + exact SHA-256 (apples-to-apples)",
                [
                    str(COMBU_BIN), "clean",
                    "--input", str(in_path),
                    "--out-dir", str(tmp_dir / f"cc_fe_1t_{lang}"),
                    "--profile", prof,
                    "--no-near-dedup",
                    "--threads", "1",
                ],
            ),
            (
                "combu-corpus (filter+exact, 16T)",
                "filter + exact SHA-256 (apples-to-apples)",
                [
                    str(COMBU_BIN), "clean",
                    "--input", str(in_path),
                    "--out-dir", str(tmp_dir / f"cc_fe_16t_{lang}"),
                    "--profile", prof,
                    "--no-near-dedup",
                    "--threads", "16",
                ],
            ),
            (
                "Polars 2.2 (16T Rust DF)",
                "length+boilerplate filter + exact unique only",
                [
                    py, script, "--worker", "polars",
                    "--input", str(in_path),
                    "--out-dir", str(tmp_dir / f"polars_{lang}"),
                    "--lang", lang, "--workers", "16",
                ],
            ),
            (
                "Mitsuse Python baseline (1T)",
                "full (NFKC+qual+decontam+SHA256+SimHash48)",
                [
                    py, script, "--worker", "mitsuse_python",
                    "--input", str(in_path),
                    "--out-dir", str(tmp_dir / f"py_mitsuse_{lang}"),
                    "--lang", lang,
                    "--decontam", str(bench_p),
                ],
            ),
            (
                "HF datasets 5.2 (1P)",
                "NFKC + length/lang filter + exact dedup",
                [
                    py, script, "--worker", "hf_datasets",
                    "--input", str(in_path),
                    "--out-dir", str(tmp_dir / f"hf_ds_1p_{lang}"),
                    "--lang", lang, "--workers", "1",
                ],
            ),
            (
                "HF datatrove 0.10 (1W)",
                "GopherQual + GopherRep + C4 filter only (no dedup)",
                [
                    py, script, "--worker", "datatrove",
                    "--input", str(in_path),
                    "--out-dir", str(tmp_dir / f"datatrove_{lang}"),
                    "--lang", lang, "--workers", "1",
                ],
            ),
        ]

        print(f"\n=== Track A [{lang.upper()}] ({n_docs:,} docs, {size_mib:.2f} MiB) ===", flush=True)
        for name, scope, cmd in cases:
            try:
                res = timed_runs(cmd, repeats=repeats, warmup=1)
                mib_s = size_mib / max(res["median_s"], 1e-6)
                docs_s = n_docs / max(res["median_s"], 1e-6)
                row = {
                    "engine": name,
                    "scope": scope,
                    "median_s": res["median_s"],
                    "mib_per_s": round(mib_s, 2),
                    "docs_per_s": round(docs_s, 1),
                    "peak_rss_mib": res["peak_rss_mib"],
                    "kept_docs": res["kept_docs"],
                }
                track_a[lang].append(row)
                print(
                    f"  {name:<34} {res['median_s']:6.3f}s | {mib_s:7.2f} MiB/s | {docs_s:9.0f} doc/s | RSS {res['peak_rss_mib']:6.1f} MiB | kept={res['kept_docs']}",
                    flush=True,
                )
            except Exception as e:
                print(f"  [SKIP] {name}: {e}", flush=True)
                track_a[lang].append({"engine": name, "scope": scope, "error": str(e)[:300]})

    return track_a


def run_track_b(tmp_dir: Path, shard_info: dict[str, Any], repeats: int) -> list[dict[str, Any]]:
    """Track B: Near-Duplicate Detection (combu-corpus SimHash 4-band LSH vs datasketch MinHash LSH)."""
    print("\n=== Track B: Near-Duplicate Detection (5,000 unique + 500 exact + 500 near edits) ===", flush=True)
    nd_path = tmp_dir / "near_dedup_bench.jsonl"
    base_docs: list[str] = []
    with shard_info["en_path"].open("r", encoding="utf-8") as fh:
        for line in fh:
            if len(base_docs) >= 5000:
                break
            t = json.loads(line)["text"].strip()
            if 300 <= len(t) <= 4000:
                base_docs.append(t)

    rng = random.Random(42)
    rows: list[tuple[str, str]] = [(d, "unique") for d in base_docs]
    # 500 exact duplicates
    for d in rng.sample(base_docs, 500):
        rows.append((d, "exact_dup"))
    # 500 realistic near-duplicates (punctuation / trailing sentence / minor word edit)
    for idx, d in enumerate(rng.sample(base_docs, 500)):
        if idx % 2 == 0:
            edited = d.replace(".", "!", 1) + "  "
        else:
            words = d.split()
            if len(words) > 20:
                words[len(words) // 2] = "updated_token"
            edited = " ".join(words)
        rows.append((edited, "near_dup"))

    with nd_path.open("w", encoding="utf-8") as fout:
        for t, _ in rows:
            fout.write(json.dumps({"text": t}) + "\n")

    size_mib = nd_path.stat().st_size / (1024.0 * 1024.0)
    n_total = len(rows)
    py = sys.executable
    script = str(Path(__file__).resolve())
    results = []

    # 1. combu-corpus 1T & 16T (dedup-focused: disable boilerplate/html/quality rejects by generous bounds)
    for threads in (1, 16):
        out_dir = tmp_dir / f"nd_cc_{threads}t"
        cmd = [
            str(COMBU_BIN), "clean",
            "--input", str(nd_path),
            "--out-dir", str(out_dir),
            "--profile", "general-en",
            "--min-chars", "10", "--max-chars", "100000",
            "--max-rep-ratio", "1.0", "--max-symbol-ratio", "1.0",
            "--no-boilerplate", "--no-html-strip",
            "--val-ratio", "0.0",
            "--threads", str(threads),
        ]
        res = timed_runs(cmd, repeats=repeats, warmup=1)
        manifest = json.loads((out_dir / "dataset_manifest.json").read_text(encoding="utf-8"))
        drops = manifest["drop_reasons"]
        exact_caught = drops.get("exact_dup", 0)
        near_caught = drops.get("near_dup", 0)
        row = {
            "engine": f"combu-corpus SimHash LSH ({threads}T)",
            "median_s": res["median_s"],
            "mib_per_s": round(size_mib / max(res["median_s"], 1e-6), 2),
            "docs_per_s": round(n_total / max(res["median_s"], 1e-6), 1),
            "peak_rss_mib": res["peak_rss_mib"],
            "exact_caught": exact_caught,
            "near_caught": near_caught,
            "total_dups_caught": exact_caught + near_caught,
            "injected_dups": 1000,
        }
        results.append(row)
        print(
            f"  {row['engine']:<34} {row['median_s']:6.3f}s | {row['mib_per_s']:7.2f} MiB/s | RSS {row['peak_rss_mib']:6.1f} MiB | caught={row['total_dups_caught']}/1000 (exact={exact_caught}, near={near_caught})",
            flush=True,
        )

    # 2. datasketch MinHash LSH (128 perm, threshold=0.8)
    ds_out = tmp_dir / "nd_datasketch"
    cmd_ds = [py, script, "--worker", "datasketch_lsh", "--input", str(nd_path), "--out-dir", str(ds_out)]
    res_ds = timed_runs(cmd_ds, repeats=max(1, repeats - 1), warmup=1)
    ds_stat = json.loads((ds_out / "kept_ids.json").read_text(encoding="utf-8"))
    row_ds = {
        "engine": "datasketch 2.0 MinHashLSH (128p, 1T)",
        "median_s": res_ds["median_s"],
        "mib_per_s": round(size_mib / max(res_ds["median_s"], 1e-6), 2),
        "docs_per_s": round(n_total / max(res_ds["median_s"], 1e-6), 1),
        "peak_rss_mib": res_ds["peak_rss_mib"],
        "total_dups_caught": ds_stat["dups"],
        "injected_dups": 1000,
    }
    results.append(row_ds)
    print(
        f"  {row_ds['engine']:<34} {row_ds['median_s']:6.3f}s | {row_ds['mib_per_s']:7.2f} MiB/s | RSS {row_ds['peak_rss_mib']:6.1f} MiB | caught={row_ds['total_dups_caught']}/1000",
        flush=True,
    )

    return results


def run_track_c(tmp_dir: Path, shard_info: dict[str, Any], repeats: int) -> list[dict[str, Any]]:
    """Track C: Decontamination scaling across 100 / 1,000 / 10,000 benchmark items."""
    print("\n=== Track C: Benchmark Decontamination Scaling (10,000 EN docs) ===", flush=True)
    py = sys.executable
    script = str(Path(__file__).resolve())
    in_path = shard_info["en_path"]
    size_mib = shard_info["en_bytes"] / (1024.0 * 1024.0)
    results = []

    for n_items in (100, 1000, 10000):
        bf = tmp_dir / f"bench_{n_items}.txt"
        with bf.open("w", encoding="utf-8") as fout:
            for i in range(n_items):
                # Distinct 13-char prefix per item so naive substring scan tests all N patterns!
                fout.write(f"q{i:06d}_eval_item: evaluate invariant polynomial degree {i % 31} mod {1000 + i}.\n")

        # 1. combu-corpus O(L) rolling Rabin-Karp N-gram
        cmd_cc = [str(COMBU_BIN), "decontam-check", "--input", str(in_path), "--decontam", str(bf), "--ngram", "13"]
        res_cc = timed_runs(cmd_cc, repeats=repeats, warmup=1, allowed_rcs=(0, 3))
        results.append({
            "bench_items": n_items,
            "engine": "combu-corpus O(L) hash",
            "median_s": res_cc["median_s"],
            "mib_per_s": round(size_mib / max(res_cc["median_s"], 1e-6), 2),
        })

        # 2. Python O(L) hashed N-gram set
        cmd_py_h = [py, script, "--worker", "py_decontam", "--input", str(in_path), "--decontam", str(bf), "--ngram", "13", "--mode", "hashed"]
        res_py_h = timed_runs(cmd_py_h, repeats=max(1, repeats - 1), warmup=1)
        results.append({
            "bench_items": n_items,
            "engine": "Python O(L) n-gram set",
            "median_s": res_py_h["median_s"],
            "mib_per_s": round(size_mib / max(res_py_h["median_s"], 1e-6), 2),
        })

        # 3. Python naive substring scan (Mitsuse build_clean_dataset.py style; skip 10k if too slow, run 100 & 1000)
        if n_items <= 1000:
            cmd_py_n = [py, script, "--worker", "py_decontam", "--input", str(in_path), "--decontam", str(bf), "--ngram", "13", "--mode", "naive"]
            res_py_n = timed_runs(cmd_py_n, repeats=1, warmup=0)
            results.append({
                "bench_items": n_items,
                "engine": "Python O(L*|G|) naive scan",
                "median_s": res_py_n["median_s"],
                "mib_per_s": round(size_mib / max(res_py_n["median_s"], 1e-6), 2),
            })

        print(f"  bench={n_items:5d}: combu={res_cc['median_s']:.3f}s | py-hash={res_py_h['median_s']:.3f}s" + (f" | py-naive={res_py_n['median_s']:.3f}s" if n_items <= 1000 else ""), flush=True)

    return results


def run_track_d() -> dict[str, Any]:
    """Track D: Cold-start latency & binary footprint."""
    print("\n=== Track D: Cold-Start Latency & Footprint ===", flush=True)
    py = sys.executable

    def med_ms(cmd: list[str], n: int = 5) -> float:
        vals = []
        for _ in range(n):
            t0 = time.perf_counter()
            subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
            vals.append((time.perf_counter() - t0) * 1000.0)
        return round(statistics.median(vals), 2)

    out = {
        "combu_corpus_bin_kb": round(COMBU_BIN.stat().st_size / 1024.0, 1),
        "combu_corpus_cold_ms": med_ms([str(COMBU_BIN), "--help"]),
        "python_stdlib_cold_ms": med_ms([py, "-c", "import json, hashlib, unicodedata, re"]),
        "polars_import_ms": med_ms([py, "-c", "import polars"]),
        "datasets_import_ms": med_ms([py, "-c", "import datasets"]),
        "datatrove_import_ms": med_ms([py, "-c", "from datatrove.pipeline.filters import GopherQualityFilter, C4QualityFilter"]),
    }
    print(f"  {out}", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", type=str, default="")
    ap.add_argument("--input", type=str, default="")
    ap.add_argument("--out-dir", type=str, default="")
    ap.add_argument("--lang", type=str, default="en")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--decontam", type=str, default="")
    ap.add_argument("--ngram", type=int, default=13)
    ap.add_argument("--mode", type=str, default="hashed")
    ap.add_argument("--no-near", action="store_true")
    ap.add_argument("--en-docs", type=int, default=10000)
    ap.add_argument("--ja-docs", type=int, default=100000)
    ap.add_argument("--repeats", type=int, default=3)
    args = ap.parse_args()

    if args.worker:
        dispatch = {
            "mitsuse_python": worker_mitsuse_python,
            "datatrove": worker_datatrove,
            "hf_datasets": worker_hf_datasets,
            "polars": worker_polars,
            "datasketch_lsh": worker_datasketch_lsh,
            "py_decontam": worker_py_decontam,
        }
        dispatch[args.worker](args)
        return

    if not COMBU_BIN.exists():
        raise FileNotFoundError(f"Release binary not found: {COMBU_BIN}. Run `cargo build --release` first.")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    tmp_dir = REPO_ROOT / "benches" / "tmp"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    try:
        shard_info = prepare_shards(tmp_dir, args.en_docs, args.ja_docs)
        payload = {
            "environment": {
                "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
                "cpu": platform.processor(),
                "logical_cores": os.cpu_count(),
                "python": platform.python_version(),
                "combu_corpus_bin_kb": round(COMBU_BIN.stat().st_size / 1024.0, 1),
            },
            "shards": {
                "en_source": shard_info["en_source"],
                "en_docs": shard_info["en_docs"],
                "en_mib": round(shard_info["en_bytes"] / (1024.0 * 1024.0), 2),
                "ja_source": shard_info["ja_source"],
                "ja_docs": shard_info["ja_docs"],
                "ja_mib": round(shard_info["ja_bytes"] / (1024.0 * 1024.0), 2),
                "bench_source": shard_info["bench_source"],
            },
            "track_a_e2e": run_track_a(tmp_dir, shard_info, args.repeats),
            "track_b_near_dedup": run_track_b(tmp_dir, shard_info, args.repeats),
            "track_c_decontam": run_track_c(tmp_dir, shard_info, args.repeats),
            "track_d_cold_start": run_track_d(),
        }
        RESULTS_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\n[DONE] Wrote benchmark results -> {RESULTS_JSON}", flush=True)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
