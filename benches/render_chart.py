#!/usr/bin/env python3
"""Render clean SVG comparative benchmark charts from `docs/results/benchmark_results.json`."""

from __future__ import annotations

import html
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_JSON = REPO_ROOT / "docs" / "results" / "benchmark_results.json"
OUT_SVG = REPO_ROOT / "docs" / "assets" / "corpus_benchmark_suite.svg"


def bar_color(engine: str) -> str:
    if engine.startswith("combu-corpus"):
        return "#1E6B7B" if "16T" in engine else ("#2F8EA1" if "4T" in engine else "#4CA8B9")
    if "Polars" in engine:
        return "#5B6B7C"
    if "datatrove" in engine:
        return "#B06D3B"
    if "datasets" in engine:
        return "#C78E45"
    if "datasketch" in engine:
        return "#8A5A7E"
    return "#8E99A4"


def render_panel(
    x0: int,
    y0: int,
    w: int,
    h: int,
    title: str,
    subtitle: str,
    rows: list[tuple[str, float, str]],
    unit: str,
) -> str:
    parts = [
        f'<rect x="{x0}" y="{y0}" width="{w}" height="{h}" rx="10" fill="#FFFFFF" stroke="#D9E2E8" stroke-width="1.2"/>',
        f'<text x="{x0 + 20}" y="{y0 + 30}" font-size="15" font-weight="700" fill="#182D36">{html.escape(title)}</text>',
        f'<text x="{x0 + 20}" y="{y0 + 48}" font-size="11.5" fill="#5A6E78">{html.escape(subtitle)}</text>',
    ]
    if not rows:
        return "\n".join(parts)

    max_v = max(v for _, v, _ in rows) or 1.0
    label_w = 240
    bar_max_w = w - label_w - 155
    row_h = min(30, max(22, (h - 76) // max(len(rows), 1)))
    start_y = y0 + 66

    for idx, (label, val, note) in enumerate(rows):
        ry = start_y + idx * row_h
        bw = max(3.0, (val / max_v) * bar_max_w)
        col = bar_color(label)
        bold = "700" if label.startswith("combu-corpus") else "500"
        parts.append(
            f'<text x="{x0 + 20}" y="{ry + 14}" font-size="11.5" font-weight="{bold}" fill="#1E2F38">{html.escape(label)}</text>'
        )
        parts.append(
            f'<rect x="{x0 + label_w}" y="{ry + 2}" width="{bw:.1f}" height="16" rx="4" fill="{col}"/>'
        )
        val_txt = f"{val:.1f} {unit}" + (f" ({note})" if note else "")
        parts.append(
            f'<text x="{x0 + label_w + bw + 8:.1f}" y="{ry + 14}" font-size="11" font-weight="{bold}" fill="#182D36">{html.escape(val_txt)}</text>'
        )
    return "\n".join(parts)


def main() -> None:
    data = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
    OUT_SVG.parent.mkdir(parents=True, exist_ok=True)

    en_rows = [
        (r["engine"], r["mib_per_s"], f"{r['peak_rss_mib']:.0f} MiB")
        for r in data["track_a_e2e"]["en"]
        if "mib_per_s" in r
    ]
    ja_rows = [
        (r["engine"], r["mib_per_s"], f"{r['peak_rss_mib']:.0f} MiB")
        for r in data["track_a_e2e"]["ja"]
        if "mib_per_s" in r
    ]
    nd_rows = [
        (r["engine"], r["mib_per_s"], f"{r['total_dups_caught']}/{r['injected_dups']}")
        for r in data["track_b_near_dedup"]
    ]
    dc_rows = [
        (f"{r['engine']} ({r['bench_items']}q)", r["mib_per_s"], f"{r['median_s']:.2f}s")
        for r in data["track_c_decontam"]
        if r["bench_items"] in (1000, 10000)
    ]

    W, H = 1280, 740
    en_sh = data["shards"]["en_mib"]
    ja_sh = data["shards"]["ja_mib"]
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="Segoe UI, Inter, system-ui, sans-serif">',
        f'<rect width="{W}" height="{H}" fill="#F4F7F9"/>',
        '<text x="28" y="38" font-size="21" font-weight="800" fill="#13252D">combu-corpus Comparative Benchmark Suite</text>',
        f'<text x="28" y="58" font-size="12.5" fill="#4E646F">Pure-Rust (std-only) vs Polars, Hugging Face datatrove / datasets, datasketch &amp; Python stdlib | {html.escape(data["environment"]["os"])} ({data["environment"]["logical_cores"]} logical cores)</text>',
        render_panel(28, 76, 606, 336, "Track A1: EN FineWeb-Edu Pipeline Throughput", f"Input: {data['shards']['en_docs']:,} docs ({en_sh:.2f} MiB JSONL) | higher MiB/s is faster", en_rows, "MiB/s"),
        render_panel(646, 76, 606, 336, "Track A2: JA Wikipedia Pipeline Throughput", f"Input: {data['shards']['ja_docs']:,} docs ({ja_sh:.2f} MiB JSONL) + AJIMEE decontam | higher is faster", ja_rows, "MiB/s"),
        render_panel(28, 428, 606, 286, "Track B: Near-Duplicate Detection (5k + 1k dups)", "combu-corpus SimHash 4-band LSH vs datasketch MinHash LSH (128 perm)", nd_rows, "MiB/s"),
        render_panel(646, 428, 606, 286, "Track C: Benchmark Decontamination Scaling", "10k FineWeb-Edu docs scanned against 1,000 / 10,000 benchmark items", dc_rows, "MiB/s"),
        "</svg>",
    ]
    OUT_SVG.write_text("\n".join(svg), encoding="utf-8")
    print(f"[DONE] Rendered SVG -> {OUT_SVG}")


if __name__ == "__main__":
    main()
