#!/usr/bin/env python3
"""Render CTOK-style sharp-corner (rx=0) 2x2 benchmark SVG from `docs/results/benchmark_results.json`.

Inherits the exact Swiss-grid visual grammar of `combu-tokenizer/docs/assets/ctok_benchmark_suite.svg`:
  - Pure white `#FFFFFF` canvas, strict `rx="0"` 90-degree corners everywhere
  - Crisp 1px `#D0D4DA` panel borders, `#DCDCDC` header/KPI hairlines, `#ECECEC` vertical gridlines
  - Brand colors: `#4A7FD4` / `#2F5FA8` (combu-corpus blue), `#E58343` (highlighted rival orange),
    `#B8B8B8` (secondary rival gray)
  - Light sans-serif headings + tabular monospace (`Cascadia Mono`, `Consolas`) data labels
"""

from __future__ import annotations

import html
import json
import math
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_JSON = REPO_ROOT / "docs" / "results" / "benchmark_results.json"
OUT_SVG = REPO_ROOT / "docs" / "assets" / "corpus_benchmark_suite.svg"

SANS_LIGHT = "'Segoe UI Light', 'Segoe UI', 'Noto Sans JP', sans-serif"
SANS = "'Segoe UI', 'Meiryo UI', 'Noto Sans JP', sans-serif"
MONO = "'Cascadia Mono', 'Consolas', monospace"

BLUE = "#4A7FD4"
BLUE_KPI = "#2F5FA8"
ORANGE = "#E58343"
GRAY = "#B8B8B8"
INK = "#1A1A1A"
MUTED = "#636363"
TICK = "#9A9A9A"
BORDER = "#D0D4DA"
HAIRLINE = "#DCDCDC"
GRID = "#ECECEC"
BADGE_BG = "#F5F5F5"


def color_for(engine: str) -> str:
    if engine == "combu-corpus":
        return BLUE
    if engine in ("Polars 2.2", "HF datatrove 0.10", "datasketch 2.0"):
        return ORANGE
    return GRAY


def is_bold(engine: str) -> bool:
    return engine in ("combu-corpus", "Polars 2.2", "HF datatrove 0.10", "datasketch 2.0")


def render_log_bar_panel(
    x0: int,
    y0: int,
    w: int,
    h: int,
    badge: str,
    title: str,
    unit_tag: str,
    rows: list[tuple[str, float, str]],
    ticks: list[float],
    log_min: float,
    log_max: float,
    subtitle_note: str = "",
) -> str:
    p: list[str] = []
    p.append(f'<rect x="{x0}" y="{y0}" width="{w}" height="{h}" fill="#FFFFFF" stroke="{BORDER}" stroke-width="1" rx="0"/>')
    p.append(f'<rect x="{x0 + 18}" y="{y0 + 14}" width="26" height="20" fill="{BADGE_BG}" stroke="{HAIRLINE}" stroke-width="1" rx="0"/>')
    p.append(f'<text x="{x0 + 31}" y="{y0 + 28}" text-anchor="middle" font-family="{MONO}" font-size="11" font-weight="600" fill="{INK}">{badge}</text>')
    p.append(f'<text x="{x0 + 54}" y="{y0 + 29}" font-family="{SANS}" font-size="14" font-weight="600" fill="{INK}">{html.escape(title)}</text>')
    p.append(f'<text x="{x0 + w - 18}" y="{y0 + 28}" text-anchor="end" font-family="{MONO}" font-size="10" fill="{MUTED}">{html.escape(unit_tag)}</text>')
    p.append(f'<line x1="{x0 + 18}" y1="{y0 + 44}" x2="{x0 + w - 18}" y2="{y0 + 44}" stroke="{HAIRLINE}" stroke-width="1"/>')

    plot_x = x0 + 158
    plot_w = w - 158 - 172
    plot_top = y0 + 58
    plot_bot = y0 + h - (42 if subtitle_note else 30)

    def x_for(v: float) -> float:
        lv = math.log10(max(v, log_min))
        frac = (lv - math.log10(log_min)) / (math.log10(log_max) - math.log10(log_min))
        return plot_x + max(0.0, min(1.0, frac)) * plot_w

    for tk in ticks:
        tx = x_for(tk)
        p.append(f'<line x1="{tx:.1f}" y1="{plot_top}" x2="{tx:.1f}" y2="{plot_bot}" stroke="{GRID}" stroke-width="1"/>')
        p.append(f'<text x="{tx:.1f}" y="{plot_bot + 14}" text-anchor="middle" font-family="{MONO}" font-size="9.5" fill="{TICK}">{tk:g}</text>')

    n = max(len(rows), 1)
    avail_h = plot_bot - plot_top - 12
    step = min(46, avail_h / n)
    bar_h = min(18, step * 0.44)
    start_y = plot_top + (avail_h - step * n) / 2.0 + 6

    for idx, (engine, val, val_label) in enumerate(rows):
        cy = start_y + idx * step + step / 2.0
        bx = x_for(val)
        bw = max(3.0, bx - plot_x)
        col = color_for(engine)
        fw = "600" if is_bold(engine) else "400"
        tcol = INK if is_bold(engine) else MUTED

        p.append(f'<text x="{plot_x - 12}" y="{cy + 4:.1f}" text-anchor="end" font-family="{MONO}" font-size="11" font-weight="{fw}" fill="{tcol}">{html.escape(engine)}</text>')
        p.append(f'<rect x="{plot_x}" y="{cy - bar_h / 2.0:.1f}" width="{bw:.1f}" height="{bar_h:.1f}" fill="{col}" rx="0"/>')
        p.append(f'<text x="{plot_x + bw + 8:.1f}" y="{cy + 4:.1f}" font-family="{MONO}" font-size="10" font-weight="{fw}" fill="{tcol}">{html.escape(val_label)}</text>')

    if subtitle_note:
        p.append(f'<text x="{x0 + 18}" y="{y0 + h - 10}" font-family="{SANS}" font-size="9.5" fill="{MUTED}">{html.escape(subtitle_note)}</text>')

    return "\n".join(p)


def main() -> None:
    data = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
    OUT_SVG.parent.mkdir(parents=True, exist_ok=True)

    en_list = data["track_a_e2e"]["en"]
    ja_list = data["track_a_e2e"]["ja"]
    nd_list = data["track_b_near_dedup"]
    cs_list = data["track_d_cold_start"]

    cc_en = next(r for r in en_list if r["engine"] == "combu-corpus")
    cc_ja = next(r for r in ja_list if r["engine"] == "combu-corpus")
    cc_nd = next(r for r in nd_list if r["engine"] == "combu-corpus")
    ds_nd = next(r for r in nd_list if r["engine"] == "datasketch 2.0")
    cc_cs = next(r for r in cs_list if r["engine"] == "combu-corpus")
    nd_speedup = cc_nd["mib_per_s"] / max(ds_nd["mib_per_s"], 1e-6)

    en_rows = [(r["engine"], r["mib_per_s"], f"{r['mib_per_s']:.1f} MiB/s · {r['peak_rss_mib']:.0f} MiB") for r in en_list]
    ja_rows = [
        (
            r["engine"],
            r["mib_per_s"],
            f"{r['mib_per_s']:.1f} MiB/s · kept={r['kept_docs']}" if r["engine"] == "HF datatrove 0.10" else f"{r['mib_per_s']:.1f} MiB/s · {r['peak_rss_mib']:.0f} MiB",
        )
        for r in ja_list
    ]
    nd_rows = [(r["engine"], r["mib_per_s"], f"{r['mib_per_s']:.1f} MiB/s · {r['total_dups_caught']}/{r['injected_dups']}") for r in nd_list]
    cs_rows = [(r["engine"], r["cold_ms"], f"{r['cold_ms']:.1f} ms") for r in cs_list]

    W, H = 1280, 740
    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        f'<rect x="0" y="0" width="{W}" height="{H}" fill="#FFFFFF" rx="0"/>',
        f'<text x="24" y="40" font-family="{SANS_LIGHT}" font-size="25" font-weight="300" fill="{INK}" letter-spacing="-0.3">combu-corpus Comparative Benchmark Suite</text>',
        f'<text x="24" y="60" font-family="{SANS}" font-size="11.5" fill="{MUTED}">Ryzen 9 9950X · {html.escape(data["environment"]["os"])} · Pure-Rust (std-only) vs Polars, HF datasets, HF datatrove &amp; datasketch</text>',
    ]

    kpis = [
        (f"{cc_en['mib_per_s']:.1f} MiB/s", "EN Full Pipeline · 16T", BLUE_KPI),
        (f"{cc_ja['mib_per_s']:.1f} MiB/s", "JA + AJIMEE Decontam", INK),
        (f"{nd_speedup:.0f}× faster", "Near-Dedup vs datasketch", BLUE_KPI),
        (f"{cc_cs['cold_ms']:.1f} ms", f"{data['environment']['combu_corpus_bin_kb']:.0f} KiB · 0 Deps", INK),
    ]
    kx = 710
    kw = 136
    for i, (val, sub, col) in enumerate(kpis):
        x = kx + i * kw
        if i > 0:
            parts.append(f'<line x1="{x - 10}" y1="20" x2="{x - 10}" y2="60" stroke="{HAIRLINE}" stroke-width="1"/>')
        parts.append(f'<text x="{x}" y="39" font-family="{MONO}" font-size="16" font-weight="600" fill="{col}">{html.escape(val)}</text>')
        parts.append(f'<text x="{x}" y="55" font-family="{SANS}" font-size="10" fill="{MUTED}">{html.escape(sub)}</text>')

    parts.append(f'<line x1="24" y1="74" x2="{W - 24}" y2="74" stroke="{HAIRLINE}" stroke-width="1"/>')
    legend = [
        (24, BLUE, "combu-corpus (full pipeline: norm + clean + quality + decontam + SHA-256 + OPH-64 MinHash LSH)"),
        (600, ORANGE, "Polars / HF datatrove / datasketch"),
        (826, GRAY, "HF datasets"),
    ]
    for lx, col, txt in legend:
        parts.append(f'<rect x="{lx}" y="84" width="10" height="10" fill="{col}" rx="0"/>')
        parts.append(f'<text x="{lx + 15}" y="93" font-family="{SANS}" font-size="10.5" fill="{MUTED}">{html.escape(txt)}</text>')

    pw, ph = 608, 286
    parts.append(
        render_log_bar_panel(
            24, 108, pw, ph, "01",
            "EN FineWeb-Edu Pipeline Throughput (log)",
            f"MiB/s · {data['shards']['en_docs']:,} docs ({data['shards']['en_mib']:.1f} MiB)",
            en_rows, [1, 2, 5, 10, 20, 50, 100, 250], 1.0, 300.0,
            subtitle_note="Higher is faster. Polars/datasets: filter+exact only; datatrove: filter only; combu-corpus: full pipeline.",
        )
    )
    parts.append(
        render_log_bar_panel(
            648, 108, pw, ph, "02",
            "JA Wikipedia Pipeline Throughput (log)",
            f"MiB/s · {data['shards']['ja_docs']:,} docs ({data['shards']['ja_mib']:.1f} MiB)",
            ja_rows, [1, 2, 5, 10, 20, 50, 100], 1.0, 120.0,
            subtitle_note="Higher is faster. datatrove rejects 99.998% of unsegmented JA (kept=2) without SpaCy/Sudachi.",
        )
    )
    nd_cc_caught = cc_nd.get("total_dups_caught", 0)
    nd_ds_caught = ds_nd.get("total_dups_caught", 0)
    nd_inj = cc_nd.get("injected_dups", 1000)
    parts.append(
        render_log_bar_panel(
            24, 412, pw, ph, "03",
            "Near-Duplicate Detection Throughput (log)",
            "MiB/s · 5k docs + 1k dups",
            nd_rows, [0.5, 1, 5, 10, 50, 100, 200], 0.4, 260.0,
            subtitle_note=f"Higher is faster. combu-corpus OPH-64 MinHash LSH ({nd_cc_caught}/{nd_inj}, F1 99.9%) vs datasketch ({nd_ds_caught}/{nd_inj}).",
        )
    )
    cc_bin_note = cc_cs.get("note", "std-only bin")
    parts.append(
        render_log_bar_panel(
            648, 412, pw, ph, "04",
            "Cold-Start / Import Latency (log)",
            "ms · lower is better",
            cs_rows, [5, 10, 50, 100, 500, 1000, 2000], 3.0, 2000.0,
            subtitle_note=f"Lower is better. Median of 5 cold CLI/import invocations; combu-corpus is a single {cc_bin_note} (0 deps).",
        )
    )

    parts.append(
        f'<text x="24" y="{H - 14}" font-family="{MONO}" font-size="9.5" fill="{TICK}">combu-corpus · std-only Rust · Safe CJK-Variant Norm + SHA-256 + Densified OPH-64 MinHash LSH + O(L) Rabin-Karp Decontam · FineWeb-Edu · JA Wiki · AJIMEE-Bench v2</text>'
    )
    parts.append("</svg>")

    OUT_SVG.write_text("\n".join(parts), encoding="utf-8")
    print(f"[DONE] Rendered sharp-corner CTOK-style SVG -> {OUT_SVG}")


if __name__ == "__main__":
    main()
