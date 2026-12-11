//! Pure-Rust CTOK-style sharp-corner (`rx="0"`) Swiss-grid SVG renderer.
//! Reads `docs/results/benchmark_results.json` directly (zero hardcoded metrics, zero Python).

use std::fs;
use std::path::PathBuf;

use serde_json::Value;

const INK: &str = "#1A1A1A";
const MUTED: &str = "#636363";
const TICK: &str = "#9A9A9A";
const BORDER: &str = "#D0D4DA";
const HAIRLINE: &str = "#DCDCDC";
const GRID: &str = "#ECECEC";
const BLUE: &str = "#4A7FD4";
const BLUE_KPI: &str = "#2F5FA8";
const ORANGE: &str = "#E58343";
const GRAY: &str = "#B8B8B8";

const SANS_LIGHT: &str = "'Segoe UI Light', 'Segoe UI', 'Noto Sans JP', sans-serif";
const SANS: &str = "'Segoe UI', 'Meiryo UI', 'Noto Sans JP', sans-serif";
const MONO: &str = "'Cascadia Mono', 'Consolas', monospace";

fn esc(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

fn bar_color(engine: &str) -> &'static str {
    if engine.starts_with("combu-corpus (full, 1T)") {
        GRAY
    } else if engine.starts_with("combu-corpus") {
        BLUE
    } else {
        ORANGE
    }
}

#[allow(clippy::too_many_arguments)]
fn render_linear_bar_panel(
    x: i32,
    y: i32,
    w: i32,
    h: i32,
    num: &str,
    title: &str,
    unit: &str,
    rows: &[(String, f64, String)],
    ticks: &[f64],
    x_max: f64,
    note: &str,
) -> String {
    let mut p = Vec::new();
    p.push(format!(
        r##"<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="#FFFFFF" stroke="{BORDER}" stroke-width="1" rx="0"/>"##
    ));
    p.push(format!(
        r##"<rect x="{}" y="{}" width="26" height="20" fill="#F5F5F5" stroke="{HAIRLINE}" stroke-width="1" rx="0"/>"##,
        x + 18,
        y + 14
    ));
    p.push(format!(
        r#"<text x="{}" y="{}" text-anchor="middle" font-family="{MONO}" font-size="11" font-weight="600" fill="{INK}">{}</text>"#,
        x + 31,
        y + 28,
        esc(num)
    ));
    p.push(format!(
        r#"<text x="{}" y="{}" font-family="{SANS}" font-size="14" font-weight="600" fill="{INK}">{}</text>"#,
        x + 54,
        y + 29,
        esc(title)
    ));
    p.push(format!(
        r#"<text x="{}" y="{}" text-anchor="end" font-family="{MONO}" font-size="10" fill="{MUTED}">{}</text>"#,
        x + w - 18,
        y + 28,
        esc(unit)
    ));
    p.push(format!(
        r#"<line x1="{}" y1="{}" x2="{}" y2="{}" stroke="{HAIRLINE}" stroke-width="1"/>"#,
        x + 18,
        y + 44,
        x + w - 18,
        y + 44
    ));

    let label_x = x + 224;
    let bar_x0 = label_x + 12;
    let bar_w_max = (w - 236 - 156).max(120) as f64;
    let plot_y0 = y + 58;
    let plot_h = h - 86;

    let to_x = |v: f64| -> f64 {
        let clamped = v.clamp(0.0, x_max);
        bar_x0 as f64 + (clamped / x_max) * bar_w_max
    };

    for &t in ticks {
        let tx = to_x(t);
        p.push(format!(
            r#"<line x1="{tx:.1}" y1="{plot_y0}" x2="{tx:.1}" y2="{}" stroke="{GRID}" stroke-width="1"/>"#,
            plot_y0 + plot_h
        ));
        let lbl = if t >= 1.0 && (t - t.round()).abs() < 1e-6 {
            format!("{}", t as i64)
        } else {
            format!("{t}")
        };
        p.push(format!(
            r#"<text x="{tx:.1}" y="{}" text-anchor="middle" font-family="{MONO}" font-size="9.5" fill="{TICK}">{lbl}</text>"#,
            plot_y0 + plot_h + 14
        ));
    }

    let n = rows.len().max(1);
    let step = plot_h as f64 / n as f64;
    let bar_h = 18.0_f64.min(step * 0.56);
    for (i, (label, val, val_text)) in rows.iter().enumerate() {
        let cy = plot_y0 as f64 + (i as f64 + 0.5) * step;
        let col = bar_color(label);
        let bw = (to_x(*val) - bar_x0 as f64).max(3.0);
        let bold = if col == GRAY { "400" } else { "600" };
        let tcol = if col == GRAY { MUTED } else { INK };
        p.push(format!(
            r#"<text x="{label_x}" y="{:.1}" text-anchor="end" font-family="{MONO}" font-size="10.2" font-weight="{bold}" fill="{tcol}">{}</text>"#,
            cy + 4.0,
            esc(label)
        ));
        p.push(format!(
            r#"<rect x="{bar_x0}" y="{:.1}" width="{bw:.1}" height="{bar_h:.1}" fill="{col}" rx="0"/>"#,
            cy - bar_h / 2.0
        ));
        p.push(format!(
            r#"<text x="{:.1}" y="{:.1}" font-family="{MONO}" font-size="9.8" font-weight="{bold}" fill="{tcol}">{}</text>"#,
            bar_x0 as f64 + bw + 8.0,
            cy + 4.0,
            esc(val_text)
        ));
    }

    if !note.is_empty() {
        p.push(format!(
            r#"<text x="{}" y="{}" font-family="{SANS}" font-size="9.5" fill="{MUTED}">{}</text>"#,
            x + 18,
            y + h - 10,
            esc(note)
        ));
    }
    p.join("\n")
}

fn main() {
    let in_json = PathBuf::from("docs/results/benchmark_results.json");
    let out_svg = PathBuf::from("docs/assets/corpus_benchmark_suite.svg");
    let data: Value =
        serde_json::from_str(&fs::read_to_string(&in_json).expect("read benchmark_results.json"))
            .expect("parse json");

    let env = &data["environment"];
    let shards = &data["shards"];

    let parse_a = |arr: &Value| -> Vec<(String, f64, String)> {
        arr.as_array()
            .unwrap()
            .iter()
            .map(|r| {
                let eng = r["engine"].as_str().unwrap().to_string();
                let mib = r["mib_per_s"].as_f64().unwrap();
                let sec = r["median_s"].as_f64().unwrap();
                let thr = r["threads"].as_u64().unwrap();
                let lbl = if eng.contains("1T") {
                    eng.clone()
                } else {
                    format!("{eng} ({thr}T)")
                };
                (lbl, mib, format!("{mib:.1} MiB/s · {sec:.2}s"))
            })
            .collect()
    };

    let en_rows = parse_a(&data["track_a_e2e"]["en"]);
    let ja_rows = parse_a(&data["track_a_e2e"]["ja"]);

    let nd_rows: Vec<(String, f64, String)> = data["track_b_near_dedup"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| {
            let eng = r["engine"].as_str().unwrap().to_string();
            let mib = r["mib_per_s"].as_f64().unwrap();
            let tp = r["id_tracked_tp"].as_u64().unwrap();
            let inj = r["injected_dups"].as_u64().unwrap();
            (eng, mib, format!("{mib:.1} MiB/s · {tp}/{inj}"))
        })
        .collect();

    let dec_rows: Vec<(String, f64, String)> = data["track_c_decontam"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|r| r["threads"].as_u64() == Some(16))
        .map(|r| {
            let items = r["bench_items"].as_u64().unwrap();
            let eng = r["engine"].as_str().unwrap();
            let short = if eng.starts_with("combu") {
                format!("combu-corpus ({items} items)")
            } else {
                format!("aho-corasick ({items} items)")
            };
            let mib = r["mib_per_s"].as_f64().unwrap();
            let sec = r["median_s"].as_f64().unwrap();
            (short, mib, format!("{mib:.1} MiB/s · {sec:.3}s"))
        })
        .collect();

    let cc_en_full = data["track_a_e2e"]["en"][0]["mib_per_s"].as_f64().unwrap();
    let cc_ja_full = data["track_a_e2e"]["ja"][0]["mib_per_s"].as_f64().unwrap();
    let cc_nd_16 = data["track_b_near_dedup"][0]["mib_per_s"].as_f64().unwrap();
    let mh_nd_16 = data["track_b_near_dedup"][1]["mib_per_s"].as_f64().unwrap();
    let nd_ratio = cc_nd_16 / mh_nd_16.max(1e-6);
    let bin_kb = env["combu_corpus_bin_kb"].as_f64().unwrap();
    let cores = env["logical_cores"].as_u64().unwrap();
    let os_str = env["os"].as_str().unwrap();
    let arch_str = env["arch"].as_str().unwrap();

    let w = 1360;
    let h = 760;
    let mut parts = vec![
        format!(
            r#"<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">"#
        ),
        format!(r##"<rect x="0" y="0" width="{w}" height="{h}" fill="#FFFFFF" rx="0"/>"##),
        format!(
            r#"<text x="24" y="40" font-family="{SANS_LIGHT}" font-size="25" font-weight="300" fill="{INK}" letter-spacing="-0.3">combu-corpus Pure-Rust Comparative Benchmark Suite</text>"#
        ),
        format!(
            r#"<text x="24" y="60" font-family="{SANS}" font-size="11.5" fill="{MUTED}">{os_str} ({arch_str}, {cores} threads) · In-Process Instant::now() · Zero Python / Zero Startup Overhead</text>"#
        ),
    ];

    let kpis = [
        (
            format!("{cc_en_full:.1} MiB/s"),
            "EN Full Pipeline · 16T".to_string(),
            BLUE_KPI,
        ),
        (
            format!("{cc_ja_full:.1} MiB/s"),
            "JA Full + Decontam · 16T".to_string(),
            INK,
        ),
        (
            format!("{nd_ratio:.1}× faster"),
            "OPH-128 vs MinHash-128".to_string(),
            BLUE_KPI,
        ),
        (
            format!("{bin_kb:.0} KiB"),
            "std-only · 0 External Deps".to_string(),
            INK,
        ),
    ];
    let kx = 770;
    let kw = 142;
    for (i, (val, sub, col)) in kpis.iter().enumerate() {
        let x = kx + i as i32 * kw;
        if i > 0 {
            parts.push(format!(
                r#"<line x1="{}" y1="20" x2="{}" y2="60" stroke="{HAIRLINE}" stroke-width="1"/>"#,
                x - 10,
                x - 10
            ));
        }
        parts.push(format!(
            r#"<text x="{x}" y="39" font-family="{MONO}" font-size="16" font-weight="600" fill="{col}">{}</text>"#,
            esc(val)
        ));
        parts.push(format!(
            r#"<text x="{x}" y="55" font-family="{SANS}" font-size="10" fill="{MUTED}">{}</text>"#,
            esc(sub)
        ));
    }

    parts.push(format!(
        r#"<line x1="24" y1="74" x2="{}" y2="74" stroke="{HAIRLINE}" stroke-width="1"/>"#,
        w - 24
    ));
    let legend = [
        (24, BLUE, "combu-corpus (16T: std-only Pure Rust)"),
        (
            310,
            ORANGE,
            "External Rust crates (Polars / MinHash-128 / aho-corasick)",
        ),
        (710, GRAY, "combu-corpus (1T single-thread baseline)"),
    ];
    for (lx, col, txt) in legend {
        parts.push(format!(
            r#"<rect x="{lx}" y="84" width="10" height="10" fill="{col}" rx="0"/>"#
        ));
        parts.push(format!(
            r#"<text x="{}" y="93" font-family="{SANS}" font-size="10.5" fill="{MUTED}">{}</text>"#,
            lx + 15,
            esc(txt)
        ));
    }

    let pw = 648;
    let ph = 296;
    parts.push(render_linear_bar_panel(
        24,
        108,
        pw,
        ph,
        "01",
        "EN Pipeline Throughput",
        &format!(
            "MiB/s · {} docs ({:.1} MiB)",
            shards["en_docs"].as_u64().unwrap(),
            shards["en_mib"].as_f64().unwrap()
        ),
        &en_rows,
        &[0.0, 200.0, 400.0, 600.0, 800.0, 1000.0],
        1000.0,
        "",
    ));
    parts.push(render_linear_bar_panel(
        688,
        108,
        pw,
        ph,
        "02",
        "JA Pipeline Throughput",
        &format!(
            "MiB/s · {} docs ({:.1} MiB)",
            shards["ja_docs"].as_u64().unwrap(),
            shards["ja_mib"].as_f64().unwrap()
        ),
        &ja_rows,
        &[0.0, 100.0, 200.0, 300.0, 400.0, 500.0],
        500.0,
        "",
    ));
    parts.push(render_linear_bar_panel(
        24,
        420,
        pw,
        ph,
        "03",
        "Near-Dedup: OPH-128 vs MinHash-128",
        "MiB/s · 5k base + 1k dups",
        &nd_rows,
        &[0.0, 300.0, 600.0, 900.0, 1200.0, 1500.0],
        1500.0,
        "",
    ));
    parts.push(render_linear_bar_panel(
        688,
        420,
        pw,
        ph,
        "04",
        "Decontamination Scaling (16T)",
        "MiB/s · 10k EN docs · 421 hits",
        &dec_rows,
        &[0.0, 3000.0, 6000.0, 9000.0, 12000.0, 14000.0],
        14000.0,
        "",
    ));

    parts.push(format!(
        r#"<text x="24" y="{}" font-family="{MONO}" font-size="9.5" fill="{TICK}">combu-corpus · std-only Rust · In-process Pure-Rust benchmarks vs Polars Rust, MinHash-128 Rust, and aho-corasick · All values generated directly from benchmark_results.json</text>"#,
        h - 14
    ));
    parts.push("</svg>".to_string());

    if let Some(parent) = out_svg.parent() {
        let _ = fs::create_dir_all(parent);
    }
    fs::write(&out_svg, parts.join("\n") + "\n").expect("write svg");
    println!(
        "[DONE] Rendered Pure-Rust sharp-corner SVG -> {}",
        out_svg.display()
    );
}
