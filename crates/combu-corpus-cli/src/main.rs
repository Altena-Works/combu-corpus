//! `combu-corpus` — Zero-dependency Pure-Rust CLI for raw text -> clean JSONL preprocessing
//! before `combu-tokenizer` (`ctok train` / `pack_corpus_ctok`) & `taimatsu`.

use std::path::PathBuf;
use std::process;

use combu_corpus::clean::CleanConfig;
use combu_corpus::io::{collect_input_files, TxtSplitMode};
use combu_corpus::normalize::NormMode;
use combu_corpus::quality::{QualityConfig, QualityProfile};
use combu_corpus::split::{mix_corpora, MixConfig, MixSource};
use combu_corpus::{run_clean_pipeline, run_decontam_audit, run_inspect, PipelineConfig};

fn usage() -> ! {
    eprintln!(
        "combu-corpus — Pure-Rust Raw Text -> Clean JSONL Pipeline (pre-combu-tokenizer)\n\
         \n\
         Subcommands:\n\
           combu-corpus clean --input <file|dir[,...]> --out-dir <dir> [OPTIONS]\n\
             --profile <auto|general-en|general-ja|combu-ime-ja|code>  (default: auto)\n\
             --norm <raw|safe|compat>            Unicode normalization (default: safe; preserves CJK variants)\n\
             --txt-split <lines|paragraphs|whole> How to split .txt files (default: lines)\n\
             --json-field <key>                  JSONL field to read (default: text)\n\
             --join-lc-ex                        Join JSONL `lc` + `ex` fields\n\
             --wiki-clean                        Strip Wikipedia headings/tables/long parens\n\
             --redact-pii                        Redact emails & IPv4 addresses\n\
             --strip-urls                        Strip URLs inline instead of rejecting\n\
             --no-boilerplate                    Disable EN/JA boilerplate line removal\n\
             --no-html-strip                     Disable HTML tag/entity cleanup\n\
             --min-chars <N> / --max-chars <N>   Override length bounds\n\
             --min-ja-ratio <F>                  Override minimum Japanese char ratio\n\
             --max-rep-ratio <F>                 Override N-gram repetition ceiling\n\
             --require-kanji                     Require at least 1 kanji per document\n\
             --no-exact-dedup                    Disable SHA-256 exact dedup\n\
             --no-near-dedup                     Disable 64-bit SimHash LSH near-dedup\n\
             --simhash-hamming <0..3>            Max SimHash Hamming distance (default: 3)\n\
             --decontam <file[,file2,...]>       Benchmark files (.txt/.tsv/.jsonl/.json) to exclude\n\
             --decontam-ngram <N>                Decontamination char N-gram length (default: 13)\n\
             --val-ratio <F>                     Held-out validation ratio (default: 0.01)\n\
             --max-val-docs <N>                  Cap validation docs (default: 2000; 0 = unlimited)\n\
             --group-chars <N>                   Group short docs into ~N-char paragraphs\n\
             --split-sentences-lc <N>            Combu IME mode: split sentences with N-char left_context\n\
             --source-label <name>               Override `src` metadata tag\n\
             --threads <N>                       Worker threads (default: 1; bit-identical output at any N)\n\
             --max-docs <N>                      Stop after reading N raw docs\n\
         \n\
           combu-corpus mix --source <name:weight:path> [--source ...] --out <file.jsonl> [OPTIONS]\n\
             --manifest <file.json>              Write mix statistics manifest\n\
             --max-docs <N> / --max-chars <N>    Budget stop condition\n\
             --seed <N>                          Deterministic RNG seed (default: 42)\n\
             --wrap                              Allow epoch wrap-around on shorter sources\n\
         \n\
           combu-corpus decontam-check --input <file|dir> --decontam <file[,...]> [--ngram 13] [--json-field text]\n\
         \n\
           combu-corpus inspect --input <file|dir> [--txt-split lines|paragraphs|whole] [--json-field text] [--max-docs N]\n"
    );
    process::exit(2);
}

fn get_arg(args: &[String], flag: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
}

fn get_all_args(args: &[String], flag: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut i = 0;
    while i + 1 < args.len() {
        if args[i] == flag {
            out.push(args[i + 1].clone());
            i += 2;
        } else {
            i += 1;
        }
    }
    out
}

fn has_flag(args: &[String], flag: &str) -> bool {
    args.iter().any(|a| a == flag)
}

fn parse_path_list(specs: &[String]) -> Vec<PathBuf> {
    let mut out = Vec::new();
    for s in specs {
        for part in s.split(',') {
            let t = part.trim();
            if !t.is_empty() {
                out.push(PathBuf::from(t));
            }
        }
    }
    out
}

fn cmd_clean(args: &[String]) {
    let input_spec = get_arg(args, "--input").unwrap_or_else(|| usage());
    let out_dir = PathBuf::from(get_arg(args, "--out-dir").unwrap_or_else(|| usage()));
    let inputs = collect_input_files(&input_spec);
    if inputs.is_empty() {
        eprintln!("Error: no .txt/.jsonl/.ndjson files found for --input '{input_spec}'");
        process::exit(1);
    }

    let profile = get_arg(args, "--profile")
        .map(|s| {
            QualityProfile::parse(&s).unwrap_or_else(|e| {
                eprintln!("Error: {e}");
                process::exit(2);
            })
        })
        .unwrap_or(QualityProfile::Auto);

    let norm_mode = get_arg(args, "--norm")
        .map(|s| {
            NormMode::parse(&s).unwrap_or_else(|e| {
                eprintln!("Error: {e}");
                process::exit(2);
            })
        })
        .unwrap_or(NormMode::Safe);

    let txt_split = get_arg(args, "--txt-split")
        .map(|s| {
            TxtSplitMode::parse(&s).unwrap_or_else(|e| {
                eprintln!("Error: {e}");
                process::exit(2);
            })
        })
        .unwrap_or(TxtSplitMode::Lines);

    let max_val_docs = match get_arg(args, "--max-val-docs").and_then(|s| s.parse::<u64>().ok()) {
        Some(0) => None,
        Some(n) => Some(n),
        None => Some(2000),
    };

    let cfg = PipelineConfig {
        inputs,
        output_dir: out_dir.clone(),
        json_field: get_arg(args, "--json-field").unwrap_or_else(|| "text".to_string()),
        join_lc_ex: has_flag(args, "--join-lc-ex"),
        txt_split,
        norm_mode,
        clean: CleanConfig {
            remove_boilerplate: !has_flag(args, "--no-boilerplate"),
            strip_html: !has_flag(args, "--no-html-strip"),
            wiki_clean: has_flag(args, "--wiki-clean"),
            redact_pii: has_flag(args, "--redact-pii"),
            strip_urls: has_flag(args, "--strip-urls"),
        },
        quality: QualityConfig {
            profile,
            min_chars: get_arg(args, "--min-chars").and_then(|s| s.parse().ok()),
            max_chars: get_arg(args, "--max-chars").and_then(|s| s.parse().ok()),
            max_rep_ratio: get_arg(args, "--max-rep-ratio").and_then(|s| s.parse().ok()),
            max_symbol_ratio: get_arg(args, "--max-symbol-ratio").and_then(|s| s.parse().ok()),
            min_ja_ratio: get_arg(args, "--min-ja-ratio").and_then(|s| s.parse().ok()),
            require_kanji: has_flag(args, "--require-kanji"),
            drop_if_has_url: if has_flag(args, "--strip-urls") {
                Some(false)
            } else {
                None
            },
            max_char_run: get_arg(args, "--max-char-run")
                .and_then(|s| s.parse().ok())
                .unwrap_or(5),
        },
        enable_exact_dedup: !has_flag(args, "--no-exact-dedup"),
        enable_near_dedup: !has_flag(args, "--no-near-dedup"),
        simhash_max_hamming: get_arg(args, "--simhash-hamming")
            .and_then(|s| s.parse().ok())
            .unwrap_or(3),
        decontam_files: parse_path_list(&get_all_args(args, "--decontam")),
        decontam_ngram: get_arg(args, "--decontam-ngram")
            .and_then(|s| s.parse().ok())
            .unwrap_or(13),
        val_ratio: get_arg(args, "--val-ratio")
            .and_then(|s| s.parse().ok())
            .unwrap_or(0.01),
        max_val_docs,
        max_input_docs: get_arg(args, "--max-docs").and_then(|s| s.parse().ok()),
        group_chars: get_arg(args, "--group-chars").and_then(|s| s.parse().ok()),
        split_sentences_lc: get_arg(args, "--split-sentences-lc").and_then(|s| s.parse().ok()),
        source_label: get_arg(args, "--source-label"),
        threads: get_arg(args, "--threads")
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(1)
            .max(1),
    };

    let rep = run_clean_pipeline(&cfg).unwrap_or_else(|e| {
        eprintln!("Error running clean pipeline: {e}");
        process::exit(1);
    });

    println!(
        "[combu-corpus clean] files={} raw={} -> train={} ({:.2}M chars, ~{:.2}M tok) + val={} ({:.2}M chars) | decontam_ngrams={} | {:.2}s",
        rep.files_read,
        rep.raw_docs,
        rep.train_docs,
        rep.train_chars as f64 / 1e6,
        rep.est_train_tokens() as f64 / 1e6,
        rep.val_docs,
        rep.val_chars as f64 / 1e6,
        rep.decontam_ngrams,
        rep.elapsed_secs,
    );
    if !rep.lang_counts.is_empty() {
        println!("  langs: {:?}", rep.lang_counts);
    }
    if !rep.drop_reasons.is_empty() {
        println!("  drops: {:?}", rep.drop_reasons);
    }
    println!("  out:   {}", out_dir.display());
}

fn cmd_mix(args: &[String]) {
    let raw_sources = get_all_args(args, "--source");
    let out_path = PathBuf::from(get_arg(args, "--out").unwrap_or_else(|| usage()));
    if raw_sources.is_empty() {
        usage();
    }

    let mut sources = Vec::new();
    for spec in raw_sources {
        // Parse `name:weight:path` safely even on Windows paths like `en:0.4:D:\data\en.jsonl`
        let mut it = spec.splitn(3, ':');
        let name = it.next().unwrap_or("").to_string();
        let weight_s = it.next().unwrap_or("");
        let path_s = it.next().unwrap_or("");
        let weight: f64 = weight_s.parse().unwrap_or_else(|_| {
            eprintln!("Error: invalid --source '{spec}' (expected name:weight:path)");
            process::exit(2);
        });
        if name.is_empty() || path_s.is_empty() {
            eprintln!("Error: invalid --source '{spec}' (expected name:weight:path)");
            process::exit(2);
        }
        sources.push(MixSource {
            name,
            path: PathBuf::from(path_s),
            weight,
        });
    }

    let cfg = MixConfig {
        sources,
        output_path: out_path.clone(),
        manifest_path: get_arg(args, "--manifest").map(PathBuf::from),
        max_docs: get_arg(args, "--max-docs").and_then(|s| s.parse().ok()),
        max_chars: get_arg(args, "--max-chars").and_then(|s| s.parse().ok()),
        seed: get_arg(args, "--seed")
            .and_then(|s| s.parse().ok())
            .unwrap_or(42),
        allow_epoch_wrap: has_flag(args, "--wrap"),
    };

    let rep = mix_corpora(&cfg).unwrap_or_else(|e| {
        eprintln!("Error running mix: {e}");
        process::exit(1);
    });

    println!(
        "[combu-corpus mix] emitted {} docs ({:.2}M chars) -> {}",
        rep.total_docs,
        rep.total_chars as f64 / 1e6,
        out_path.display()
    );
    for s in &rep.sources {
        let pct = 100.0 * s.docs_emitted as f64 / rep.total_docs.max(1) as f64;
        println!(
            "  - {:<16} docs={:<8} ({:5.1}%) chars={:.2}M epochs={}",
            s.name,
            s.docs_emitted,
            pct,
            s.chars_emitted as f64 / 1e6,
            s.epochs
        );
    }
}

fn cmd_decontam_check(args: &[String]) {
    let input_spec = get_arg(args, "--input").unwrap_or_else(|| usage());
    let bench_files = parse_path_list(&get_all_args(args, "--decontam"));
    if bench_files.is_empty() {
        eprintln!("Error: provide at least one --decontam <file>");
        process::exit(2);
    }
    let ngram_len: usize = get_arg(args, "--ngram")
        .or_else(|| get_arg(args, "--decontam-ngram"))
        .and_then(|s| s.parse().ok())
        .unwrap_or(13);
    let json_field = get_arg(args, "--json-field").unwrap_or_else(|| "text".to_string());

    let rep = run_decontam_audit(&input_spec, &json_field, &bench_files, ngram_len, 10)
        .unwrap_or_else(|e| {
            eprintln!("Error running decontam-check: {e}");
            process::exit(1);
        });

    let rate = 100.0 * rep.contaminated_docs as f64 / rep.docs_scanned.max(1) as f64;
    println!(
        "[combu-corpus decontam-check] scanned={} | contaminated={} ({:.4}%) | ngram={} | {:.2}s",
        rep.docs_scanned, rep.contaminated_docs, rate, ngram_len, rep.elapsed_secs
    );
    for (i, s) in rep.samples.iter().enumerate() {
        println!("  hit[{}]: {}", i + 1, s.replace('\n', " "));
    }
    if rep.contaminated_docs > 0 {
        process::exit(3);
    }
}

fn cmd_inspect(args: &[String]) {
    let input_spec = get_arg(args, "--input").unwrap_or_else(|| usage());
    let json_field = get_arg(args, "--json-field").unwrap_or_else(|| "text".to_string());
    let txt_split = get_arg(args, "--txt-split")
        .map(|s| {
            TxtSplitMode::parse(&s).unwrap_or_else(|e| {
                eprintln!("Error: {e}");
                process::exit(2);
            })
        })
        .unwrap_or(TxtSplitMode::Lines);
    let max_docs = get_arg(args, "--max-docs").and_then(|s| s.parse().ok());

    let rep = run_inspect(&input_spec, &json_field, txt_split, max_docs).unwrap_or_else(|e| {
        eprintln!("Error running inspect: {e}");
        process::exit(1);
    });
    let mean = rep.total_chars as f64 / rep.docs.max(1) as f64;
    let dup_pct = 100.0 * rep.exact_dup_docs as f64 / rep.docs.max(1) as f64;
    println!(
        "[combu-corpus inspect] files={} docs={} total_chars={:.2}M mean={:.1} min={} max={} exact_dups={} ({:.2}%) | {:.2}s",
        rep.files,
        rep.docs,
        rep.total_chars as f64 / 1e6,
        mean,
        rep.min_chars,
        rep.max_chars,
        rep.exact_dup_docs,
        dup_pct,
        rep.elapsed_secs
    );
    println!("  langs: {:?}", rep.lang_counts);
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        usage();
    }
    match args[1].as_str() {
        "clean" => cmd_clean(&args[2..]),
        "mix" => cmd_mix(&args[2..]),
        "decontam-check" => cmd_decontam_check(&args[2..]),
        "inspect" => cmd_inspect(&args[2..]),
        "-h" | "--help" | "help" => usage(),
        other => {
            eprintln!("Unknown subcommand: {other}");
            usage();
        }
    }
}
