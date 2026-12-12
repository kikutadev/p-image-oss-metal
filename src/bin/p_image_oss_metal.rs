//! Independent text-to-image Metal renderer and migration diagnostics.
use anyhow::{Result, ensure};
mod diagnostics;
#[path = "../gallery.rs"]
mod gallery;
mod native_options;
mod render;
#[path = "../web_ui/mod.rs"]
mod web_ui;

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1).collect::<Vec<_>>();
    let mut publication = None;
    let mut loras = native_options::LoraSpecs::new();
    match args.first().map(String::as_str) {
        None | Some("--help" | "-h") => {
            println!("{}", native_options::HELP);
            return Ok(());
        }
        Some("--version") => {
            println!("p-image-oss-metal {}", env!("CARGO_PKG_VERSION"));
            return Ok(());
        }
        Some("lora-targets") => return p_image_oss_metal::lora::targets_command(&args[1..]),
        Some("inspect-lora") => return p_image_oss_metal::lora::command(&args[1..]),
        Some("setup") => return p_image_oss_metal::setup::command(&args[1..]),
        Some("ui") => return web_ui::run(&args[1..]),
        Some("gallery") => return gallery::command(&args[1..]),
        Some("presets") => {
            ensure!(
                args.len() == 1 || args.len() == 2 && args[1] == "--json",
                "usage: p-image-oss-metal presets [--json]"
            );
            if args.len() == 2 {
                print!("{}", native_options::PRESETS);
            } else {
                let defs: Vec<serde_json::Value> = serde_json::from_str(native_options::PRESETS)?;
                for p in defs {
                    println!(
                        "{} — {} ({:.1} GiB checkpoint)",
                        p["id"].as_str().unwrap(),
                        p["label"].as_str().unwrap(),
                        p["checkpoint_gib"].as_f64().unwrap()
                    );
                    println!("  {}", p["description"].as_str().unwrap());
                }
                println!("Use generate PROMPT --preset ID; see benchmarks for measurements.");
            }
            return Ok(());
        }
        Some("benchmarks") => {
            ensure!(
                args.len() == 1 || args.len() == 2 && args[1] == "--json",
                "usage: p-image-oss-metal benchmarks [--json]"
            );
            if args.len() == 2 {
                print!("{}", web_ui::BENCHMARKS);
            } else {
                let data: serde_json::Value = serde_json::from_str(web_ui::BENCHMARKS)?;
                println!("{}", data["machine"].as_str().unwrap_or_default());
                for g in data["groups"].as_array().unwrap() {
                    println!(
                        "\n{} — {}",
                        g["title"].as_str().unwrap(),
                        g["scope"].as_str().unwrap()
                    );
                    for r in g["rows"].as_array().unwrap() {
                        let format = |key: &str, div: f64| {
                            r[key]
                                .as_f64()
                                .map(|x| format!("{:.3}", x / div))
                                .unwrap_or_else(|| "—".into())
                        };
                        println!(
                            "{:<30} {:>9} s | {:>6} GiB footprint | {:>6} GiB RSS | SSIM {:>6} | n={}",
                            r["label"].as_str().unwrap(),
                            format("seconds", 1.),
                            format("footprint_bytes", 1073741824.),
                            format("rss_bytes", 1073741824.),
                            format("ssim", 1.),
                            r["samples"]
                        );
                        if !r["seconds_min"].is_null() && r["seconds_min"] != r["seconds_max"] {
                            println!(
                                "  Observed time range: {}–{} s",
                                format("seconds_min", 1.),
                                format("seconds_max", 1.)
                            );
                        }
                        if !r["additional_bytes"].is_null() {
                            println!(
                                "  Cache capacity: {} GiB; setup {} s",
                                format("additional_bytes", 1073741824.),
                                format("setup_seconds", 1.)
                            );
                        }
                        println!("  {} | {}", r["note"].as_str().unwrap(), r["settings"]);
                    }
                }
            }
            return Ok(());
        }
        Some("status") => {
            ensure!(
                args.len() == 1,
                "status takes no arguments; set P_IMAGE_MODEL_DIR"
            );
            let layout =
                p_image_oss_metal::model::ModelLayout::new(p_image_oss_metal::model::model_dir()?);
            println!("{}",serde_json::json!(p_image_oss_metal::model::Model::ALL.map(|m|serde_json::json!({"model":m.name(),"installed":layout.installed(m).is_ok()}))));
            return Ok(());
        }
        Some("generate-batch") => return render::generate_batch(&args[1..]),
        Some("generate" | "refine") => {
            if args.get(1).is_some_and(|v| v == "--help" || v == "-h") {
                println!("{}", native_options::HELP);
                return Ok(());
            }
            let request = native_options::parse(&args[1..], args[0] == "refine")?;
            // This process has not started any inference or HTTP threads.
            // Apply only the validated public configuration before runtime creation.
            apply_render_env(request.env);
            publication = Some(request.metadata);
            loras = request.loras;
            args = request.args;
        }
        _ => {}
    }
    match args.first().map(String::as_str) {
        Some("predict-server") => render::predict_server(&args),
        Some("resize-latent") => render::resize_latent(&args),
        Some("condition") => render::condition(&args),
        Some("condition-batch") => render::condition_batch(&args),
        Some("render-batch") => render::render_batch(&args),
        Some("render-session") => render::render_session(&args),
        Some("render" | "refine-latent" | "upscale-latent") => {
            render::render(&args, publication, &loras)
        }
        Some("decode") => render::decode(&args),
        Some("decode-batch" | "decode-batch-f32") => render::decode_batch(&args),
        _ => diagnostics::run(&args),
    }
}

fn resident_blocks() -> Result<usize> {
    match std::env::var("P_IMAGE_RESIDENT_BLOCKS") {
        Ok(v) => {
            let n = v.parse::<usize>()?;
            ensure!(
                n <= p_image_oss_metal::native_metal::MAX_RESIDENT_BLOCKS,
                "P_IMAGE_RESIDENT_BLOCKS must be 0..50"
            );
            Ok(n)
        }
        Err(std::env::VarError::NotPresent) => Ok(0),
        Err(e) => Err(e.into()),
    }
}

fn apply_render_env(env: Vec<(&'static str, String)>) {
    unsafe {
        for key in [
            "P_IMAGE_RESIDUAL_REUSE_STEP",
            "P_IMAGE_RESIDUAL_REUSE_MAX_REL_L2",
            "P_IMAGE_REFINE_SIGMAS",
            "P_IMAGE_Q4_DIRECT",
            "P_IMAGE_Q4_PREFETCH",
            "P_IMAGE_WIDE_ATTENTION",
            "P_IMAGE_REUSE_ACTIVATIONS",
            "P_IMAGE_SPLIT_BLOCK",
            "P_IMAGE_SPLIT_PROJECTIONS",
        ] {
            std::env::remove_var(key);
        }
        for (key, value) in env {
            std::env::set_var(key, value);
        }
    }
}
