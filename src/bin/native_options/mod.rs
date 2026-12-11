//! User-facing options translated into the native renderer's existing inputs.
use anyhow::{Context, Result, bail, ensure};
use p_image_oss_metal::model::{Model, ModelLayout, model_dir};
use serde_json::{Value, json};
use std::path::PathBuf;

pub const HELP: &str = r#"Usage:
  p-image-oss-metal generate PROMPT [--preset bf16|q4-fast|q4-low-memory|bf16-reuse | --model bf16|q4] [--profile balanced|fast]
      [--size WIDTHxHEIGHT] [--seed N] [-o FILE.png] [--model-dir DIR]
      [--vae-overlap 32|48|64] [--vae-batch 1..32] [--vae-precision auto|bf16|half8|half32]
      [--attention-staging auto|wide|standard] [--resident-blocks 0..50]
      [--q4-preparation direct|fused|tiled|fragment]
      [--checked-attention] [--reuse-step 2..7 [--reuse-max-rel-l2 N]]
      [--lora FILE STRENGTH ...] [--experimental-16mp] [--save-latent | --latent-output FILE.f32] [--json]
  p-image-oss-metal inspect-lora CHECKPOINT ADAPTER
  p-image-oss-metal generate-batch MANIFEST.json --preset bf16|q4-fast|q4-low-memory [--model-dir DIR] [--lora FILE STRENGTH ...]
  p-image-oss-metal refine GALLERY_ID PROMPT [--steps 1..7] [--scale N | --size WIDTHxHEIGHT]
      [same model, profile, output, seed, checked-attention and save options]
  p-image-oss-metal ui [--port 7868] [--no-open]
  p-image-oss-metal gallery list | add FILE ...
  p-image-oss-metal presets [--json]
  p-image-oss-metal benchmarks [--json]
  p-image-oss-metal setup --accept-license [--model bf16|q4] [--model-dir DIR]
  p-image-oss-metal setup --verify-only [--model bf16|q4]
  p-image-oss-metal status
  Low-level render, refine-latent, upscale-latent, decode and diagnostics remain available.
Fast uses CPU-prepared half operands (Q4: direct CPU preparation).
Checked attention requires M1 Max BF16 and sufficient tokens.
Residual reuse is approximate and changes the output. Off by default.
"#;

pub const PRESETS: &str = include_str!("../../../assets/native-presets.json");

/// Expand a named configuration before the existing validated option parser.
/// A named preset owns all performance knobs; canvas, seed and output remain independent.
fn expand_preset(args: &[String], refine: bool) -> Result<(Vec<String>, Option<String>)> {
    let Some(prompt) = args.first() else {
        return Ok((args.to_vec(), None));
    };
    let mut iter = args[1..].iter();
    let mut rest = vec![prompt.clone()];
    let mut preset = None;
    let mut custom = false;
    while let Some(flag) = iter.next() {
        match flag.as_str() {
            "--preset" => {
                ensure!(preset.is_none(), "choose one preset");
                preset = Some(iter.next().context("missing preset")?.clone());
            }
            "--model"
            | "--profile"
            | "--attention-staging"
            | "--resident-blocks"
            | "--q4-preparation"
            | "--vae-overlap"
            | "--vae-batch"
            | "--vae-precision"
            | "--reuse-step"
            | "--reuse-max-rel-l2" => {
                custom = true;
                rest.push(flag.clone());
                rest.push(
                    iter.next()
                        .with_context(|| format!("missing value for {flag}"))?
                        .clone(),
                );
            }
            "--checked-attention" => {
                custom = true;
                rest.push(flag.clone());
            }
            "--lora" => {
                rest.push(flag.clone());
                rest.push(iter.next().context("missing LoRA path")?.clone());
                rest.push(iter.next().context("missing LoRA strength")?.clone());
            }
            "--size" | "--seed" | "-o" | "--output" | "--model-dir" | "--latent-output"
            | "--scale" | "--steps" => {
                rest.push(flag.clone());
                rest.push(
                    iter.next()
                        .with_context(|| format!("missing value for {flag}"))?
                        .clone(),
                );
            }
            _ => rest.push(flag.clone()),
        }
    }
    if let Some(id) = &preset {
        ensure!(
            !custom,
            "--preset cannot be combined with individual performance options; use Custom instead"
        );
        let defs: Vec<Value> = serde_json::from_str(PRESETS)?;
        let def = defs
            .iter()
            .find(|p| p["id"] == id.as_str())
            .context("unknown preset; choose bf16, q4-fast, q4-low-memory or bf16-reuse")?;
        ensure!(
            def["operations"].as_array().is_some_and(|a| a
                .iter()
                .any(|x| x == if refine { "refine" } else { "generate" })),
            "preset is not available for this operation"
        );
        let s = &def["settings"];
        for (key, flag) in [
            ("model", "--model"),
            ("profile", "--profile"),
            ("attention_staging", "--attention-staging"),
            ("resident_blocks", "--resident-blocks"),
            ("q4_preparation", "--q4-preparation"),
            ("vae_overlap", "--vae-overlap"),
            ("vae_batch", "--vae-batch"),
            ("vae_precision", "--vae-precision"),
            ("reuse_step", "--reuse-step"),
            ("reuse_max_rel_l2", "--reuse-max-rel-l2"),
        ] {
            if !s[key].is_null() {
                rest.extend([
                    flag.to_owned(),
                    s[key]
                        .as_str()
                        .map(str::to_owned)
                        .unwrap_or_else(|| s[key].to_string()),
                ]);
            }
        }
        if s["checked_attention"] == true {
            rest.push("--checked-attention".into());
        }
    }
    Ok((rest, preset))
}

pub type LoraSpecs = Vec<(PathBuf, f32)>;
pub fn push_lora(specs: &mut LoraSpecs, path: &str, strength: &str) -> Result<()> {
    let strength = strength.parse::<f32>()?;
    ensure!(strength.is_finite(), "nonfinite LoRA strength");
    ensure!(specs.len() < 8, "at most eight LoRA adapters");
    specs.push((PathBuf::from(path), strength));
    Ok(())
}
pub fn lora_metadata(specs: &[(PathBuf, f32)]) -> Value {
    json!(
        specs
            .iter()
            .map(|(p, s)| json!({"name":p.file_name(),"strength":s}))
            .collect::<Vec<_>>()
    )
}
pub struct PublicRender {
    pub args: Vec<String>,
    pub metadata: Value,
    pub env: Vec<(&'static str, String)>,
    pub loras: LoraSpecs,
}
pub fn parse(args: &[String], refine: bool) -> Result<PublicRender> {
    let parent = if refine {
        Some(args.first().context("missing gallery ID")?.clone())
    } else {
        None
    };
    let source = parent
        .as_ref()
        .map(|id| crate::gallery::Gallery::open()?.native_latent(id))
        .transpose()?;
    let args = if refine { &args[1..] } else { args };
    let (expanded, preset) = expand_preset(args, refine)?;
    let args = &expanded;
    let prompt = args.first().context("missing prompt")?;
    ensure!(
        !prompt.trim().is_empty() && prompt.len() <= 16384,
        "enter a prompt (up to 16 KiB)"
    );
    let mut model = Model::Bf16;
    let mut profile = "balanced".to_owned();
    let mut size = None;
    let mut scale: Option<f64> = None;
    let mut steps = 1usize;
    let mut save_latent = false;
    let mut seed = None;
    let mut output = None;
    let mut latent = None;
    let mut dir = None;
    let mut checked = false;
    let mut attention_staging = "auto".to_owned();
    let mut resident_blocks = 0usize;
    let mut q4_preparation = "direct".to_owned();
    let mut vae_overlap = 64usize;
    let mut vae_batch = 4usize;
    let mut vae_precision = "auto".to_owned();
    let mut experimental = false;
    let mut reuse: Option<usize> = None;
    let mut threshold: Option<f64> = None;
    let mut loras = LoraSpecs::new();
    let mut it = args[1..].iter();
    while let Some(flag) = it.next() {
        let mut next = || {
            it.next()
                .with_context(|| format!("missing value for {flag}"))
        };
        match flag.as_str() {
            "--model" => model = next()?.parse()?,
            "--profile" => profile = next()?.clone(),
            "--size" => {
                let (w, h) = next()?.split_once('x').context("expected WIDTHxHEIGHT")?;
                size = Some((w.parse::<u32>()?, h.parse::<u32>()?));
            }
            "--seed" => seed = Some(next()?.parse::<u64>()?),
            "-o" | "--output" => output = Some(PathBuf::from(next()?)),
            "--model-dir" => dir = Some(PathBuf::from(next()?)),
            "--latent-output" => latent = Some(PathBuf::from(next()?)),
            "--save-latent" => save_latent = true,
            "--scale" => {
                ensure!(refine, "scale requires refine");
                scale = Some(next()?.parse()?);
            }
            "--steps" => {
                ensure!(refine, "steps requires refine");
                steps = next()?.parse()?;
            }
            "--checked-attention" => checked = true,
            "--attention-staging" => attention_staging = next()?.clone(),
            "--resident-blocks" => resident_blocks = next()?.parse()?,
            "--q4-preparation" => q4_preparation = next()?.clone(),
            "--vae-overlap" => vae_overlap = next()?.parse()?,
            "--vae-batch" => vae_batch = next()?.parse()?,
            "--vae-precision" => vae_precision = next()?.clone(),
            "--experimental-16mp" => experimental = true,
            "--reuse-step" => reuse = Some(next()?.parse()?),
            "--reuse-max-rel-l2" => threshold = Some(next()?.parse()?),
            "--lora" => push_lora(&mut loras, next()?, next()?)?,
            "--json" => {}
            _ => bail!("unknown generation option {flag}"),
        }
    }
    ensure!(
        matches!(vae_overlap, 32 | 48 | 64),
        "VAE overlap must be 32, 48 or 64"
    );
    ensure!((1..=32).contains(&vae_batch), "VAE batch must be 1..32");
    ensure!(
        matches!(vae_precision.as_str(), "auto" | "bf16" | "half8" | "half32"),
        "invalid VAE precision"
    );
    ensure!(
        matches!(attention_staging.as_str(), "auto" | "wide" | "standard"),
        "attention staging must be auto, wide or standard"
    );
    ensure!(
        matches!(
            q4_preparation.as_str(),
            "direct" | "fused" | "tiled" | "fragment"
        ),
        "invalid Q4 preparation"
    );
    ensure!(
        q4_preparation == "direct" || model == Model::Q4 && profile == "fast",
        "fused/tiled/fragment Q4 preparation requires Q4 fast profile"
    );
    ensure!(
        resident_blocks <= p_image_oss_metal::native_metal::MAX_RESIDENT_BLOCKS,
        "resident blocks must be 0..50"
    );
    ensure!(
        resident_blocks == 0 || (reuse.is_none() && (!refine || steps > 1)),
        "resident weights require multiple steps without residual reuse"
    );
    ensure!(
        !refine || reuse.is_none(),
        "residual reuse requires text-to-image generation"
    );

    ensure!(
        matches!(profile.as_str(), "balanced" | "fast"),
        "choose balanced or fast"
    );
    ensure!((1..=7).contains(&steps), "refine steps must be 1..7");
    ensure!(
        scale.is_none_or(|s| s.is_finite() && (0.5..=4.).contains(&s))
            && !(scale.is_some() && size.is_some()),
        "use either scale 0.5..4 or size"
    );
    let (w, h) = if let Some(size) = size {
        size
    } else if let Some((_, w, h)) = &source {
        let scale = scale.unwrap_or(1.);
        (
            ((f64::from(*w) * scale / 32.).round() as u32) * 32,
            ((f64::from(*h) * scale / 32.).round() as u32) * 32,
        )
    } else {
        (1024, 1024)
    };
    if let Some((_, sw, sh)) = &source {
        ensure!(
            ((f64::from(*sw) / f64::from(*sh)) / (f64::from(w) / f64::from(h)) - 1.).abs() <= 0.01,
            "latent refinement requires matching aspect ratio"
        );
    }

    ensure!(
        [w, h]
            .iter()
            .all(|v| (64..=8192).contains(v) && v.is_multiple_of(32)),
        "dimensions must be multiples of 32"
    );
    let area = u64::from(w) * u64::from(h);
    ensure!(
        area <= 16777216 && (area <= 2912 * 2912 || experimental),
        "enable experimental 16 MP for large canvases (max 16 Mi pixels)"
    );
    ensure!(
        !checked || model == Model::Bf16 && area >= 2048 * 1024,
        "checked attention requires BF16 and at least 2048 image tokens"
    );
    ensure!(
        reuse.is_none_or(|v| (2..=7).contains(&v)) && (reuse.is_none() || model == Model::Bf16),
        "reuse requires BF16, step 2..7"
    );
    ensure!(
        threshold.is_none_or(|v| reuse.is_some() && v.is_finite() && v >= 0.),
        "invalid reuse threshold"
    );
    let layout = ModelLayout::new(match dir {
        Some(p) => p,
        None => model_dir()?,
    });
    layout.installed(model)?;
    let seed = seed.unwrap_or_else(|| {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos() as u64
    });
    let output = match output {
        Some(p) => p,
        None => crate::gallery::Gallery::open()?.default_output(seed),
    };
    ensure!(
        output
            .extension()
            .is_some_and(|s| s.eq_ignore_ascii_case("png")),
        "output must be PNG"
    );
    ensure!(!output.exists(), "output already exists");
    let mut args = vec![
        if refine { "upscale-latent" } else { "render" }.into(),
        layout.components().to_string_lossy().into_owned(),
        layout.checkpoint(model).to_string_lossy().into_owned(),
        prompt.clone(),
        w.to_string(),
        h.to_string(),
        seed.to_string(),
        output.to_string_lossy().into_owned(),
    ];
    if let Some((path, sw, sh)) = source {
        args.extend([
            path.to_string_lossy().into_owned(),
            steps.to_string(),
            sw.to_string(),
            sh.to_string(),
        ]);
    }
    ensure!(
        !save_latent || latent.is_none(),
        "choose save-latent or latent-output"
    );
    if save_latent {
        latent = Some(crate::gallery::latent_sidecar(&output));
    }
    if let Some(p) = latent {
        args.push(p.to_string_lossy().into_owned());
    }
    let fast = profile == "fast";
    let env = vec![
        (
            "P_IMAGE_HALF_PREPARED",
            if fast { "cpu8" } else { "0" }.into(),
        ),
        (
            "P_IMAGE_Q4_CPU",
            if fast && model == Model::Q4 { "1" } else { "0" }.into(),
        ),
        (
            "P_IMAGE_Q4_DIRECT",
            match q4_preparation.as_str() {
                "tiled" => "4",
                "fragment" => "5",
                "fused" => "3",
                _ => "1",
            }
            .into(),
        ),
        ("P_IMAGE_HALF_QK", if checked { "2" } else { "0" }.into()),
        ("P_IMAGE_TEXT_PREFETCH", "1".into()),
        ("P_IMAGE_VAE_PREFETCH", "1".into()),
        (
            "P_IMAGE_VAE_HALF",
            match vae_precision.as_str() {
                "half8" => "8",
                "half32" => "32",
                "bf16" => "0",
                _ => {
                    if fast {
                        "8"
                    } else {
                        "0"
                    }
                }
            }
            .into(),
        ),
        ("P_IMAGE_VAE_BATCH", vae_batch.to_string()),
        ("P_IMAGE_VAE_OVERLAP", vae_overlap.to_string()),
        ("P_IMAGE_RESIDENT_BLOCKS", resident_blocks.to_string()),
    ];
    let mut env = env;
    if attention_staging != "auto" {
        env.push((
            "P_IMAGE_WIDE_ATTENTION",
            if attention_staging == "wide" {
                "1"
            } else {
                "0"
            }
            .into(),
        ));
    }
    if let Some(step) = reuse {
        env.push(("P_IMAGE_RESIDUAL_REUSE_STEP", step.to_string()));
    }
    if let Some(max) = threshold {
        env.push(("P_IMAGE_RESIDUAL_REUSE_MAX_REL_L2", max.to_string()));
    }
    let metadata = json!({"loras":lora_metadata(&loras),"engine":"metal","preset":preset,"operation":if refine{"refine"}else{"generate"},"model":model.name(),"profile":profile,"prompt":prompt,"seed":seed.to_string(),"width":w,"height":h,"has_latent":save_latent,"vae_overlap":vae_overlap,"vae_batch":vae_batch,"vae_precision":vae_precision,"checked_attention":checked,"attention_staging":attention_staging,"resident_blocks":resident_blocks,"q4_preparation":q4_preparation,"reuse_step":reuse,"reuse_max_rel_l2":threshold,"recipe":{"operation":if refine{"refine"}else{"generate"},"input":parent,"steps":if refine{steps}else{8},"experimental_16mp":experimental}});
    Ok(PublicRender {
        args,
        metadata,
        env,
        loras,
    })
}

// macOS reports lifetime high-water physical footprint separately from RSS.
pub fn memory_metrics() -> Value {
    let mut info: libc::rusage_info_v4 = unsafe { std::mem::zeroed() };
    let mut usage: libc::rusage = unsafe { std::mem::zeroed() };
    let footprint = unsafe {
        libc::proc_pid_rusage(
            libc::getpid(),
            libc::RUSAGE_INFO_V4,
            (&mut info as *mut libc::rusage_info_v4).cast(),
        )
    };
    let rss = unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut usage) };
    json!({"current_footprint_bytes":(footprint==0).then_some(info.ri_phys_footprint),"peak_footprint_bytes":(footprint==0).then_some(info.ri_lifetime_max_phys_footprint),"max_rss_bytes":(rss==0).then_some(usage.ru_maxrss)})
}

#[cfg(test)]
mod preset_tests {
    use super::*;
    #[test]
    fn preset_expansion_and_conflicts() -> Result<()> {
        let expand = |args: &[&str], refine| {
            expand_preset(
                &args.iter().map(|s| s.to_string()).collect::<Vec<_>>(),
                refine,
            )
        };
        let (a, id) = expand(
            &[
                "prompt",
                "--preset",
                "bf16",
                "--size",
                "1664x2432",
                "--seed",
                "42",
            ],
            false,
        )?;
        assert_eq!(id.as_deref(), Some("bf16"));
        assert!(a.windows(2).any(|x| x == ["--model", "bf16"]));
        assert!(a.windows(2).any(|x| x == ["--vae-precision", "half8"]));
        let (a, _) = expand(&["--preset", "--preset", "q4-low-memory"], false)?;
        assert_eq!(a[0], "--preset");
        assert!(a.windows(2).any(|x| x == ["--model", "q4"]));
        let (a, id) = expand(&["prompt", "--preset", "q4-fast"], false)?;
        assert_eq!(id.as_deref(), Some("q4-fast"));
        assert!(a.windows(2).any(|x| x == ["--model", "q4"]));
        assert!(a.windows(2).any(|x| x == ["--profile", "fast"]));
        assert!(a.windows(2).any(|x| x == ["--q4-preparation", "fragment"]));
        assert!(a.windows(2).any(|x| x == ["--resident-blocks", "0"]));
        let (a, id) = expand(&["prompt", "--preset", "q4-fast"], true)?;
        assert_eq!(id.as_deref(), Some("q4-fast"));
        assert!(a.windows(2).any(|x| x == ["--q4-preparation", "fragment"]));
        assert!(a.windows(2).any(|x| x == ["--resident-blocks", "0"]));
        let (a, _) = expand(&["prompt", "--preset", "q4-low-memory"], false)?;
        assert!(a.windows(2).any(|x| x == ["--profile", "balanced"]));
        assert!(a.windows(2).any(|x| x == ["--vae-precision", "half8"]));
        let (a, _) = expand(&["prompt", "--preset", "bf16-reuse"], false)?;
        assert!(a.windows(2).any(|x| x == ["--reuse-step", "3"]));
        assert!(expand(&["prompt", "--preset", "bf16-reuse"], true).is_err());
        assert!(expand(&["prompt", "--preset", "bf16", "--model", "q4"], false).is_err());
        assert!(expand(&["prompt", "--preset", "nope"], false).is_err());
        assert!(
            expand(
                &["prompt", "--preset", "bf16", "--preset", "q4-low-memory"],
                false
            )
            .is_err()
        );
        assert_eq!(
            expand(&["prompt", "--output", "--preset"], false)?.0,
            ["prompt", "--output", "--preset"]
        );
        Ok(())
    }
}
