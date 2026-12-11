//! Explicitly accepted, revision-pinned publisher model installation.
use crate::{
    checkpoint::Checkpoint,
    model::{Model, ModelLayout},
};
use anyhow::{Context, Result, bail, ensure};
use std::{
    path::{Path, PathBuf},
    process::Command,
};
pub(crate) const COMFY: &str = "177745a635feb2f0adf3db3693297cb63fea3dda";
const DIFFUSERS: &str = "e6030847022639fea1ca0a52cf7f945ba5ae8d07";
fn download(repo: &str, rev: &str, folder: &Path, patterns: &[&str]) -> Result<()> {
    let working = |candidate: &std::ffi::OsStr| {
        Command::new(candidate)
            .arg("--version")
            .output()
            .is_ok_and(|o| o.status.success())
    };
    let executable = if let Some(path) = std::env::var_os("P_IMAGE_HF_CLI") {
        path
    } else if working(std::ffi::OsStr::new("hf")) {
        "hf".into()
    } else {
        // A user-local installation can coexist with an obsolete hf earlier on PATH.
        std::env::var_os("HOME")
            .map(|home| {
                std::path::PathBuf::from(home)
                    .join(".local/bin/hf")
                    .into_os_string()
            })
            .unwrap_or_else(|| "hf".into())
    };
    ensure!(
        working(&executable),
        "Hugging Face CLI is missing or broken. Install a working hf (https://huggingface.co/docs/huggingface_hub/guides/cli), then set P_IMAGE_HF_CLI to its executable path."
    );
    eprintln!("Downloading {repo} (pinned revision {rev})");
    let mut c = Command::new(executable);
    c.args(["download", repo])
        .args(patterns)
        .args(["--revision", rev, "--local-dir"])
        .arg(folder)
        .args(["--max-workers", "2"]);
    ensure!(
        c.status()
            .context("install Hugging Face CLI (hf) for downloads")?
            .success(),
        "download failed"
    );
    Ok(())
}
fn download_components(layout: &ModelLayout) -> Result<()> {
    download(
        "PrunaAI/P-Image-OSS",
        DIFFUSERS,
        &layout.components(),
        &[
            "text_encoder/*",
            "text_connector/*",
            "tokenizer/*",
            "processor/*",
            "vae/*",
            "LICENSE*",
            "NOTICE*",
            "scheduler/*",
            "modular_model_index.json",
        ],
    )
}
fn download_dit(layout: &ModelLayout) -> Result<()> {
    download(
        "PrunaAI/P-Image-OSS-Comfy",
        COMFY,
        &layout.comfy(),
        &[
            "LICENSE*",
            "NOTICE*",
            "diffusion_models/p-image-oss_bf16.safetensors",
        ],
    )
}
pub fn download_bf16(root: &Path) -> Result<()> {
    let layout = ModelLayout::new(root);
    if layout.verify_components().is_err() {
        download_components(&layout)?;
    }
    if layout.verify_checkpoint(Model::Bf16).is_err() {
        download_dit(&layout)?;
    }
    layout.installed(Model::Bf16)
}

/// Model and shared components are independent download decisions.
/// An existing valid Q4 does not need a BF16 source checkpoint.
fn setup_actions(layout: &ModelLayout, model: Model) -> Result<(bool, bool, bool)> {
    let components = layout.verify_components().is_err();
    let convert = model == Model::Q4 && !layout.checkpoint(Model::Q4).exists();
    if model == Model::Q4 && !convert {
        layout.verify_checkpoint(Model::Q4)?;
    }
    let dit = (model == Model::Bf16 || convert) && layout.verify_checkpoint(Model::Bf16).is_err();
    Ok((components, dit, convert))
}

pub fn command(args: &[String]) -> Result<()> {
    let mut accepted = false;
    let mut verify = false;
    let mut model = Model::Bf16;
    let mut root: Option<PathBuf> = None;
    let mut it = args.iter();
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--accept-license" => accepted = true,
            "--verify-only" => verify = true,
            "--model" => model = it.next().context("missing model")?.parse()?,
            "--model-dir" => root = Some(it.next().context("missing model directory")?.into()),
            _ => bail!("unknown setup option {arg}"),
        }
    }

    ensure!(
        verify != accepted,
        "choose --verify-only or read the publisher licenses and pass --accept-license (https://huggingface.co/PrunaAI/P-Image-OSS/blob/e6030847022639fea1ca0a52cf7f945ba5ae8d07/LICENSE)"
    );
    let layout = ModelLayout::new(match root {
        Some(p) => p,
        None => crate::model::model_dir()?,
    });
    if !verify {
        let (components, dit, convert) = setup_actions(&layout, model)?;
        if components {
            download_components(&layout)?;
        }
        if dit {
            download_dit(&layout)?;
        }
        if convert {
            layout.installed(Model::Bf16)?;
            crate::quantize::convert(
                &layout.checkpoint(Model::Bf16),
                &layout.checkpoint(Model::Q4),
            )?;
        }
    }
    layout.installed(model)?;
    let checkpoint = Checkpoint::open(&layout.checkpoint(model))?;
    let projections = checkpoint.verify_projections()?;
    ensure!(
        projections == 200 && checkpoint.block_count() == 50,
        "unexpected DiT architecture"
    );
    ensure!(
        checkpoint.keys().count() == if model == Model::Bf16 { 531 } else { 947 },
        "unexpected tensor count"
    );
    for i in 0..2 {
        for name in ["attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2"] {
            checkpoint.verify_linear(&format!("token_refiner.blocks.{i}.{name}"))?;
        }
    }
    if model == Model::Q4 && layout.checkpoint(Model::Bf16).is_file() {
        checkpoint.verify_against(&Checkpoint::open(&layout.checkpoint(Model::Bf16))?)?;
    }
    println!(
        "Ready: {} ({} core projections verified)",
        layout.checkpoint(model).display(),
        projections
    );
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn q4_component_recovery_never_downloads_bf16() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let layout = ModelLayout::new(dir.path());
        assert_eq!(setup_actions(&layout, Model::Q4)?, (true, true, true));
        let q4 = layout.checkpoint(Model::Q4);
        std::fs::create_dir_all(&q4)?;
        std::fs::write(q4.join("config.json"), b"{}")?;
        std::fs::write(
            q4.join("quant_config.json"),
            br#"{"bits":4,"group_size":64}"#,
        )?;
        std::fs::write(
            q4.join("model.safetensors.index.json"),
            br#"{"weight_map":{"tensor":"model.safetensors"}}"#,
        )?;
        assert!(setup_actions(&layout, Model::Q4).is_err());
        std::fs::write(q4.join("model.safetensors"), b"")?;
        assert_eq!(setup_actions(&layout, Model::Q4)?, (true, false, false));
        assert_eq!(setup_actions(&layout, Model::Bf16)?, (true, true, false));
        Ok(())
    }
    #[test]
    fn rejects_unaccepted_download_and_unsupported_model() {
        assert!(command(&[]).is_err());
        assert!(
            command(&[
                "--model".into(),
                "q4-g128".into(),
                "--accept-license".into()
            ])
            .is_err()
        );
        assert!(command(&["--verify-only".into(), "--accept-license".into()]).is_err());
    }
}
