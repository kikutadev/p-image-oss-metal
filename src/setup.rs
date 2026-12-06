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
const COMFY: &str = "177745a635feb2f0adf3db3693297cb63fea3dda";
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
    c.args(["download", repo, "--revision", rev, "--local-dir"])
        .arg(folder)
        .args(["--max-workers", "2"]);
    for pattern in patterns {
        c.args(["--include", pattern]);
    }
    ensure!(
        c.status()
            .context("install Hugging Face CLI (hf) for downloads")?
            .success(),
        "download failed"
    );
    Ok(())
}
fn download_sources(root: &Path, include_dit: bool) -> Result<()> {
    let layout = ModelLayout::new(root);
    let comfy = layout.comfy();
    let mut patterns = vec!["LICENSE*", "NOTICE*"];
    if include_dit {
        patterns.push("diffusion_models/p-image-oss_bf16.safetensors");
    }
    download("PrunaAI/P-Image-OSS-Comfy", COMFY, &comfy, &patterns)?;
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
    )?;
    Ok(())
}
pub fn download_bf16(root: &Path) -> Result<()> {
    download_sources(root, true)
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
    ensure!(model != Model::Q4G128, "only BF16 and Q4 G64 are supported");
    ensure!(
        verify != accepted,
        "choose --verify-only or read the publisher licenses and pass --accept-license (https://huggingface.co/PrunaAI/P-Image-OSS/blob/e6030847022639fea1ca0a52cf7f945ba5ae8d07/LICENSE)"
    );
    let layout = ModelLayout::new(match root {
        Some(p) => p,
        None => crate::model::model_dir()?,
    });
    if !verify {
        ensure!(
            model == Model::Bf16,
            "native Q4 conversion is not yet available; install BF16 or use an existing G64 Q4 checkpoint"
        );
        download_bf16(layout.root())?;
    }
    layout.installed(model)?;
    let checkpoint = Checkpoint::open(&layout.checkpoint(model))?;
    let projections = checkpoint.verify_projections()?;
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
    fn rejects_unaccepted_download_and_unsupported_q4_install() {
        assert!(command(&[]).is_err());
        assert!(command(&["--model".into(), "q4".into(), "--accept-license".into()]).is_err());
        assert!(command(&["--verify-only".into(), "--accept-license".into()]).is_err());
    }
}
