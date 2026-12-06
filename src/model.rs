//! Installed model layout shared by setup, status and rendering.
use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use std::{
    path::{Path, PathBuf},
    str::FromStr,
};

pub fn model_dir() -> Result<PathBuf> {
    if let Some(path) = std::env::var_os("P_IMAGE_MODEL_DIR") {
        return Ok(PathBuf::from(path));
    }
    Ok(
        PathBuf::from(std::env::var_os("HOME").context("HOME is not set; pass --model-dir")?)
            .join("Library/Application Support/P-Image-OSS-Metal/models"),
    )
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Model {
    #[default]
    Q4,
    Bf16,
    #[serde(rename = "q4-g128")]
    Q4G128,
}
impl Model {
    pub const ALL: [Self; 3] = [Self::Q4, Self::Bf16, Self::Q4G128];
    pub fn name(self) -> &'static str {
        match self {
            Self::Q4 => "q4",
            Self::Bf16 => "bf16",
            Self::Q4G128 => "q4-g128",
        }
    }
    pub fn group(self) -> Option<i32> {
        match self {
            Self::Q4 => Some(64),
            Self::Bf16 => None,
            Self::Q4G128 => Some(128),
        }
    }
    pub fn from_group(group: i32) -> Result<Self> {
        match group {
            64 => Ok(Self::Q4),
            128 => Ok(Self::Q4G128),
            _ => bail!("group must be 64 or 128"),
        }
    }
}
impl FromStr for Model {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> Result<Self> {
        match s {
            "q4" => Ok(Self::Q4),
            "bf16" => Ok(Self::Bf16),
            "q4-g128" => Ok(Self::Q4G128),
            _ => bail!("unknown model {s}; choose q4, bf16 or q4-g128"),
        }
    }
}

pub struct ModelLayout {
    root: PathBuf,
}
impl ModelLayout {
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }
    pub fn root(&self) -> &Path {
        &self.root
    }
    pub fn comfy(&self) -> PathBuf {
        self.root.join("source/comfy")
    }
    pub fn components(&self) -> PathBuf {
        self.root.join("source/diffusers")
    }
    pub fn checkpoint(&self, model: Model) -> PathBuf {
        match model {
            Model::Bf16 => self
                .comfy()
                .join("diffusion_models/p-image-oss_bf16.safetensors"),
            Model::Q4 => self.root.join("dit-q4"),
            Model::Q4G128 => self.root.join("dit-q4-g128"),
        }
    }
    pub fn installed(&self, model: Model) -> Result<()> {
        let components = self.components();
        for name in [
            "vae/config.json",
            "vae/diffusion_pytorch_model.safetensors",
            "tokenizer/tokenizer.json",
            "text_encoder/config.json",
            "text_encoder/model-00001-of-00002.safetensors",
            "text_encoder/model-00002-of-00002.safetensors",
            "text_connector/config.json",
            "text_connector/diffusion_pytorch_model.safetensors",
        ] {
            ensure!(components.join(name).is_file(), "missing component {name}");
        }
        let weights = self.checkpoint(model);
        if let Some(group) = model.group() {
            ensure!(weights.join("config.json").is_file(), "missing DiT config");
            let recipe: serde_json::Value = serde_json::from_reader(
                std::fs::File::open(weights.join("quant_config.json"))
                    .context("missing quantization recipe")?,
            )?;
            ensure!(
                recipe["group_size"].as_i64() == Some(i64::from(group))
                    && recipe["bits"].as_i64() == Some(4),
                "incorrect quantization recipe"
            );
            // Check all shards, without mapping multi-gigabyte weights for status.
            let map = crate::checkpoint::read_weight_map(&weights)?;
            for name in map.values().collect::<std::collections::BTreeSet<_>>() {
                ensure!(
                    weights.join(name).is_file(),
                    "missing checkpoint shard {name}"
                );
            }
        } else {
            ensure!(weights.is_file(), "missing BF16 checkpoint");
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn missing_shards_are_not_reported_as_installed() -> Result<()> {
        let folder = tempfile::tempdir()?;
        let layout = ModelLayout::new(folder.path());
        for name in [
            "vae/config.json",
            "vae/diffusion_pytorch_model.safetensors",
            "tokenizer/tokenizer.json",
            "text_encoder/config.json",
            "text_encoder/model-00001-of-00002.safetensors",
            "text_encoder/model-00002-of-00002.safetensors",
            "text_connector/config.json",
            "text_connector/diffusion_pytorch_model.safetensors",
        ] {
            let path = layout.components().join(name);
            std::fs::create_dir_all(path.parent().unwrap())?;
            std::fs::write(path, [])?;
        }
        let weights = layout.checkpoint(Model::Q4);
        std::fs::create_dir_all(&weights)?;
        std::fs::write(weights.join("config.json"), b"{}")?;
        std::fs::write(
            weights.join("quant_config.json"),
            br#"{"group_size":64,"bits":4}"#,
        )?;
        std::fs::write(
            weights.join("model.safetensors.index.json"),
            br#"{"weight_map":{"tensor":"model-00001.safetensors"}}"#,
        )?;
        assert!(
            layout
                .installed(Model::Q4)
                .unwrap_err()
                .to_string()
                .contains("missing checkpoint shard")
        );
        std::fs::write(weights.join("model-00001.safetensors"), [])?;
        assert!(layout.installed(Model::Q4).is_ok());
        std::fs::write(
            weights.join("model.safetensors.index.json"),
            br#"{"weight_map":{"tensor":"../model.safetensors"}}"#,
        )?;
        assert!(layout.installed(Model::Q4).is_err());
        Ok(())
    }
    #[test]
    fn layout_and_model_names() {
        let layout = ModelLayout::new("models");
        assert_eq!(
            layout.checkpoint(Model::Q4G128),
            Path::new("models/dit-q4-g128")
        );
        assert_eq!(
            layout.checkpoint(Model::Bf16),
            Path::new("models/source/comfy/diffusion_models/p-image-oss_bf16.safetensors")
        );
        for model in Model::ALL {
            assert_eq!(model.name().parse::<Model>().unwrap(), model);
        }
        assert!(layout.installed(Model::Q4).is_err());
    }
}
