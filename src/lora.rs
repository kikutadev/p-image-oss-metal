//! Structural preflight for H3/P-Image linear LoRA adapters.
//! No weights are modified. Q4 folding needs a QKV row permutation.
use crate::checkpoint::{Checkpoint, Format};
use anyhow::{Context, Result, ensure};
use memmap2::Mmap;
use safetensors::{SafeTensors, tensor::Dtype};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::File,
    path::Path,
};

fn target(s: &str) -> bool {
    let rest = s
        .strip_prefix("blocks.")
        .or_else(|| s.strip_prefix("token_refiner.blocks."));
    rest.and_then(|r| r.split_once('.')).is_some_and(|(i, k)| {
        i.parse::<usize>()
            .is_ok_and(|n| n < if s.starts_with("blocks.") { 50 } else { 2 })
            && matches!(k, "attn.qkv_proj" | "attn.out_proj" | "mlp.fc1" | "mlp.fc2")
    })
}

fn alpha(t: safetensors::tensor::TensorView<'_>) -> Result<f32> {
    ensure!(
        t.data().len() == 4 && t.dtype() == Dtype::F32 && t.shape().iter().all(|&x| x == 1),
        "expected scalar F32 alpha"
    );
    let x = f32::from_le_bytes(t.data().try_into()?);
    ensure!(x.is_finite(), "nonfinite alpha");
    Ok(x)
}

pub fn inspect(cp: &Checkpoint, path: &Path) -> Result<serde_json::Value> {
    let file = File::open(path)?;
    let map = unsafe { Mmap::map(&file)? };
    let adapter = SafeTensors::deserialize(&map)?;
    let mut aliases = BTreeMap::new();
    for key in cp
        .keys()
        .filter_map(|k| k.strip_suffix(".weight"))
        .filter(|k| target(k))
    {
        for name in [
            key.to_owned(),
            format!("diffusion_model.{key}"),
            format!("model.diffusion_model.{key}"),
            format!("lora_unet_{}", key.replace('.', "_")),
        ] {
            ensure!(aliases.insert(name, key).is_none(), "ambiguous alias {key}");
        }
    }
    let mut used = BTreeSet::new();
    let mut mapped = BTreeSet::new();
    let mut ranks = BTreeSet::new();
    let mut qkv = 0;
    let mut refiners = 0;
    for name in adapter.names() {
        let (stem, up_suffix) = if let Some(s) = name.strip_suffix(".lora_down.weight") {
            (s, ".lora_up.weight")
        } else if let Some(s) = name.strip_suffix(".lora_A.weight") {
            (s, ".lora_B.weight")
        } else {
            continue;
        };
        let key = *aliases
            .get(stem)
            .with_context(|| format!("unknown target {stem}"))?;
        ensure!(mapped.insert(key), "duplicate target {key}");
        cp.verify_linear(key)?;
        let base = cp.view(&format!("{key}.weight"))?;
        let cols = base.shape()[1]
            .checked_mul(if matches!(cp.format, Format::AffineQ4 { .. }) {
                8
            } else {
                1
            })
            .context("shape overflow")?;
        let up_name = format!("{stem}{up_suffix}");
        let down = adapter.tensor(name)?;
        let up = adapter.tensor(&up_name)?;
        ensure!(
            down.shape().len() == 2 && up.shape().len() == 2,
            "not matrix {key}"
        );
        let rank = down.shape()[0];
        ensure!(
            rank > 0 && down.shape()[1] == cols && up.shape() == [base.shape()[0], rank],
            "shape mismatch {key}"
        );
        ensure!(
            [down.dtype(), up.dtype()]
                .iter()
                .all(|d| matches!(d, Dtype::BF16 | Dtype::F16 | Dtype::F32)),
            "unsupported adapter dtype {key}"
        );
        used.insert(name.to_owned());
        used.insert(up_name);
        let alpha_name = format!("{stem}.alpha");
        if let Ok(t) = adapter.tensor(&alpha_name) {
            alpha(t)?;
            used.insert(alpha_name);
        }
        ranks.insert(rank);
        qkv += usize::from(key.ends_with(".attn.qkv_proj"));
        refiners += usize::from(key.starts_with("token_refiner."));
    }
    ensure!(!mapped.is_empty(), "no supported LoRA pairs");
    ensure!(
        used.len() == adapter.names().len(),
        "unmapped or orphan adapter tensors"
    );
    Ok(
        serde_json::json!({"targets":mapped.len(),"core_targets":mapped.len()-refiners,"refiner_targets":refiners,"qkv_targets":qkv,"ranks":ranks,"checkpoint_format":format!("{:?}",cp.format),"q4_qkv_row_remap_required":matches!(cp.format,Format::AffineQ4{..}) && qkv>0,"runtime_applied":false}),
    )
}

pub fn command(args: &[String]) -> Result<()> {
    ensure!(
        args.len() == 2,
        "Usage: p-image-oss-metal inspect-lora CHECKPOINT ADAPTER"
    );
    let cp = Checkpoint::open(Path::new(&args[0]))?;
    println!("{}", inspect(&cp, Path::new(&args[1]))?);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn target_scope() {
        assert!(target("blocks.49.mlp.fc2"));
        assert!(target("token_refiner.blocks.1.attn.qkv_proj"));
        assert!(!target("blocks.50.mlp.fc2"));
        assert!(!target("blocks.0.attn.q_proj"));
    }
    #[test]
    fn adapter_pairs_validate_against_checkpoint() -> Result<()> {
        use safetensors::tensor::{TensorView, serialize_to_file};
        let tmp = tempfile::tempdir()?;
        let base = tmp.path().join("base.safetensors");
        let adapter = tmp.path().join("adapter.safetensors");
        let key = "blocks.0.mlp.fc2";
        let weights = [0u8; 24];
        serialize_to_file(
            [(
                format!("{key}.weight"),
                TensorView::new(Dtype::BF16, vec![3, 4], &weights)?,
            )],
            None,
            &base,
        )?;
        let cp = Checkpoint::open(&base)?;
        let a = [0u8; 16];
        let b = [0u8; 12];
        let scale = 2f32.to_le_bytes();
        for (stem, down, up) in [
            ("lora_unet_blocks_0_mlp_fc2", "lora_down", "lora_up"),
            ("diffusion_model.blocks.0.mlp.fc2", "lora_A", "lora_B"),
        ] {
            let tensors = || -> Result<Vec<(String, TensorView<'_>)>> {
                Ok(vec![
                    (
                        format!("{stem}.{down}.weight"),
                        TensorView::new(Dtype::BF16, vec![2, 4], &a)?,
                    ),
                    (
                        format!("{stem}.{up}.weight"),
                        TensorView::new(Dtype::BF16, vec![3, 2], &b)?,
                    ),
                    (
                        format!("{stem}.alpha"),
                        TensorView::new(Dtype::F32, vec![], &scale)?,
                    ),
                ])
            };
            serialize_to_file(tensors()?, None, &adapter)?;
            let result = inspect(&cp, &adapter)?;
            assert_eq!(result["targets"], 1);
            assert_eq!(result["ranks"], serde_json::json!([2]));
            let mut bad = tensors()?;
            bad[1].1 = TensorView::new(Dtype::BF16, vec![2, 3], &b)?;
            serialize_to_file(bad, None, &adapter)?;
            assert!(inspect(&cp, &adapter).is_err());
            let mut orphan = tensors()?;
            orphan.push((
                "unexpected.weight".into(),
                TensorView::new(Dtype::BF16, vec![2, 4], &a)?,
            ));
            serialize_to_file(orphan, None, &adapter)?;
            assert!(inspect(&cp, &adapter).is_err());
        }
        Ok(())
    }
    #[test]
    fn qkv_permutation_is_bijective() {
        let rows = 3 * 56 * 128;
        let p = (0..rows)
            .map(|r| crate::quantize::original_row("blocks.0.attn.qkv_proj.weight", r))
            .collect::<BTreeSet<_>>();
        assert_eq!(p, (0..rows).collect());
        assert_eq!(
            crate::quantize::original_row("blocks.0.attn.qkv_proj.weight", 128),
            56 * 128
        );
    }
}
