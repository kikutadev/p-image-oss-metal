//! Validated LoRA plans and bounded FP32 folding into streamed BF16 weights.
use crate::checkpoint::{Checkpoint, Format, Shard};
use anyhow::{Context, Result, ensure};
use safetensors::tensor::Dtype;
use std::{
    collections::{BTreeMap, BTreeSet},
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

#[derive(Clone, Debug)]
struct Pair {
    down: String,
    up: String,
    rank: usize,
    rows: usize,
    cols: usize,
    alpha: f32,
}

pub(crate) struct Adapter {
    weights: Shard,
    pairs: BTreeMap<String, Pair>,
    strength: f32,
}

fn aliases(cp: &Checkpoint) -> Result<BTreeMap<String, &str>> {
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
    Ok(aliases)
}
impl Adapter {
    fn load(
        cp: &Checkpoint,
        aliases: &BTreeMap<String, &str>,
        path: &Path,
        strength: f32,
    ) -> Result<Self> {
        ensure!(strength.is_finite(), "nonfinite LoRA strength");
        ensure!(path.is_file(), "expected a single LoRA safetensors file");
        let adapter = Shard::open(path)?;
        let names = adapter.keys();
        let mut used = BTreeSet::new();
        let mut mapped = BTreeSet::new();
        let mut pairs = BTreeMap::new();
        for name in &names {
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
            let down = adapter.view(name)?;
            let up = adapter.view(&up_name)?;
            ensure!(
                down.shape().len() == 2 && up.shape().len() == 2,
                "not matrix {key}"
            );
            let rank = down.shape()[0];
            ensure!(
                rank > 0
                    && rank <= cols.min(base.shape()[0])
                    && down.shape()[1] == cols
                    && up.shape() == [base.shape()[0], rank],
                "shape mismatch {key}"
            );
            ensure!(
                [down.dtype(), up.dtype()]
                    .iter()
                    .all(|d| matches!(d, Dtype::BF16 | Dtype::F16 | Dtype::F32)),
                "unsupported adapter dtype {key}"
            );
            used.insert(name.to_owned());
            used.insert(up_name.clone());
            let alpha_name = format!("{stem}.alpha");
            let scale = if let Ok(t) = adapter.view(&alpha_name) {
                used.insert(alpha_name);
                alpha(t)?
            } else {
                rank as f32
            };
            ensure!(
                (strength * (scale / rank as f32)).is_finite(),
                "invalid LoRA scale"
            );
            pairs.insert(
                key.to_owned(),
                Pair {
                    down: name.to_owned(),
                    up: up_name,
                    rank,
                    rows: base.shape()[0],
                    cols,
                    alpha: scale,
                },
            );
        }
        ensure!(!mapped.is_empty(), "no supported LoRA pairs");
        ensure!(
            used.len() == names.len(),
            "unmapped or orphan adapter tensors"
        );
        Ok(Self {
            weights: adapter,
            pairs,
            strength,
        })
    }
    fn report(&self, format: Format) -> serde_json::Value {
        let ranks = self.pairs.values().map(|p| p.rank).collect::<BTreeSet<_>>();
        let refiners = self
            .pairs
            .keys()
            .filter(|k| k.starts_with("token_refiner."))
            .count();
        let qkv = self
            .pairs
            .keys()
            .filter(|k| k.ends_with(".attn.qkv_proj"))
            .count();
        serde_json::json!({"targets":self.pairs.len(),"core_targets":self.pairs.len()-refiners,"refiner_targets":refiners,"qkv_targets":qkv,"ranks":ranks,"checkpoint_format":format!("{:?}",format),"q4_qkv_row_remap_required":matches!(format,Format::AffineQ4{..}) && qkv>0,"runtime_applied":false})
    }
}

/// Load ordered adapters once, before creating the GPU runtime.
/// Exact zero bypasses all folding, but validates the selected adapter.
pub fn attach(cp: &mut Checkpoint, specs: &[(std::path::PathBuf, f32)]) -> Result<()> {
    ensure!(specs.len() <= 8, "at most eight LoRA adapters");
    let mut adapters = Vec::new();
    if specs.is_empty() {
        cp.loras.clear();
        return Ok(());
    }
    let aliases = aliases(cp)?;
    for (path, strength) in specs {
        let mut adapter = Adapter::load(cp, &aliases, path, *strength)?;
        if *strength == 0.0 {
            continue;
        }
        // A zero-alpha projection must not force a dense LoRA runtime.
        // Check its raw factors before dropping it, just as folding did.
        let inactive = adapter
            .pairs
            .iter()
            .filter(|(_, p)| adapter.strength * (p.alpha / p.rank as f32) == 0.)
            .map(|(k, p)| -> Result<String> {
                fold::validate_finite(&adapter.weights.view(&p.down)?)?;
                fold::validate_finite(&adapter.weights.view(&p.up)?)?;
                Ok(k.clone())
            })
            .collect::<Result<Vec<_>>>()?;
        for key in inactive {
            adapter.pairs.remove(&key);
        }
        if !adapter.pairs.is_empty() {
            adapters.push(adapter);
        }
    }
    drop(aliases);
    cp.loras = adapters;
    Ok(())
}
pub fn inspect(cp: &Checkpoint, path: &Path) -> Result<serde_json::Value> {
    Ok(Adapter::load(cp, &aliases(cp)?, path, 1.0)?.report(cp.format))
}

mod fold;
pub(crate) use fold::Fold;
#[cfg(test)]
use fold::{FoldPair, Up, f16_to_f32, floats};

/// Expose the native checkpoint's exact logical projection dimensions and
/// accepted aliases without materializing any dense weights.
pub fn targets_command(args: &[String]) -> Result<()> {
    ensure!(args.len() == 1, "usage: lora-targets CHECKPOINT");
    let cp = Checkpoint::open(Path::new(&args[0]))?;
    let names = aliases(&cp)?;
    let mut targets = BTreeMap::new();
    for &key in names.values() {
        if targets.contains_key(key) {
            continue;
        }
        cp.verify_linear(key)?;
        let view = cp.view(&format!("{key}.weight"))?;
        let cols = view.shape()[1]
            * if matches!(cp.format, Format::AffineQ4 { .. }) {
                8
            } else {
                1
            };
        targets.insert(key, [view.shape()[0], cols]);
    }
    ensure!(
        targets.len() == 208 && cp.block_count() == 50,
        "unsupported P-Image projection layout"
    );
    println!(
        "{}",
        serde_json::json!({"targets":targets,"aliases":names,"sigmas":crate::native_metal::SIGMAS})
    );
    Ok(())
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
    fn fold_accumulates_ordered_adapters_in_fp32() -> Result<()> {
        use crate::native_metal::{bf16, from_bf16};
        let mut fold = Fold {
            pairs: vec![
                FoldPair {
                    down: vec![1., 2., 3., 4., 5., 6.],
                    up: Up::Dense(vec![1., 2., 3., 4., 5., 6.]),
                    rank: 2,
                    scale: 0.5,
                },
                FoldPair {
                    down: vec![2., 3., 4.],
                    up: Up::Dense(vec![1., 2., 3.]),
                    rank: 1,
                    scale: -0.25,
                },
            ],
            rows: 3,
            cols: 3,
            scratch: Vec::new(),
            up_scratch: Vec::new(),
        };
        let mut words = [bf16(1.); 9];
        fold.apply(0, &mut words[..3])?;
        fold.apply(1, &mut words[3..])?;
        for r in 0..3 {
            for c in 0..3 {
                let expected = 1.
                    + 0.5
                        * ((2 * r + 1) as f32 * (c + 1) as f32
                            + (2 * r + 2) as f32 * (c + 4) as f32)
                    - 0.25 * (r + 1) as f32 * (c + 2) as f32;
                assert_eq!(from_bf16(words[r * 3 + c]), from_bf16(bf16(expected)));
            }
        }
        assert!(fold.apply(3, &mut words[..3]).is_err());
        Ok(())
    }
    #[test]
    fn fp16_conversion_covers_subnormal_and_nonfinite() {
        assert_eq!(f16_to_f32(0x3c00), 1.);
        assert_eq!(f16_to_f32(0xc000), -2.);
        assert_eq!(f16_to_f32(1), 2f32.powi(-24));
        assert_eq!(f16_to_f32(0x8000).to_bits(), (-0f32).to_bits());
        assert!(f16_to_f32(0x7c00).is_infinite());
        assert!(f16_to_f32(0x7e00).is_nan());
    }
    #[test]
    #[ignore = "CPU-only actual installed checkpoint and adapter factors"]
    fn actual_lora_fold_matches_scalar_reference() -> Result<()> {
        use crate::native_metal::{bf16, from_bf16};
        let path = std::path::PathBuf::from(std::env::var("P_IMAGE_TEST_LORA")?);
        let mut cp = Checkpoint::open(Path::new(&std::env::var("P_IMAGE_TEST_CHECKPOINT")?))?;
        attach(&mut cp, &[(path.clone(), 0.)])?;
        assert!(!cp.has_loras());
        attach(&mut cp, &[(path, 0.65)])?;
        let keys = cp.loras[0].pairs.keys().cloned().collect::<Vec<_>>();
        let mut checked = 0;
        let mut max_error = 0f32;
        for key in keys {
            let pair = &cp.loras[0].pairs[&key];
            let (rows, cols) = (pair.rows, pair.cols);
            let mut fold = Fold::prepare(&cp, &key, rows, cols)?;
            let first = if key.ends_with(".attn.qkv_proj") {
                128
            } else {
                rows / 2
            };
            // Compare using the actual dequantized base row, not a constant.
            let packed = cp.view(&format!("{key}.weight"))?;
            let scales = cp.view(&format!("{key}.scales"))?;
            let biases = cp.view(&format!("{key}.biases"))?;
            let g = cols / 64;
            let mut words = (0..cols)
                .map(|c| {
                    let byte = packed.data()[first * cols / 2 + c / 2];
                    let q = (byte >> (4 * (c % 2))) & 15;
                    let i = (first * g + c / 64) * 2;
                    let a = from_bf16(u16::from_le_bytes([scales.data()[i], scales.data()[i + 1]]));
                    let b = from_bf16(u16::from_le_bytes([biases.data()[i], biases.data()[i + 1]]));
                    bf16(f32::from(q).mul_add(a, b))
                })
                .collect::<Vec<_>>();
            let base = words.clone();
            fold.apply(first, &mut words)?;
            let up = floats(cp.loras[0].weights.view(&pair.up)?)?;
            let down = floats(cp.loras[0].weights.view(&pair.down)?)?;
            let original = if key.ends_with(".attn.qkv_proj") {
                crate::quantize::original_row(&format!("{key}.weight"), first)
            } else {
                first
            };
            for c in [0, cols / 2, cols - 1] {
                let sum = (0..pair.rank)
                    .map(|r| up[original * pair.rank + r] as f64 * down[r * cols + c] as f64)
                    .sum::<f64>();
                let expected = from_bf16(bf16(
                    (from_bf16(base[c]) as f64
                        + sum * 0.65 * (pair.alpha as f64 / pair.rank as f64))
                        as f32,
                ));
                let got = from_bf16(words[c]);
                let error = (got - expected).abs();
                max_error = max_error.max(error);
                assert!(
                    error <= 1e-7_f32.max(expected.abs() * 0.008),
                    "{key} {c}: {got} vs {expected}"
                );
                checked += 1;
            }
        }
        eprintln!("actual adapter scalar checks: {checked}, maximum BF16 error: {max_error}");
        Ok(())
    }
    #[test]
    #[ignore = "CPU-only real projection folding throughput"]
    fn actual_lora_stripe_benchmark() -> Result<()> {
        use crate::native_metal::bf16;
        let path = std::path::PathBuf::from(std::env::var("P_IMAGE_TEST_LORA")?);
        let mut cp = Checkpoint::open(Path::new(&std::env::var("P_IMAGE_TEST_CHECKPOINT")?))?;
        attach(&mut cp, &[(path, 0.65)])?;
        let key = "blocks.0.mlp.fc1";
        let p = &cp.loras[0].pairs[key];
        let cols = p.cols;
        let rows = 4096.min(p.rows);
        let mut baseline = Vec::new();
        for stripe in [64, 256, 512, 1024] {
            let mut fold = Fold::prepare(&cp, key, p.rows, cols)?;
            let mut weights = vec![bf16(0.015625); rows * cols];
            let start = std::time::Instant::now();
            for (i, w) in weights.chunks_mut(stripe * cols).enumerate() {
                fold.apply(i * stripe, w)?;
            }
            let elapsed = start.elapsed().as_secs_f64();
            let different = if baseline.is_empty() {
                baseline = weights;
                0
            } else {
                baseline
                    .iter()
                    .zip(weights)
                    .filter(|(a, b)| **a != *b)
                    .count()
            };
            eprintln!(
                "stripe {stripe}: {elapsed:.6} s, different BF16 words {different}, rows {rows} cols {cols} rank {}",
                p.rank
            );
        }
        Ok(())
    }
    #[test]
    #[ignore = "CPU-only paired scalar/NEON fold benchmark on a real adapter"]
    fn actual_lora_neon_paired() -> Result<()> {
        use crate::native_metal::bf16;
        let path = std::path::PathBuf::from(std::env::var("P_IMAGE_TEST_LORA")?);
        let mut cp = Checkpoint::open(Path::new(&std::env::var("P_IMAGE_TEST_CHECKPOINT")?))?;
        attach(&mut cp, &[(path, 0.65)])?;
        let key = "blocks.0.mlp.fc1";
        let p = &cp.loras[0].pairs[key];
        let cols = p.cols;
        let rows = 4096.min(p.rows);
        let original = (0..rows * cols)
            .map(|i| bf16(((i % 127) as f32 - 63.) * 0.0005))
            .collect::<Vec<_>>();
        let mut fold = Fold::prepare(&cp, key, p.rows, cols)?;
        let mut results = [Vec::<f64>::new(), Vec::new()];
        for repeat in 0..3 {
            let mut outputs = [Vec::new(), Vec::new()];
            for variant in [repeat % 2, 1 - repeat % 2] {
                let mut weights = original.clone();
                let start = std::time::Instant::now();
                for (i, w) in weights.chunks_mut(64 * cols).enumerate() {
                    if variant == 0 {
                        fold.apply_scalar_reference(i * 64, w)?;
                    } else {
                        fold.apply(i * 64, w)?;
                    }
                }
                results[variant].push(start.elapsed().as_secs_f64());
                outputs[variant] = weights;
            }
            assert_eq!(outputs[0], outputs[1], "paired BF16 mismatch");
        }
        for times in &mut results {
            times.sort_by(f64::total_cmp);
        }
        eprintln!(
            "paired scalar / NEON medians: {:.6} / {:.6} s; {} exact words per repeat; rank {}",
            results[0][1],
            results[1][1],
            rows * cols,
            p.rank
        );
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
