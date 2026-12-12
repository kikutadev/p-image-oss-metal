//! Local BF16 to packed affine Q4 G64 conversion. No tensor runtime.
use crate::{
    checkpoint::{Checkpoint, Format},
    native_metal::{bf16, from_bf16},
};
use anyhow::{Context, Result, ensure};
use safetensors::tensor::{Dtype, TensorView, serialize_to_file};
use std::{
    collections::{BTreeMap, HashMap},
    fs,
    path::Path,
};
const GROUP: usize = 64;
const LIMIT: usize = 768 * 1024 * 1024;

fn projection(key: &str) -> bool {
    (key.starts_with("blocks.") || key.starts_with("token_refiner.blocks."))
        && [
            ".attn.qkv_proj.weight",
            ".attn.out_proj.weight",
            ".mlp.fc1.weight",
            ".mlp.fc2.weight",
        ]
        .iter()
        .any(|s| key.ends_with(s))
}
// G64 affine quantization: select the endpoint with larger magnitude, adjust
// the scale to land on that endpoint, pack low nibble first, then store BF16
// scales and biases. Reference: MLX affine_quantize (MIT; see NOTICE.md).
fn quantize_group(bytes: &[u8]) -> Result<([u8; 32], u16, u16)> {
    let x: [f32; 64] =
        std::array::from_fn(|i| from_bf16(u16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]])));
    let mut lo = f32::INFINITY;
    let mut hi = f32::NEG_INFINITY;
    for v in x {
        ensure!(v.is_finite(), "nonfinite source weight");
        lo = lo.min(v);
        hi = hi.max(v);
    }
    let mut scale = ((hi - lo) / 15.).max(1e-7);
    let edge = if lo.abs() > hi.abs() {
        lo
    } else {
        scale = -scale;
        hi
    };
    let q0 = (edge / scale).round_ties_even();
    let bias = if q0 != 0. {
        scale = edge / q0;
        edge
    } else {
        0.
    };
    let mut packed = [0; 32];
    for (i, v) in x.iter().enumerate() {
        let q = ((v - bias) / scale).round_ties_even().clamp(0., 15.) as u8;
        packed[i / 2] |= q << (4 * (i % 2));
    }
    Ok((packed, bf16(scale), bf16(bias)))
}
pub(crate) fn original_row(key: &str, row: usize) -> usize {
    if key.ends_with(".attn.qkv_proj.weight") {
        original_qkv_row(row)
    } else {
        row
    }
}
// Original [Q all heads, K all heads, V all heads] -> [head,Q/K/V,128].
pub(crate) fn original_qkv_row(row: usize) -> usize {
    let head = row / (3 * 128);
    let part = (row / 128) % 3;
    (part * 56 + head) * 128 + row % 128
}
struct Tensor {
    key: String,
    dtype: Dtype,
    shape: Vec<usize>,
    data: Vec<u8>,
}
fn convert_projection(key: &str, view: TensorView<'_>) -> Result<Vec<Tensor>> {
    ensure!(
        view.dtype() == Dtype::BF16 && view.shape().len() == 2,
        "invalid projection {key}"
    );
    let (rows, cols) = (view.shape()[0], view.shape()[1]);
    ensure!(
        cols % GROUP == 0 && (!key.ends_with(".attn.qkv_proj.weight") || rows == 3 * 56 * 128),
        "invalid shape {key}"
    );
    let groups = cols / GROUP;
    let mut packed = Vec::with_capacity(rows * cols / 2);
    let mut scales = Vec::with_capacity(rows * groups * 2);
    let mut biases = Vec::with_capacity(rows * groups * 2);
    for row in 0..rows {
        let start = original_row(key, row) * cols * 2;
        for group in view.data()[start..start + cols * 2]
            .as_chunks::<{ GROUP * 2 }>()
            .0
        {
            let (w, s, b) = quantize_group(group)?;
            packed.extend_from_slice(&w);
            scales.extend_from_slice(&s.to_le_bytes());
            biases.extend_from_slice(&b.to_le_bytes());
        }
    }
    let stem = key.strip_suffix(".weight").unwrap();
    Ok(vec![
        Tensor {
            key: key.into(),
            dtype: Dtype::U32,
            shape: vec![rows, cols / 8],
            data: packed,
        },
        Tensor {
            key: format!("{stem}.scales"),
            dtype: Dtype::BF16,
            shape: vec![rows, groups],
            data: scales,
        },
        Tensor {
            key: format!("{stem}.biases"),
            dtype: Dtype::BF16,
            shape: vec![rows, groups],
            data: biases,
        },
    ])
}
struct Writer<'a> {
    root: &'a Path,
    tensors: Vec<Tensor>,
    bytes: usize,
    index: BTreeMap<String, String>,
    part: usize,
}
impl Writer<'_> {
    fn flush(&mut self) -> Result<()> {
        if self.tensors.is_empty() {
            return Ok(());
        }
        let name = format!("model-{:05}.safetensors", self.part);
        let views = self
            .tensors
            .iter()
            .map(|t| {
                Ok((
                    t.key.as_str(),
                    TensorView::new(t.dtype, t.shape.clone(), &t.data)?,
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        let metadata = HashMap::from([
            (
                "source".into(),
                format!("PrunaAI/P-Image-OSS-Comfy@{}", crate::setup::COMFY),
            ),
            (
                "modification_notice".into(),
                "Native affine Q4 G64 conversion; QKV rows interleaved.".into(),
            ),
        ]);
        serialize_to_file(views, Some(metadata), &self.root.join(&name))?;
        for t in self.tensors.drain(..) {
            self.index.insert(t.key, name.clone());
        }
        self.bytes = 0;
        self.part += 1;
        eprintln!("{name}");
        Ok(())
    }
    fn push(&mut self, tensors: Vec<Tensor>) -> Result<()> {
        let size = tensors.iter().map(|t| t.data.len()).sum::<usize>();
        if self.bytes + size > LIMIT {
            self.flush()?
        }
        self.bytes += size;
        self.tensors.extend(tensors);
        Ok(())
    }
}
pub fn convert(source: &Path, out: &Path) -> Result<()> {
    ensure!(!out.exists(), "Q4 output already exists");
    let cp = Checkpoint::open(source)?;
    ensure!(
        cp.format == Format::PublisherBf16
            && cp.block_count() == 50
            && cp.keys().count() == 531
            && cp.view("adaln_t_table")?.shape() == [4097, 16],
        "unexpected publisher checkpoint"
    );
    ensure!(cp.verify_projections()? == 200, "missing projections");
    let parent = out.parent().context("invalid Q4 output")?;
    // Staging is on the same volume and is removed on failure.
    let stage = tempfile::Builder::new()
        .prefix(".q4-building-")
        .tempdir_in(parent)?;
    let root = stage.path();
    let mut writer = Writer {
        root,
        tensors: Vec::new(),
        bytes: 0,
        index: BTreeMap::new(),
        part: 1,
    };
    for key in cp.keys() {
        let t = cp.view(key)?;
        if projection(key) {
            writer.push(convert_projection(key, t)?)?
        } else {
            writer.push(vec![Tensor {
                key: key.into(),
                dtype: t.dtype(),
                shape: t.shape().to_vec(),
                data: t.data().to_vec(),
            }])?
        }
    }
    writer.flush()?;
    let cfg = serde_json::json!({"hidden_size":5376,"num_layers":50,"token_refiner_num_layers":2,"num_attention_heads":56,"attention_head_dim":128,"ffn_hidden_size":14336,"latents_dim":24,"audio_latents_dim":32,"patch_size":[1,2,2],"text_dim":5120,"timestep_input_dim":256,"time_embed_hidden_size":5376,"time_embed_dim":16,"adaln_out_features":96768,"final_adaln_out_features":10752,"rope_inv_freq_len":16,"rope_theta":10000.0,"norm_eps":1e-5,"qk_norm_eps":1e-5,"final_norm_eps":1e-5,"adaln_curve_grid":4097});
    for (name, v) in [
        ("config.json", cfg),
        (
            "quant_config.json",
            serde_json::json!({"bits":4,"group_size":64,"quantize_adaln":false,"source_revision":crate::setup::COMFY,"converter":"native-metal","activation_weighted_fit":false}),
        ),
        (
            "model.safetensors.index.json",
            serde_json::json!({"weight_map":writer.index}),
        ),
    ] {
        fs::write(root.join(name), serde_json::to_vec_pretty(&v)?)?;
    }
    let converted = Checkpoint::open(root)?;
    converted.verify_against(&cp)?;
    ensure!(
        converted.keys().count() == 947,
        "unexpected converted tensor count"
    );
    // The original publisher notices accompany the modified local checkpoint.
    let licenses = source
        .parent()
        .and_then(Path::parent)
        .context("missing publisher directory")?;
    for name in ["LICENSE", "LICENSE-APACHE", "NOTICE"] {
        fs::copy(licenses.join(name), root.join(name))?;
    }
    use std::io::Write;
    fs::OpenOptions::new().append(true).open(root.join("NOTICE"))?.write_all(b"\nModified locally by P-Image-OSS Metal: affine Q4 G64 conversion and interleaved QKV rows.\n")?;
    ensure!(!out.exists(), "Q4 output appeared during conversion");
    fs::rename(root, out)?;
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn zero_and_constant_groups() -> Result<()> {
        for v in [0., -0.25, 0.25] {
            let mut bytes = Vec::new();
            for _ in 0..64 {
                bytes.extend_from_slice(&bf16(v).to_le_bytes());
            }
            let (w, s, b) = quantize_group(&bytes)?;
            for q in w {
                assert_eq!(from_bf16(s) * f32::from(q & 15) + from_bf16(b), v);
                assert_eq!(from_bf16(s) * f32::from(q >> 4) + from_bf16(b), v);
            }
        }
        Ok(())
    }
    #[test]
    #[ignore = "requires installed publisher and G64 reference weights"]
    fn real_reference_groups() -> Result<()> {
        let layout = crate::model::ModelLayout::new(crate::model::model_dir()?);
        let original = Checkpoint::open(&layout.checkpoint(crate::model::Model::Bf16))?;
        let reference = Checkpoint::open(&layout.checkpoint(crate::model::Model::Q4))?;
        let mut count = 0;
        let mut wd = 0;
        let mut sd = 0;
        let mut bd = 0;
        for key in original.keys().filter(|k| projection(k)) {
            let src = original.view(key)?;
            let w = reference.view(key)?;
            let stem = key.strip_suffix(".weight").unwrap();
            let s = reference.view(&format!("{stem}.scales"))?;
            let b = reference.view(&format!("{stem}.biases"))?;
            let (rows, cols) = (src.shape()[0], src.shape()[1]);
            let ng = cols / 64;
            for row in (0..rows).step_by((rows / 17).max(1)) {
                for g in (0..ng).step_by((ng / 9).max(1)) {
                    let off = (original_row(key, row) * cols + g * 64) * 2;
                    let (qw, qs, qb) = quantize_group(&src.data()[off..off + 128])?;
                    let idx = row * ng + g;
                    wd += usize::from(qw != w.data()[idx * 32..idx * 32 + 32]);
                    sd += usize::from(qs.to_le_bytes() != s.data()[idx * 2..idx * 2 + 2]);
                    bd += usize::from(qb.to_le_bytes() != b.data()[idx * 2..idx * 2 + 2]);
                    count += 1;
                }
            }
        }
        eprintln!(
            "groups={count} packed differences={wd} scale differences={sd} bias differences={bd}"
        );
        assert_eq!((wd, sd, bd), (0, 0, 0));
        Ok(())
    }
}
