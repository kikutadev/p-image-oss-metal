//! Model-specific block with explicit GPU buffer lifetimes and no MLX.
use super::*;
use safetensors::tensor::Dtype as ST;

const H: u32 = 5376;
const HEADS: u32 = 56;
const D: u32 = 128;
const A: u32 = HEADS * D;
const F: u32 = 14336;

#[cfg(feature = "native-gemm-tuning")]
const ATTENTION_TRIALS: &[(&str, u32)] = &[
    ("attention_register4", 4),
    ("attention_register4_pad8", 4),
    ("attention_register4_pad16", 4),
    ("attention_register4_pad32", 4),
    ("attention_register2_pad8", 2),
    ("attention_register8_pad8", 8),
    ("attention_ping4_pad8", 4),
    ("attention_ping8_pad8", 8),
    ("attention_ping8_pad0", 8),
    ("attention_ping8_pad16", 8),
    ("attention_load2_g8", 8),
    ("attention_load2_g4", 4),
    ("attention_load3_g8", 8),
    ("attention_load3_g4", 4),
    ("attention_wide1_g8", 8),
    ("attention_wide2_g8", 8),
    ("attention_wide3_g8", 8),
    ("attention_wide2_g4", 4),
];

#[cfg(feature = "native-gemm-tuning")]
const HALF_SHAPES: &[(u32, u32, &str)] = &[
    (64, 64, "gemm_prepared_half8"),
    (128, 64, "gemm_half_shape_128_64"),
    (64, 128, "gemm_half_shape_64_128"),
    (32, 64, "gemm_half_shape_32_64"),
    (64, 32, "gemm_half_shape_64_32"),
    (128, 32, "gemm_half_shape_128_32"),
    (32, 128, "gemm_half_shape_32_128"),
    (64, 64, "gemm_half_shape_64_64_ping"),
    (128, 64, "gemm_half_shape_128_64_ping"),
    (64, 128, "gemm_half_shape_64_128_ping"),
    (64, 64, "gemm_half_shape_64_64_direct"),
    (64, 64, "gemm_half_shape_wideload8"),
    (64, 64, "gemm_half_shape_wideload16"),
    (64, 64, "gemm_half_shape_wideload8_ping"),
];
#[cfg(feature = "native-gemm-tuning")]
const Q4_FUSED: &[(u32, u32, &str)] = &[
    (64, 64, "gemm_q4_64_64_8"),
    (64, 64, "gemm_q4_64_64_16"),
    (64, 64, "gemm_q4_64_64_32"),
    (64, 64, "gemm_q4_64_64_64"),
    (128, 64, "gemm_q4_128_64_16"),
    (64, 128, "gemm_q4_64_128_16"),
    (64, 64, "gemm_q4_64_64_16_ping"),
    (64, 64, "gemm_q4_lut_8"),
    (64, 64, "gemm_q4_lut_16"),
    (64, 64, "gemm_q4_lut_32"),
    (64, 64, "gemm_q4_lut_64"),
    (64, 64, "gemm_q4_lut_16_ping"),
];
#[cfg(feature = "native-gemm-tuning")]
const GROUP_TILES: &[(u32, u32, u64, &str)] = &[
    (64, 64, 128, "gemm_prepared_half8"),
    (32, 64, 64, "gemm_groups_32_64_1_2_8"),
    (64, 32, 64, "gemm_groups_64_32_2_1_8"),
    (64, 64, 128, "gemm_groups_64_64_1_4_8"),
    (64, 64, 128, "gemm_groups_64_64_4_1_8"),
    (64, 64, 256, "gemm_groups_64_64_2_4_8"),
    (64, 64, 256, "gemm_groups_64_64_4_2_8"),
    (64, 128, 256, "gemm_groups_64_128_2_4_8"),
    (128, 64, 256, "gemm_groups_128_64_4_2_8"),
    (64, 64, 256, "gemm_groups_64_64_2_4_16"),
    (64, 64, 256, "gemm_groups_64_64_4_2_16"),
];
pub(super) struct Pipelines {
    rms: ComputePipelineState,
    #[cfg(feature = "native-gemm-tuning")]
    fused_rms: ComputePipelineState,
    #[cfg(feature = "native-gemm-tuning")]
    fused_gate: [ComputePipelineState; 4],
    residual: ComputePipelineState,
    qkv: ComputePipelineState,
    #[cfg(feature = "native-gemm-tuning")]
    qkv_half: ComputePipelineState,
    attention: ComputePipelineState,
    attention_shared4: ComputePipelineState,
    attention_register8: ComputePipelineState,
    attention_float_stage: ComputePipelineState,
    #[cfg(test)]
    attention_test_override: bool,
    #[cfg(test)]
    attention_lane_pack: Option<ComputePipelineState>,
    #[cfg(test)]
    attention_test_groups: u32,
    #[cfg(test)]
    attention_test_queries: u32,
    #[cfg(test)]
    phase_profile: bool,
    attention_wide: ComputePipelineState,
    #[cfg(feature = "native-gemm-tuning")]
    attention_mixed: [ComputePipelineState; 10],
    #[cfg(feature = "native-gemm-tuning")]
    attention_pack_half: ComputePipelineState,

    attention_checked: ComputePipelineState,
    #[cfg(test)]
    attention_checked_fallback: Option<ComputePipelineState>,

    attention_pack_checked: ComputePipelineState,
    #[cfg(feature = "native-gemm-tuning")]
    attention_check_tiles: ComputePipelineState,
    #[cfg(feature = "native-gemm-tuning")]
    attention_pack_tiles: ComputePipelineState,
    #[cfg(feature = "native-gemm-tuning")]
    attention_trials: Vec<ComputePipelineState>,

    half_pack: ComputePipelineState,
    #[cfg(feature = "native-gemm-tuning")]
    q4_fused: Vec<ComputePipelineState>,
    #[cfg(feature = "native-gemm-tuning")]
    q4_lut: ComputePipelineState,
    cpu_half_gemm: ComputePipelineState,
    half_tile_pack: ComputePipelineState,
    half_tile_gemm: ComputePipelineState,
    half_fragment_gemm: ComputePipelineState,
    half_fragment_pack: ComputePipelineState,
    #[cfg(test)]
    half_tile_geometry: (u32, u32, u64),
    #[cfg(test)]
    half_tile_targeted: Option<ComputePipelineState>,
    #[cfg(test)]
    fragment_pipelines: Option<[ComputePipelineState; 3]>,
    fragment_threads: u64,
    #[cfg(not(feature = "native-gemm-tuning"))]
    fragment_gate: Option<ComputePipelineState>,

    #[cfg(feature = "native-gemm-tuning")]
    pack_weight: ComputePipelineState,
    #[cfg(feature = "native-gemm-tuning")]
    packed_gemm: [ComputePipelineState; 3],
    #[cfg(feature = "native-gemm-tuning")]
    half_gemm: [ComputePipelineState; 9],
    #[cfg(feature = "native-gemm-tuning")]
    half_shapes: Vec<ComputePipelineState>,
    #[cfg(feature = "native-gemm-tuning")]
    group_tiles: Vec<ComputePipelineState>,
    #[cfg(feature = "native-gemm-tuning")]
    half_scale: ComputePipelineState,
    condition: ComputePipelineState,
}
impl Pipelines {
    pub(super) fn new(p: &impl Fn(&str) -> Result<ComputePipelineState>) -> Result<Self> {
        Ok(Self {
            rms: p("rms_modulate")?,
            #[cfg(feature = "native-gemm-tuning")]
            fused_rms: p("residual_rms_fused")?,
            #[cfg(feature = "native-gemm-tuning")]
            fused_gate: [
                p("gemm_gate_bf16")?,
                p("gemm_gate_half")?,
                p("gemm_gate_bf16_compact")?,
                p("gemm_gate_half_compact")?,
            ],
            residual: p("gated_residual")?,
            qkv: p("qkv_norm_rope")?,
            #[cfg(feature = "native-gemm-tuning")]
            qkv_half: p("qkv_norm_rope_half")?,
            attention: p("attention_online")?,
            attention_shared4: p("attention_shared4")?,
            attention_register8: p("attention_register8_pad8")?,
            attention_float_stage: p("attention_float_stage8_skip")?,
            #[cfg(test)]
            attention_test_override: false,
            #[cfg(test)]
            attention_lane_pack: None,
            #[cfg(test)]
            attention_test_groups: 8,
            #[cfg(test)]
            attention_test_queries: 64,
            #[cfg(test)]
            phase_profile: false,
            attention_wide: p("attention_wide1_g8")?,
            #[cfg(feature = "native-gemm-tuning")]
            attention_pack_half: p("attention_pack_half")?,

            attention_checked: p("attention_checked_qk")?,
            #[cfg(test)]
            attention_checked_fallback: None,

            attention_pack_checked: p("attention_pack_checked")?,
            #[cfg(feature = "native-gemm-tuning")]
            attention_check_tiles: p("attention_check_tiles")?,
            #[cfg(feature = "native-gemm-tuning")]
            attention_pack_tiles: p("attention_pack_tiles")?,
            #[cfg(feature = "native-gemm-tuning")]
            attention_mixed: [
                p("attention_half_qk")?,
                p("attention_half_pv")?,
                p("attention_half_both")?,
                p("attention_prepacked_qk")?,
                p("attention_prepacked_pv")?,
                p("attention_prepacked_both")?,
                p("attention_skip_rescale")?,
                p("attention_key32")?,
                p("attention_key32_qk")?,
                p("attention_key32_skip")?,
            ],
            #[cfg(feature = "native-gemm-tuning")]
            attention_trials: ATTENTION_TRIALS
                .iter()
                .map(|(name, _)| p(name))
                .collect::<Result<Vec<_>>>()?,

            half_pack: p("half_pack64")?,
            #[cfg(feature = "native-gemm-tuning")]
            q4_lut: p("q4_group_lut")?,
            #[cfg(feature = "native-gemm-tuning")]
            q4_fused: Q4_FUSED
                .iter()
                .map(|&(_, _, n)| p(n))
                .collect::<Result<Vec<_>>>()?,
            cpu_half_gemm: p("gemm_prepared_half8")?,
            half_tile_pack: p("half_pack64_tiled8")?,
            half_tile_gemm: p("gemm_half_tile_both8")?,
            half_fragment_gemm: p("gemm_fragment_packed_wide_n")?,
            half_fragment_pack: p("half_pack64_fragments")?,
            #[cfg(test)]
            half_tile_geometry: (64, 64, 128),
            #[cfg(test)]
            half_tile_targeted: None,
            #[cfg(test)]
            fragment_pipelines: None,
            fragment_threads: 64,
            #[cfg(not(feature = "native-gemm-tuning"))]
            fragment_gate: Some(p("gemm_fragment_gate")?),

            #[cfg(feature = "native-gemm-tuning")]
            pack_weight: p("pack_weight_tile")?,
            #[cfg(feature = "native-gemm-tuning")]
            packed_gemm: [
                p("gemm_packed_64_64")?,
                p("gemm_packed_64_128")?,
                p("gemm_packed_128_64")?,
            ],
            #[cfg(feature = "native-gemm-tuning")]
            half_gemm: [
                p("gemm_prepared_half8")?,
                p("gemm_prepared_half16")?,
                p("gemm_prepared_half32")?,
                p("gemm_inline_half8")?,
                p("gemm_inline_half16")?,
                p("gemm_inline_half32")?,
                p("gemm_load_half8")?,
                p("gemm_load_half16")?,
                p("gemm_load_half32")?,
            ],
            #[cfg(feature = "native-gemm-tuning")]
            half_scale: p("half_scale64")?,
            #[cfg(feature = "native-gemm-tuning")]
            group_tiles: GROUP_TILES
                .iter()
                .map(|&(_, _, _, n)| p(n))
                .collect::<Result<Vec<_>>>()?,
            #[cfg(feature = "native-gemm-tuning")]
            half_shapes: HALF_SHAPES
                .iter()
                .map(|&(_, _, n)| p(n))
                .collect::<Result<Vec<_>>>()?,
            condition: p("condition_project")?,
        })
    }
}

/// Prepared inputs, same layout as the original core block. No dependency on
/// how conditioning or timestep tables were generated.
pub struct BlockInput<'a> {
    pub tokens: u32,
    pub x: &'a [u16],
    pub rows: &'a [u32],
    pub cos: &'a [u16],
    pub sin: &'a [u16],
    pub modulation: [&'a [u16]; 6],
}
/// Second, exclusively owned BF16 parameter set for CPU/GPU overlap.
/// No GPU operation uses these buffers until the loader has joined.
pub(super) struct SpareCoreWeights {
    norms: [Buffer; 4],
    weights: [Buffer; 4],

    weight_scales: Option<[Buffer; 4]>,
}
// One packed block, independently owned while the current block executes.
pub(super) struct PackedCoreWeights {
    norms: [Buffer; 4],
    projections: [[Buffer; 3]; 4],
}
const PROJECTIONS: [(&str, u32, u32); 4] = [
    ("attn.qkv_proj", 3 * A, H),
    ("attn.out_proj", H, A),
    ("mlp.fc1", 2 * F, H),
    ("mlp.fc2", H, F),
];
const NORMS: [(&str, u32); 4] = [
    ("norm1.weight", H),
    ("norm2.weight", H),
    ("attn.q_norm.weight", D),
    ("attn.k_norm.weight", D),
];

pub struct HalfWorkspace {
    a: Buffer,
    #[cfg(test)]
    fragment_weight: Option<Buffer>,
    #[cfg(feature = "native-gemm-tuning")]
    b: Buffer,
    sa: Buffer,
    #[cfg(feature = "native-gemm-tuning")]
    sb: Buffer,
}
pub struct CoreBlock {
    tokens: u32,
    table_len: usize,
    format: Format,
    pub(super) x: Buffer,
    rows: Buffer,
    cos: Buffer,
    sin: Buffer,
    modulation: [Buffer; 6],
    norms: [Buffer; 4],
    weights: [Buffer; 4],
    packed_staging: Option<[Buffer; 3]>,
    cached_weights: bool,
    compact: bool,
    gate_compact: bool,

    qk_flags: Option<Buffer>,
    #[cfg(feature = "native-gemm-tuning")]
    qk_tiles: Option<Buffer>,
    h1: Buffer,
    qkv: Buffer,
    q: Buffer,
    k: Buffer,
    v: Buffer,
    attn: Buffer,
    attention: Buffer,
    residual: Buffer,
    h2: Buffer,
    gate_value: Buffer,
    hidden: Buffer,
    mlp: Buffer,
    pub(super) output: Buffer,
    ready: bool,

    half_workspace: Option<HalfWorkspace>,
    #[cfg(feature = "native-gemm-tuning")]
    packed_workspace: Option<Buffer>,

    weight_scales: Option<[Buffer; 4]>,
}
pub struct BlockTrace<'a> {
    pub h1: &'a [u16],
    pub attention: &'a [u16],
    pub residual1: &'a [u16],
    pub h2: &'a [u16],
    /// FC1 gate/value and SwiGLU data are live after the completed block.
    pub gate_value: &'a [u16],
    pub hidden: &'a [u16],
    pub mlp: &'a [u16],
    pub output: &'a [u16],
}
impl CoreBlock {
    #[cfg(test)]
    pub(super) fn activation_capacity(&self) -> u64 {
        let mut seen = std::collections::HashSet::new();
        [
            &self.x,
            &self.output,
            &self.h1,
            &self.h2,
            &self.qkv,
            &self.q,
            &self.k,
            &self.v,
            &self.attn,
            &self.attention,
            &self.residual,
            &self.gate_value,
            &self.hidden,
            &self.mlp,
        ]
        .into_iter()
        .filter(|b| seen.insert(b.contents() as usize))
        .map(|b| b.length())
        .sum()
    }
    pub(super) fn uses_cpu_weights(&self) -> bool {
        self.format == Format::PublisherBf16 || self.packed_staging.is_none()
    }
    pub fn trace(&self) -> BlockTrace<'_> {
        assert!(
            self.ready && !self.compact,
            "trace requires completed noncompact block"
        );
        BlockTrace {
            h1: read_words(&self.h1),
            attention: read_words(&self.attention),
            residual1: read_words(&self.residual),
            h2: read_words(&self.h2),
            gate_value: read_words(&self.gate_value),
            hidden: read_words(&self.hidden),
            mlp: read_words(&self.mlp),
            output: read_words(&self.output),
        }
    }
}
fn linear_groups(n: u32) -> MTLSize {
    MTLSize {
        width: u64::from(n.div_ceil(128)),
        height: 1,
        depth: 1,
    }
}
fn groups(x: u32, y: u32) -> MTLSize {
    MTLSize {
        width: u64::from(x),
        height: u64::from(y),
        depth: 1,
    }
}
// Every caller owns the staging/weight buffer and has waited for GPU
// completion. CPU writes and GPU reads therefore never overlap.
fn refill(dest: &Buffer, bytes: &[u8]) -> Result<()> {
    ensure!(
        bytes.len() as u64 <= dest.length(),
        "staging buffer too small"
    );
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), dest.contents().cast::<u8>(), bytes.len());
    }
    Ok(())
}
mod execution;
mod packing;
mod projection;
#[cfg(any(test, feature = "native-gemm-tuning"))]
mod research;
#[cfg(test)]
mod tests;
mod weights;

#[cfg(all(test, target_arch = "aarch64"))]
use packing::expand_q4_half_cpu_order;
#[cfg(all(test, target_arch = "aarch64"))]
use packing::fragment_weight_cpu;
#[cfg(target_arch = "aarch64")]
use packing::{expand_q4_cpu, expand_q4_fragment_tile_cpu, expand_q4_half_cpu};
#[cfg(target_arch = "aarch64")]
pub(super) use packing::{pack_half_cpu_group, pack_half_cpu_group_tiled};

impl Runtime {
    /// The connector's 5120-wide BF16 rows -> 5376-wide refined text.
    /// Both refiner blocks are ordinary residual blocks without RoPE or AdaLN.
    pub fn refine_text(&self, cp: &Checkpoint, cond: &[u16]) -> Result<Vec<u16>> {
        ensure!(
            !cond.is_empty() && cond.len().is_multiple_of(5120),
            "invalid connector shape"
        );
        let m = u32::try_from(cond.len() / 5120)?;
        ensure!(m <= 1024, "unsupported text token count");
        let w = cp.view("condition_proj.weight")?;
        let bias = cp.view("condition_proj.bias")?;
        ensure!(
            w.dtype() == ST::BF16
                && w.shape() == [H as usize, 5120]
                && bias.dtype() == ST::BF16
                && bias.shape() == [H as usize],
            "invalid condition projection"
        );
        let w = self.upload(w.data())?;
        let bias = self.upload(bias.data())?;
        let cond = self.upload(words_as_bytes(cond))?;
        let empty = vec![0u16; m as usize * H as usize];
        let cos = vec![bf16(1.); m as usize * 96];
        let sin = vec![0u16; m as usize * 96];
        let rows = vec![0u32; m as usize];
        let zero = vec![0u16; H as usize];
        let one = vec![bf16(1.); H as usize];
        let mut b = self.core_block_prefix(
            cp,
            "token_refiner.blocks.0",
            BlockInput {
                tokens: m,
                x: &empty,
                rows: &rows,
                cos: &cos,
                sin: &sin,
                modulation: [&zero, &zero, &one, &zero, &zero, &one],
            },
            false,
            false,
        )?;
        self.dispatch(
            &self.core.condition,
            &[&cond, &w, &bias, &b.x],
            Shape { m, n: H, k: 5120 },
            groups((m * H).div_ceil(4), 1),
            128,
        )?;
        self.run_core_block(&mut b)?;
        self.refill_core_weights(
            cp,
            "token_refiner.blocks.1",
            &b.norms,
            &b.weights,
            b.packed_staging.as_ref(),
            b.weight_scales.as_ref(),
        )?;
        std::mem::swap(&mut b.x, &mut b.output);
        b.ready = false;
        self.run_core_block(&mut b)?;
        let w = cp.view("token_refiner.final_norm.weight")?;
        ensure!(
            w.dtype() == ST::BF16 && w.shape() == [H as usize],
            "invalid text final norm"
        );
        let w = self.upload(w.data())?;
        self.dispatch(
            &self.core.rms,
            &[
                &b.output,
                &w,
                &b.modulation[0],
                &b.modulation[1],
                &b.rows,
                &b.h1,
            ],
            Shape { m, n: H, k: 0 },
            groups(m, 1),
            self.core.rms.max_total_threads_per_threadgroup().min(1024),
        )?;
        let out = read_words(&b.h1).to_vec();
        ensure!(
            out.iter().all(|&x| from_bf16(x).is_finite()),
            "nonfinite refined text"
        );
        Ok(out)
    }
}
