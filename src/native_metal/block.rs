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
    #[cfg(all(test, not(feature = "native-gemm-tuning")))]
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
            #[cfg(all(test, not(feature = "native-gemm-tuning")))]
            fragment_gate: None,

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
fn refill(dest: &BufferRef, bytes: &[u8]) -> Result<()> {
    ensure!(
        bytes.len() as u64 <= dest.length(),
        "staging buffer too small"
    );
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), dest.contents().cast::<u8>(), bytes.len());
    }
    Ok(())
}
#[cfg(target_arch = "aarch64")]
pub(super) fn pack_half_cpu_group(words: &mut [u16]) -> Result<f32> {
    pack_half_cpu_group_impl(words, None)
}
#[cfg(target_arch = "aarch64")]
pub(super) fn pack_half_cpu_group_tiled(
    words: &mut [u16],
    scratch: &mut [u16],
    columns: usize,
) -> Result<f32> {
    ensure!(
        columns.is_multiple_of(8)
            && columns > 0
            && words.len() == 64 * columns
            && scratch.len() >= words.len(),
        "invalid decoder tile stripe"
    );
    pack_half_cpu_group_impl(words, Some((scratch, columns)))
}
#[cfg(target_arch = "aarch64")]
#[inline]
fn pack_half_cpu_group_impl(words: &mut [u16], tile: Option<(&mut [u16], usize)>) -> Result<f32> {
    use std::arch::aarch64::*;
    ensure!(
        !words.is_empty() && words.len().is_multiple_of(8),
        "invalid half packing group"
    );
    unsafe {
        let mut mx = vdupq_n_u16(0);
        let mask = vdupq_n_u16(0x7fff);
        for v in words.as_chunks::<8>().0 {
            mx = vmaxq_u16(mx, vandq_u16(vld1q_u16(v.as_ptr()), mask));
        }
        let max = vmaxvq_u16(mx);
        ensure!(max < 0x7f80, "nonfinite BF16 weight");
        let exponent = i32::from(max >> 7) - 127;
        let shift = if max == 0 {
            0
        } else {
            (14 - exponent).clamp(-32, 32)
        };
        ensure!(exponent + shift <= 14, "half packing range overflow");
        let factor = f32::from_bits(((shift + 127) as u32) << 23);
        let convert = |ptr: *const u16| {
            let x = vld1q_u16(ptr);
            let lo = vmulq_n_f32(
                vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_low_u16(x))),
                factor,
            );
            let hi = vmulq_n_f32(
                vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_high_u16(x))),
                factor,
            );
            let packed: uint16x8_t;
            std::arch::asm!(
                "fcvtn {out:v}.4h, {lo:v}.4s",
                "fcvtn2 {out:v}.8h, {hi:v}.4s",
                out=out(vreg) packed, lo=in(vreg)lo, hi=in(vreg)hi,
                options(nomem,nostack,preserves_flags)
            );
            packed
        };
        if let Some((scratch, k)) = tile {
            // Eight rows fill a 128-byte cache line in the destination.
            // Limit the source working set to eight rows and avoid a
            // division/modulo for every vector.
            for row_base in (0..64).step_by(8) {
                for c in (0..k).step_by(8) {
                    for r in row_base..row_base + 8 {
                        let v = convert(words.as_ptr().add(r * k + c));
                        vst1q_u16(scratch.as_mut_ptr().add(c * 64 + r * 8), v);
                    }
                }
            }
            words.copy_from_slice(&scratch[..words.len()]);
        } else {
            for v in words.as_chunks_mut::<8>().0 {
                let packed = convert(v.as_ptr());
                vst1q_u16(v.as_mut_ptr(), packed);
            }
        }
        Ok(f32::from_bits(((127 - shift) as u32) << 23))
    }
}

// Decode one G64 group using a 16-entry BF16 lookup and NEON byte
// shuffles. The lookup preserves the exact GPU affine FMA rounding.
#[cfg(target_arch = "aarch64")]
fn expand_q4_cpu(packed: &[u8], scales: &[u8], biases: &[u8], out: &mut [u16]) -> Result<()> {
    use std::arch::aarch64::*;
    ensure!(
        out.len().is_multiple_of(64)
            && packed.len() == out.len() / 2
            && scales.len() == out.len() / 32
            && biases.len() == scales.len(),
        "invalid Q4 CPU shape"
    );
    unsafe {
        let mask = vdupq_n_u8(15);
        let quant = [0f32, 1., 2., 3.];
        let base = vld1q_f32(quant.as_ptr());
        let round_mask = vdupq_n_u32(0x7fff);
        let one = vdupq_n_u32(1);
        for (g, dst) in out.as_chunks_mut::<64>().0.iter_mut().enumerate() {
            let a = from_bf16(u16::from_le_bytes([scales[g * 2], scales[g * 2 + 1]]));
            let b = from_bf16(u16::from_le_bytes([biases[g * 2], biases[g * 2 + 1]]));
            ensure!(a.is_finite() && b.is_finite(), "nonfinite Q4 group");
            let mut table = [0u16; 16];
            for i in 0..4 {
                let q = vaddq_f32(base, vdupq_n_f32((i * 4) as f32));
                let z = vfmaq_n_f32(vdupq_n_f32(b), q, a);
                let bits = vreinterpretq_u32_f32(z);
                let round = vaddq_u32(round_mask, vandq_u32(vshrq_n_u32::<16>(bits), one));
                vst1_u16(
                    table.as_mut_ptr().add(i * 4),
                    vshrn_n_u32::<16>(vaddq_u32(bits, round)),
                );
            }
            let t0 = vreinterpretq_u8_u16(vld1q_u16(table.as_ptr()));
            let t1 = vreinterpretq_u8_u16(vld1q_u16(table.as_ptr().add(8)));
            let low = vuzp1q_u8(t0, t1);
            let high = vuzp2q_u8(t0, t1);
            for j in 0..2 {
                let q = vld1q_u8(packed.as_ptr().add(g * 32 + j * 16));
                let a = vandq_u8(q, mask);
                let b = vshrq_n_u8::<4>(q);
                for (k, idx) in [vzip1q_u8(a, b), vzip2q_u8(a, b)].into_iter().enumerate() {
                    let lo = vqtbl1q_u8(low, idx);
                    let hi = vqtbl1q_u8(high, idx);
                    let ptr = dst.as_mut_ptr().add(j * 32 + k * 16).cast::<u8>();
                    vst1q_u8(ptr, vzip1q_u8(lo, hi));
                    vst1q_u8(ptr.add(16), vzip2q_u8(lo, hi));
                }
            }
        }
    }
    Ok(())
}

// Fuse Q4 decoding and FP16 packing. Determine the same BF16 maximum from
// the actual minimum/maximum nibble of each affine group (monotonic FMA
// and BF16 rounding), then convert only its 16 possible values to half.
// No expanded BF16 stripe is written or scanned by this path.
#[cfg(target_arch = "aarch64")]
fn expand_q4_half_cpu<const TILED: bool>(
    packed: &[u8],
    scales: &[u8],
    biases: &[u8],
    out: &mut [u16],
    columns: usize,
) -> Result<f32> {
    expand_q4_half_cpu_order::<TILED, false>(packed, scales, biases, out, columns)
}

#[cfg(target_arch = "aarch64")]
fn expand_q4_half_cpu_order<const TILED: bool, const BLOCKED: bool>(
    packed: &[u8],
    scales: &[u8],
    biases: &[u8],
    out: &mut [u16],
    columns: usize,
) -> Result<f32> {
    use std::arch::aarch64::*;
    ensure!(
        !out.is_empty()
            && out.len().is_multiple_of(64)
            && packed.len() == out.len() / 2
            && scales.len() == out.len() / 32
            && biases.len() == scales.len(),
        "invalid fused Q4 shape"
    );
    ensure!(
        !TILED || (columns.is_multiple_of(64) && out.len() == 64 * columns),
        "invalid tiled stripe"
    );
    let base_ptr = out.as_mut_ptr();
    unsafe {
        let mask = vdupq_n_u8(15);
        let mut max = 0u16;
        for (g, p) in packed.as_chunks::<32>().0.iter().enumerate() {
            let a = from_bf16(u16::from_le_bytes([scales[g * 2], scales[g * 2 + 1]]));
            let b = from_bf16(u16::from_le_bytes([biases[g * 2], biases[g * 2 + 1]]));
            ensure!(a.is_finite() && b.is_finite(), "nonfinite Q4 group");
            // Affine FMA and BF16 rounding are monotonic in q. The
            // endpoint bound can only increase the current maximum if
            // this group contains a larger actual magnitude.
            let bound = (bf16(0f32.mul_add(a, b)) & 0x7fff).max(bf16(15f32.mul_add(a, b)) & 0x7fff);
            if bound <= max {
                continue;
            }
            let x = vld1q_u8(p.as_ptr());
            let y = vld1q_u8(p.as_ptr().add(16));
            let lx = vandq_u8(x, mask);
            let ly = vandq_u8(y, mask);
            let hx = vshrq_n_u8::<4>(x);
            let hy = vshrq_n_u8::<4>(y);
            let min_q = vminvq_u8(vminq_u8(vminq_u8(lx, ly), vminq_u8(hx, hy)));
            let max_q = vmaxvq_u8(vmaxq_u8(vmaxq_u8(lx, ly), vmaxq_u8(hx, hy)));
            max = max
                .max(bf16((min_q as f32).mul_add(a, b)) & 0x7fff)
                .max(bf16((max_q as f32).mul_add(a, b)) & 0x7fff);
        }
        ensure!(max < 0x7f80, "nonfinite BF16 weight");
        let exponent = i32::from(max >> 7) - 127;
        let shift = if max == 0 {
            0
        } else {
            (14 - exponent).clamp(-32, 32)
        };
        ensure!(exponent + shift <= 14, "half packing range overflow");
        let factor = f32::from_bits(((shift + 127) as u32) << 23);
        let base = vld1q_f32([0f32, 1., 2., 3.].as_ptr());
        let round_mask = vdupq_n_u32(0x7fff);
        let one = vdupq_n_u32(1);
        let emit = |g: usize, row: usize, col_base: usize| {
            let a = from_bf16(u16::from_le_bytes([scales[g * 2], scales[g * 2 + 1]]));
            let b = from_bf16(u16::from_le_bytes([biases[g * 2], biases[g * 2 + 1]]));
            let mut table = [0u16; 16];
            for i in 0..4 {
                let q = vaddq_f32(base, vdupq_n_f32((i * 4) as f32));
                let z = vfmaq_n_f32(vdupq_n_f32(b), q, a);
                let bits = vreinterpretq_u32_f32(z);
                let round = vaddq_u32(round_mask, vandq_u32(vshrq_n_u32::<16>(bits), one));
                let bf = vshrn_n_u32::<16>(vaddq_u32(bits, round));
                let scaled = vmulq_n_f32(vreinterpretq_f32_u32(vshll_n_u16::<16>(bf)), factor);
                let h: uint16x4_t;
                std::arch::asm!("fcvtn {out:v}.4h, {x:v}.4s",out=out(vreg)h,x=in(vreg)scaled,options(nomem,nostack,preserves_flags));
                vst1_u16(table.as_mut_ptr().add(i * 4), h);
            }
            let t0 = vreinterpretq_u8_u16(vld1q_u16(table.as_ptr()));
            let t1 = vreinterpretq_u8_u16(vld1q_u16(table.as_ptr().add(8)));
            let low = vuzp1q_u8(t0, t1);
            let high = vuzp2q_u8(t0, t1);
            for j in 0..2 {
                let q = vld1q_u8(packed.as_ptr().add(g * 32 + j * 16));
                let a = vandq_u8(q, mask);
                let b = vshrq_n_u8::<4>(q);
                for (k, idx) in [vzip1q_u8(a, b), vzip2q_u8(a, b)].into_iter().enumerate() {
                    let lo = vqtbl1q_u8(low, idx);
                    let hi = vqtbl1q_u8(high, idx);
                    if TILED {
                        let col = col_base + j * 32 + k * 16;
                        let ptr = base_ptr.add((col / 8) * 512 + row * 8).cast::<u8>();
                        vst1q_u8(ptr, vzip1q_u8(lo, hi));
                        vst1q_u8(ptr.add(1024), vzip2q_u8(lo, hi));
                    } else {
                        let ptr = base_ptr.add(g * 64 + j * 32 + k * 16).cast::<u8>();
                        vst1q_u8(ptr, vzip1q_u8(lo, hi));
                        vst1q_u8(ptr.add(16), vzip2q_u8(lo, hi));
                    }
                }
            }
        };
        if TILED {
            let groups_per_row = columns / 64;
            if BLOCKED {
                // Eight rows fill each 128-byte cache line of an 8-value tile.
                for first in (0..64).step_by(8) {
                    for c in 0..groups_per_row {
                        for r in first..first + 8 {
                            emit(r * groups_per_row + c, r, c * 64);
                        }
                    }
                }
            } else {
                for r in 0..64 {
                    for c in 0..groups_per_row {
                        emit(r * groups_per_row + c, r, c * 64);
                    }
                }
            }
        } else {
            for g in 0..out.len() / 64 {
                emit(g, 0, 0);
            }
        }
        Ok(f32::from_bits(((127 - shift) as u32) << 23))
    }
}

// Transform one 64-row K8-tiled stripe into the lane-major B operands.
// Each pair of rows is interleaved, then four pairs transpose into
// 128-bit vectors. No replication and no change to half bits.
#[cfg(target_arch = "aarch64")]
fn fragment_weight_cpu(src: &[u16], dst: &mut [u16]) -> Result<()> {
    use std::arch::aarch64::*;
    ensure!(
        src.len() == dst.len() && src.len().is_multiple_of(512),
        "invalid fragment stripe"
    );
    unsafe {
        for (src, dst) in src.chunks_exact(512).zip(dst.chunks_exact_mut(512)) {
            for side in 0..2 {
                for fn_ in (0..8).step_by(2) {
                    let row = side * 8 + fn_;
                    let pairs = std::array::from_fn::<_, 4, _>(|i| {
                        let a = vld1q_u16(src.as_ptr().add((row + i * 16) * 8));
                        let b = vld1q_u16(src.as_ptr().add((row + i * 16 + 1) * 8));
                        [
                            vreinterpretq_u32_u16(vzip1q_u16(a, b)),
                            vreinterpretq_u32_u16(vzip2q_u16(a, b)),
                        ]
                    });
                    for half in 0..2 {
                        let [a, b, c, d] = pairs.map(|p| p[half]);
                        let ab0 = vzip1q_u32(a, b);
                        let ab1 = vzip2q_u32(a, b);
                        let cd0 = vzip1q_u32(c, d);
                        let cd1 = vzip2q_u32(c, d);
                        let v = [
                            vzip1q_u64(vreinterpretq_u64_u32(ab0), vreinterpretq_u64_u32(cd0)),
                            vzip2q_u64(vreinterpretq_u64_u32(ab0), vreinterpretq_u64_u32(cd0)),
                            vzip1q_u64(vreinterpretq_u64_u32(ab1), vreinterpretq_u64_u32(cd1)),
                            vzip2q_u64(vreinterpretq_u64_u32(ab1), vreinterpretq_u64_u32(cd1)),
                        ];
                        for (j, z) in v.into_iter().enumerate() {
                            let fm = half * 4 + j;
                            let lane = (fm & 4) * 4 + (fm & 3) * 2 + (fn_ & 4) * 2 + (fn_ & 2) / 2;
                            vst1q_u16(
                                dst.as_mut_ptr().add((side * 32 + lane) * 8),
                                vreinterpretq_u16_u64(z),
                            );
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

impl Runtime {
    fn allocate_half_scales(&self) -> Result<[Buffer; 4]> {
        PROJECTIONS
            .iter()
            .map(|&(_, n, _)| self.buffer(n.div_ceil(64) as usize * 4))
            .collect::<Result<Vec<_>>>()?
            .try_into()
            .map_err(|_| anyhow::anyhow!("invalid half scales"))
    }

    fn pack_core_half(&self, weights: &[Buffer; 4], scales: &[Buffer; 4]) -> Result<()> {
        #[cfg(not(target_arch = "aarch64"))]
        anyhow::bail!("CPU half packing requires Apple Silicon");
        #[cfg(target_arch = "aarch64")]
        for ((&(_, n, k), w), s) in PROJECTIONS.iter().zip(weights).zip(scales) {
            // Only called for a fresh or exclusively writable weight set.
            let data = unsafe {
                std::slice::from_raw_parts_mut(w.contents().cast::<u16>(), n as usize * k as usize)
            };
            let factors = unsafe {
                std::slice::from_raw_parts_mut(s.contents().cast::<f32>(), n.div_ceil(64) as usize)
            };
            for (group, factor) in data.chunks_mut(64 * k as usize).zip(factors) {
                *factor = pack_half_cpu_group(group)?;
            }
        }
        Ok(())
    }
    pub fn core_block(
        &self,
        cp: &Checkpoint,
        block: usize,
        input: BlockInput<'_>,
    ) -> Result<CoreBlock> {
        self.core_block_prefix(cp, &format!("blocks.{block}"), input, false, false)
    }
    pub(super) fn core_block_render(
        &self,
        cp: &Checkpoint,
        input: BlockInput<'_>,
    ) -> Result<CoreBlock> {
        #[cfg(feature = "native-gemm-tuning")]
        let compact = self.fusion & 12 != 0
            && input.tokens >= 2048
            && (self.half_variant.is_none()
                || (self.half_variant == Some(9) && cp.format == Format::PublisherBf16));
        #[cfg(not(feature = "native-gemm-tuning"))]
        let compact = match std::env::var("P_IMAGE_REUSE_ACTIVATIONS") {
            Ok(v) if v == "0" => false,
            Ok(v) if v == "1" => true,
            Ok(_) => anyhow::bail!("P_IMAGE_REUSE_ACTIVATIONS must be 0 or 1"),
            Err(std::env::VarError::NotPresent) => {
                self.device_name() == "Apple M1 Max" && input.tokens >= 2048
            }
            Err(e) => return Err(e.into()),
        };
        #[cfg(not(feature = "native-gemm-tuning"))]
        ensure!(
            self.half_qk != 2
                || (compact
                    && (cp.format == Format::PublisherBf16
                        || (cfg!(test)
                            && cp.format == (Format::AffineQ4 { group: 64 })
                            && self.q4_direct == 4))
                    && input.tokens >= 2048
                    && self.device_name() == "Apple M1 Max"
                    && self
                        .core
                        .attention_checked
                        .max_total_threads_per_threadgroup()
                        >= 256
                    && self
                        .core
                        .attention_register8
                        .max_total_threads_per_threadgroup()
                        >= 256),
            "checked half QK requires M1 Max, BF16, >=2048 tokens and activation reuse"
        );
        #[cfg(feature = "native-gemm-tuning")]
        let gate_compact = compact && self.fusion & 4 != 0;
        #[cfg(not(feature = "native-gemm-tuning"))]
        let gate_compact = false;
        #[cfg(all(test, not(feature = "native-gemm-tuning")))]
        let gate_compact = gate_compact
            || (compact
                && input.tokens >= 2048
                && cp.format == (Format::AffineQ4 { group: 64 })
                && self.q4_cpu
                && self.half_variant == Some(9)
                && self.q4_direct == 5
                && self.core.fragment_gate.is_some());
        self.core_block_prefix(cp, "blocks.0", input, compact, gate_compact)
    }
    fn core_block_prefix(
        &self,
        cp: &Checkpoint,
        prefix: &str,
        input: BlockInput<'_>,
        compact: bool,
        gate_compact: bool,
    ) -> Result<CoreBlock> {
        let m = input.tokens;
        ensure!((1..=16640).contains(&m), "unsupported token count");
        let len = |n: u32| m as usize * n as usize;
        ensure!(
            input.x.len() == len(H)
                && input.rows.len() == m as usize
                && input.cos.len() == len(96)
                && input.sin.len() == len(96),
            "invalid core input"
        );
        let table_len = input.modulation[0].len();
        ensure!(
            table_len > 0
                && table_len <= u32::MAX as usize
                && table_len.is_multiple_of(H as usize)
                && input.modulation.iter().all(|x| x.len() == table_len)
                && input
                    .rows
                    .iter()
                    .all(|&r| (r as usize) < table_len / H as usize),
            "invalid AdaLN tables"
        );
        let upload = |x: &[u16]| self.upload(words_as_bytes(x));
        // One fixed expanded block and one largest-projection staging set.
        // Refill only after the previous command buffer has completed.
        let norms = [
            self.buffer(H as usize * 2)?,
            self.buffer(H as usize * 2)?,
            self.buffer(D as usize * 2)?,
            self.buffer(D as usize * 2)?,
        ];
        let weights = [
            self.buffer((3 * A * H) as usize * 2)?,
            self.buffer((H * A) as usize * 2)?,
            self.buffer((2 * F * H) as usize * 2)?,
            self.buffer((H * F) as usize * 2)?,
        ];
        let cpu_q4 = self.q4_cpu && m >= 2048 && cp.format == (Format::AffineQ4 { group: 64 });
        let packed_staging = if cp.format == (Format::AffineQ4 { group: 64 }) && !cpu_q4 {
            Some([
                self.buffer((2 * F * H / 2) as usize)?,
                self.buffer((2 * F * H / 64 * 2) as usize)?,
                self.buffer((2 * F * H / 64 * 2) as usize)?,
            ])
        } else {
            None
        };
        let weight_scales = if self.half_variant == Some(9)
            && m >= 2048
            && (cp.format == Format::PublisherBf16 || cpu_q4)
        {
            Some(self.allocate_half_scales()?)
        } else {
            None
        };
        self.refill_core_weights(
            cp,
            prefix,
            &norms,
            &weights,
            packed_staging.as_ref(),
            weight_scales.as_ref(),
        )?;
        let modulation = input
            .modulation
            .iter()
            .map(|t| upload(t))
            .collect::<Result<Vec<_>>>()?;
        let alloc = |n| self.buffer(len(n) * 2);
        let row_bytes: Vec<u8> = input.rows.iter().flat_map(|r| r.to_le_bytes()).collect();
        // Lifetimes do not overlap: QKV is dead before FC1; attention
        // context is dead before SwiGLU. Keep observable stage traces separate.
        // Q/K/V are consumed by attention before the projected attention
        // output or residual is written. H1 is dead before QKV conversion.
        // Thus V can hold H1/H2, K the two output projections, Q the
        // residual. The unobservable gate trace is optional, independently
        // of this reuse. Separate encoders preserve all GPU dependencies.
        let gate_value = alloc(if gate_compact { 3 * A } else { 2 * F })?;
        let hidden = if gate_compact {
            gate_value.clone()
        } else {
            alloc(F)?
        };
        let q = alloc(A)?;
        let k = alloc(A)?;
        let v = alloc(A)?;
        let h1 = if compact { v.clone() } else { alloc(H)? };
        let h2 = if compact { v.clone() } else { alloc(H)? };
        let attention = if compact { k.clone() } else { alloc(H)? };
        let mlp = if compact { k.clone() } else { alloc(H)? };
        let residual = if compact { q.clone() } else { alloc(H)? };
        Ok(CoreBlock {
            tokens: m,
            table_len,
            format: cp.format,
            x: upload(input.x)?,
            rows: self.upload(&row_bytes)?,
            cos: upload(input.cos)?,
            sin: upload(input.sin)?,
            modulation: modulation
                .try_into()
                .map_err(|_| anyhow::anyhow!("modulation count"))?,
            norms,
            weights,
            packed_staging,
            cached_weights: false,
            compact,
            gate_compact,

            qk_flags: if compact && self.half_qk >= 2 {
                Some(self.buffer(HEADS as usize * 4)?)
            } else {
                None
            },
            #[cfg(feature = "native-gemm-tuning")]
            qk_tiles: if compact && self.half_qk == 3 {
                Some(self.buffer(((m * 32).div_ceil(4096) * HEADS * 4) as usize)?)
            } else {
                None
            },
            h1,
            qkv: gate_value.clone(),
            q,
            k,
            v,
            attn: hidden.clone(),
            attention,
            residual,
            h2,
            gate_value,
            hidden,
            mlp,
            output: alloc(H)?,
            ready: false,

            half_workspace: None,
            #[cfg(feature = "native-gemm-tuning")]
            packed_workspace: None,

            weight_scales,
        })
    }
    fn refill_core_weights(
        &self,
        cp: &Checkpoint,
        prefix: &str,
        norms: &[Buffer; 4],
        weights: &[Buffer; 4],
        staging: Option<&[Buffer; 3]>,
        half_scales: Option<&[Buffer; 4]>,
    ) -> Result<()> {
        ensure!(
            matches!(
                cp.format,
                Format::AffineQ4 { group: 64 } | Format::PublisherBf16
            ),
            "expected G64 Q4 or original BF16"
        );
        for ((name, n), dest) in NORMS.into_iter().zip(norms) {
            let t = cp.view(&format!("{prefix}.{name}"))?;
            ensure!(
                t.dtype() == ST::BF16 && t.shape() == [n as usize],
                "unexpected norm {name}"
            );
            refill(dest, t.data())?;
        }
        #[cfg(target_arch = "aarch64")]
        if cp.format == (Format::AffineQ4 { group: 64 }) && staging.is_none() {
            // Disjoint buffers, no GPU commands use these destination
            // weights until the scoped workers have all joined.
            return std::thread::scope(|scope| -> Result<()> {
                let mut jobs = Vec::new();
                for (index, ((name, n, k), dest)) in
                    PROJECTIONS.into_iter().zip(weights).enumerate()
                {
                    jobs.push(scope.spawn(move || -> Result<()> {
                        let key = format!("{prefix}.{name}");
                        cp.verify_linear(&key)?;
                        let w = cp.view(&format!("{key}.weight"))?;
                        let a = cp.view(&format!("{key}.scales"))?;
                        let b = cp.view(&format!("{key}.biases"))?;
                        ensure!(
                            w.shape() == [n as usize, k as usize / 8]
                                && dest.length() == u64::from(n) * u64::from(k) * 2,
                            "invalid Q4 CPU weights"
                        );
                        let out = unsafe {
                            std::slice::from_raw_parts_mut(
                                dest.contents().cast::<u16>(),
                                n as usize * k as usize,
                            )
                        };
                        #[cfg(feature = "native-gemm-tuning")]
                        if self.q4_direct == 2 {
                            // Store packed payload at the start of the
                            // exclusively owned dense destination, then
                            // expand backwards. A stripe's compressed
                            // bytes are copied out before overwriting it.
                            // Unread packed prefix is always below the
                            // output stripe start (except stripe zero,
                            // which is already copied). Scale/bias are
                            // separate small buffers.
                            let count = out.len();
                            let mut a = vec![0u8; count / 32];
                            let mut b = vec![0u8; count / 32];
                            cp.read_into(&format!("{key}.scales"), &mut a)?;
                            cp.read_into(&format!("{key}.biases"), &mut b)?;
                            let packed = unsafe {
                                std::slice::from_raw_parts_mut(
                                    out.as_mut_ptr().cast::<u8>(),
                                    count / 2,
                                )
                            };
                            cp.read_into(&format!("{key}.weight"), packed)?;
                            let stripe_size = 64 * k as usize;
                            let mut scratch = vec![0u8; stripe_size / 2];
                            let mut factors = half_scales.map(|s| unsafe {
                                std::slice::from_raw_parts_mut(
                                    s[index].contents().cast::<f32>(),
                                    n.div_ceil(64) as usize,
                                )
                            });
                            for i in (0..count.div_ceil(stripe_size)).rev() {
                                let off = i * stripe_size;
                                let len = (count - off).min(stripe_size);
                                let p = &mut scratch[..len / 2];
                                {
                                    let bytes = unsafe {
                                        std::slice::from_raw_parts(
                                            out.as_ptr().cast::<u8>(),
                                            count / 2,
                                        )
                                    };
                                    p.copy_from_slice(&bytes[off / 2..(off + len) / 2]);
                                }
                                let stripe = &mut out[off..off + len];
                                expand_q4_cpu(
                                    p,
                                    &a[off / 32..(off + len) / 32],
                                    &b[off / 32..(off + len) / 32],
                                    stripe,
                                )?;
                                if let Some(factors) = factors.as_deref_mut() {
                                    factors[i] = pack_half_cpu_group(stripe)?;
                                }
                            }
                            return Ok(());
                        }
                        if matches!(self.q4_direct, 1 | 3 | 4 | 5) {
                            // Four workers each own a bounded staging chunk.
                            // Read 512 rows at a time, then convert each
                            // 64-row scale group while it is cache-local.
                            let mut fragment_scratch = if self.q4_direct == 5 {
                                vec![0u16; 64 * k as usize]
                            } else {
                                Vec::new()
                            };
                            let chunk = 512 * k as usize;
                            let mut packed = vec![0u8; chunk / 2];
                            let mut a = vec![0u8; chunk / 32];
                            let mut b = vec![0u8; chunk / 32];
                            let keys = [
                                format!("{key}.weight"),
                                format!("{key}.scales"),
                                format!("{key}.biases"),
                            ];
                            let mut factors = half_scales.map(|s| unsafe {
                                std::slice::from_raw_parts_mut(
                                    s[index].contents().cast::<f32>(),
                                    n.div_ceil(64) as usize,
                                )
                            });
                            for (i, rows) in out.chunks_mut(chunk).enumerate() {
                                let off = i * chunk;
                                let len = rows.len();
                                let p = &mut packed[..len / 2];
                                let a = &mut a[..len / 32];
                                let b = &mut b[..len / 32];
                                cp.read_range_into(&keys[0], off / 2, p)?;
                                cp.read_range_into(&keys[1], off / 32, a)?;
                                cp.read_range_into(&keys[2], off / 32, b)?;
                                for (j, stripe) in rows.chunks_mut(64 * k as usize).enumerate() {
                                    let off = j * 64 * k as usize;
                                    let len = stripe.len();
                                    let (p, a, b) = (
                                        &p[off / 2..(off + len) / 2],
                                        &a[off / 32..(off + len) / 32],
                                        &b[off / 32..(off + len) / 32],
                                    );
                                    if matches!(self.q4_direct, 3 | 4 | 5)
                                        && let Some(factors) = factors.as_deref_mut()
                                    {
                                        factors[i * 8 + j] = if self.q4_direct == 5 {
                                            let scale = expand_q4_half_cpu::<true>(
                                                p,
                                                a,
                                                b,
                                                &mut fragment_scratch,
                                                k as usize,
                                            )?;
                                            fragment_weight_cpu(&fragment_scratch, stripe)?;
                                            scale
                                        } else if self.q4_direct == 4 {
                                            expand_q4_half_cpu::<true>(p, a, b, stripe, k as usize)?
                                        } else {
                                            expand_q4_half_cpu::<false>(
                                                p, a, b, stripe, k as usize,
                                            )?
                                        };
                                    } else {
                                        expand_q4_cpu(p, a, b, stripe)?;
                                        if let Some(factors) = factors.as_deref_mut() {
                                            factors[i * 8 + j] = pack_half_cpu_group(stripe)?;
                                        }
                                    }
                                }
                            }
                            return Ok(());
                        }
                        if let Some(scales) = half_scales {
                            let factors = unsafe {
                                std::slice::from_raw_parts_mut(
                                    scales[index].contents().cast::<f32>(),
                                    n.div_ceil(64) as usize,
                                )
                            };
                            // Convert a 64-row stripe while its BF16 words are
                            // still in CPU cache. No whole-matrix second pass.
                            for (i, (stripe, factor)) in
                                out.chunks_mut(64 * k as usize).zip(factors).enumerate()
                            {
                                let off = i * 64 * k as usize;
                                let len = stripe.len();
                                expand_q4_cpu(
                                    &w.data()[off / 2..(off + len) / 2],
                                    &a.data()[off / 32..(off + len) / 32],
                                    &b.data()[off / 32..(off + len) / 32],
                                    stripe,
                                )?;
                                *factor = pack_half_cpu_group(stripe)?;
                            }
                            Ok(())
                        } else {
                            expand_q4_cpu(w.data(), a.data(), b.data(), out)
                        }
                    }));
                }
                for job in jobs {
                    job.join()
                        .map_err(|_| anyhow::anyhow!("CPU Q4 expansion panicked"))??;
                }
                Ok(())
            });
        }
        for ((name, n, k), dest) in PROJECTIONS.into_iter().zip(weights) {
            let key = format!("{prefix}.{name}");
            cp.verify_linear(&key)?;
            let w = cp.view(&format!("{key}.weight"))?;
            if cp.format == Format::PublisherBf16 {
                ensure!(
                    w.shape() == [n as usize, k as usize]
                        && dest.length() == u64::from(n) * u64::from(k) * 2,
                    "unexpected BF16 projection {key}"
                );
                // Same BF16 GEMM as expanded Q4, without quantization or staging.
                let bytes = unsafe {
                    std::slice::from_raw_parts_mut(dest.contents().cast::<u8>(), w.data().len())
                };
                cp.read_into(&format!("{key}.weight"), bytes)?;
                continue;
            }
            let staging = staging.context("missing Q4 staging")?;
            let a = cp.view(&format!("{key}.scales"))?;
            let b = cp.view(&format!("{key}.biases"))?;
            ensure!(
                w.shape() == [n as usize, k as usize / 8]
                    && dest.length() == u64::from(n) * u64::from(k) * 2,
                "unexpected projection {key}"
            );
            for ((buf, suffix), len) in staging.iter().zip(["weight", "scales", "biases"]).zip([
                w.data().len(),
                a.data().len(),
                b.data().len(),
            ]) {
                ensure!(len as u64 <= buf.length(), "staging buffer too small");
                // Exclusively owned shared storage, previous GPU use complete.
                let dest =
                    unsafe { std::slice::from_raw_parts_mut(buf.contents().cast::<u8>(), len) };
                cp.read_into(&format!("{key}.{suffix}"), dest)?;
            }
            self.dispatch(
                &self.expand,
                &[&staging[0], &staging[1], &staging[2], dest],
                Shape { m: 0, n, k },
                linear_groups(n * (k / 8)),
                128,
            )?;
        }
        if let Some(s) = half_scales {
            self.pack_core_half(weights, s)?;
        }
        Ok(())
    }

    fn allocate_core_weights(&self, b: &CoreBlock) -> Result<SpareCoreWeights> {
        let allocate = |buffers: &[Buffer; 4]| -> Result<[Buffer; 4]> {
            buffers
                .iter()
                .map(|b| self.buffer(b.length() as usize))
                .collect::<Result<Vec<_>>>()?
                .try_into()
                .map_err(|_| anyhow::anyhow!("invalid weight count"))
        };
        Ok(SpareCoreWeights {
            norms: allocate(&b.norms)?,
            weights: allocate(&b.weights)?,

            weight_scales: b
                .weight_scales
                .as_ref()
                .map(|_| self.allocate_half_scales())
                .transpose()?,
        })
    }

    pub(super) fn spare_bf16_weights(&self, b: &CoreBlock) -> Result<SpareCoreWeights> {
        ensure!(
            b.format == Format::PublisherBf16 || b.packed_staging.is_none(),
            "prefetch requires CPU-readable weights"
        );
        self.allocate_core_weights(b)
    }

    /// Cache immutable expanded weights for a bounded prefix of the DiT.
    /// No cache buffer is used as a mutable streaming destination.
    pub(super) fn cache_core_weights(
        &self,
        cp: &Checkpoint,
        b: &CoreBlock,
        count: usize,
    ) -> Result<Vec<SpareCoreWeights>> {
        ensure!(
            count <= cp.block_count(),
            "resident block count exceeds checkpoint"
        );
        let mut cache = Vec::with_capacity(count);
        for i in 0..count {
            let entry = self.allocate_core_weights(b)?;
            self.refill_core_weights(
                cp,
                &format!("blocks.{i}"),
                &entry.norms,
                &entry.weights,
                b.packed_staging.as_ref(),
                entry.weight_scales.as_ref(),
            )?;
            cache.push(entry);
        }
        Ok(cache)
    }

    pub(super) fn select_cached_core(
        &self,
        b: &mut CoreBlock,
        entry: &SpareCoreWeights,
        modulation: [&[u16]; 6],
    ) -> Result<()> {
        ensure!(
            b.ready && modulation.iter().all(|m| m.len() == b.table_len),
            "invalid cached transition"
        );
        // Read-only handles; restore exclusively owned streaming buffers
        // before any subsequent refill.
        b.norms = entry.norms.clone();
        b.weights = entry.weights.clone();
        b.weight_scales = entry.weight_scales.clone();
        b.cached_weights = true;
        for (dest, src) in b.modulation.iter().zip(modulation) {
            refill(dest, words_as_bytes(src))?;
        }
        std::mem::swap(&mut b.x, &mut b.output);
        b.ready = false;
        Ok(())
    }

    pub(super) fn retain_streaming_weights(&self, b: &CoreBlock) -> SpareCoreWeights {
        assert!(
            !b.cached_weights,
            "cannot retain cached weights as writable streaming storage"
        );
        SpareCoreWeights {
            norms: b.norms.clone(),
            weights: b.weights.clone(),

            weight_scales: b.weight_scales.clone(),
        }
    }

    pub(super) fn restore_streaming_weights(&self, b: &mut CoreBlock, entry: &SpareCoreWeights) {
        b.norms = entry.norms.clone();
        b.weights = entry.weights.clone();
        b.weight_scales = entry.weight_scales.clone();
        b.cached_weights = false;
    }

    /// Run one BF16 block while a CPU worker fills a separate set of weights
    /// and computes the next modulation. Join before reassigning any buffer.
    pub(super) fn run_bf16_prefetch_next(
        &self,
        cp: &Checkpoint,
        b: &mut CoreBlock,
        spare: &mut SpareCoreWeights,
        next: usize,
        modulation: impl FnOnce() -> Result<[Vec<u16>; 6]> + Send,
    ) -> Result<()> {
        ensure!(
            (b.format == Format::PublisherBf16 || b.packed_staging.is_none())
                && cp.format == b.format
                && !b.ready
                && !b.cached_weights,
            "invalid BF16 prefetch state"
        );
        let (norms, weights) = (&spare.norms, &spare.weights);

        let scales = &spare.weight_scales;
        let tables = std::thread::scope(|scope| -> Result<_> {
            let loader = scope.spawn(move || {
                objc::rc::autoreleasepool(|| {
                    self.refill_core_weights(
                        cp,
                        &format!("blocks.{next}"),
                        norms,
                        weights,
                        None,
                        scales.as_ref(),
                    )?;
                    modulation()
                })
            });
            let result = self.run_core_block(b);
            // Always join, including on a GPU error; the borrowed buffers
            // cannot be released or reused while the worker writes to them.
            let tables = loader
                .join()
                .map_err(|_| anyhow::anyhow!("BF16 weight loader panicked"))?;
            result?;
            tables
        })?;
        ensure!(
            tables.iter().all(|m| m.len() == b.table_len),
            "invalid prefetched modulation tables"
        );
        std::mem::swap(&mut b.norms, &mut spare.norms);
        std::mem::swap(&mut b.weights, &mut spare.weights);

        std::mem::swap(&mut b.weight_scales, &mut spare.weight_scales);
        for (dest, src) in b.modulation.iter().zip(&tables) {
            refill(dest, words_as_bytes(src))?;
        }
        std::mem::swap(&mut b.x, &mut b.output);
        b.ready = false;
        Ok(())
    }

    pub(super) fn packed_core_weights(&self, b: &CoreBlock) -> Result<PackedCoreWeights> {
        ensure!(
            b.format == (Format::AffineQ4 { group: 64 }),
            "packed prefetch requires G64"
        );
        let norms = b
            .norms
            .iter()
            .map(|x| self.buffer(x.length() as usize))
            .collect::<Result<Vec<_>>>()?
            .try_into()
            .map_err(|_| anyhow::anyhow!("norm count"))?;
        // Serial refill and next-layer prefetch never use staging concurrently:
        // refill finishes before the loader starts, and the loader is joined
        // before expansion. FC1 is exactly the size of the existing staging.
        let staging = b
            .packed_staging
            .as_ref()
            .context("GPU Q4 staging required")?;
        let projections = PROJECTIONS
            .iter()
            .map(|&(_, n, k)| {
                let count = n as usize * k as usize;
                let sizes = [count / 2, count / 32, count / 32];
                if staging
                    .iter()
                    .zip(sizes)
                    .all(|(buf, len)| buf.length() == len as u64)
                {
                    return Ok(staging.clone());
                }
                Ok([
                    self.buffer(sizes[0])?,
                    self.buffer(sizes[1])?,
                    self.buffer(sizes[2])?,
                ])
            })
            .collect::<Result<Vec<_>>>()?
            .try_into()
            .map_err(|_| anyhow::anyhow!("projection count"))?;
        Ok(PackedCoreWeights { norms, projections })
    }

    pub(super) fn run_q4_prefetch_next(
        &self,
        cp: &Checkpoint,
        b: &mut CoreBlock,
        packed: &mut PackedCoreWeights,
        next: usize,
        modulation: impl FnOnce() -> Result<[Vec<u16>; 6]> + Send,
    ) -> Result<()> {
        ensure!(
            b.format == (Format::AffineQ4 { group: 64 })
                && cp.format == b.format
                && !b.ready
                && !b.cached_weights,
            "invalid packed prefetch state"
        );
        let packed_ref = &*packed;
        let tables = std::thread::scope(|scope| -> Result<_> {
            let loader = scope.spawn(move || -> Result<_> {
                let prefix = format!("blocks.{next}");
                for ((name, n), dest) in NORMS.into_iter().zip(&packed_ref.norms) {
                    let key = format!("{prefix}.{name}");
                    let t = cp.view(&key)?;
                    ensure!(
                        t.dtype() == ST::BF16 && t.shape() == [n as usize],
                        "unexpected norm {key}"
                    );
                    refill(dest, t.data())?;
                }
                for ((name, n, k), buffers) in PROJECTIONS.into_iter().zip(&packed_ref.projections)
                {
                    let key = format!("{prefix}.{name}");
                    cp.verify_linear(&key)?;
                    ensure!(
                        cp.view(&format!("{key}.weight"))?.shape() == [n as usize, k as usize / 8],
                        "unexpected projection {key}"
                    );
                    for (buf, suffix) in buffers.iter().zip(["weight", "scales", "biases"]) {
                        // Current compute binds only dense weights. Shared FC1 staging
                        // is exclusively writable until this loader joins.
                        let dest = unsafe {
                            std::slice::from_raw_parts_mut(
                                buf.contents().cast::<u8>(),
                                buf.length() as usize,
                            )
                        };
                        cp.read_into(&format!("{key}.{suffix}"), dest)?;
                    }
                }
                modulation()
            });
            let result = self.run_core_block(b);
            let tables = loader
                .join()
                .map_err(|_| anyhow::anyhow!("Q4 loader panicked"))?;
            result?;
            tables
        })?;
        ensure!(
            tables.iter().all(|m| m.len() == b.table_len),
            "invalid modulation"
        );
        // The current block is finished. Expand into its existing dense buffers.
        // All four projections have independent staging; submit them together.
        self.submit(|cb| {
            for (((_, n, k), buffers), dest) in PROJECTIONS
                .into_iter()
                .zip(&packed.projections)
                .zip(&b.weights)
            {
                Self::encode(
                    cb,
                    &self.expand,
                    &[&buffers[0], &buffers[1], &buffers[2], dest],
                    Shape { m: b.tokens, n, k },
                    linear_groups(n * (k / 8)),
                    128,
                );
            }
        })?;
        std::mem::swap(&mut b.norms, &mut packed.norms);
        for (dest, src) in b.modulation.iter().zip(&tables) {
            refill(dest, words_as_bytes(src))?;
        }
        std::mem::swap(&mut b.x, &mut b.output);
        b.ready = false;
        Ok(())
    }

    /// Advance a completed block. GPU output becomes the next input by
    /// swapping buffer ownership; the activation scratch is reused.
    pub fn advance_core_block(
        &self,
        cp: &Checkpoint,
        block: usize,
        b: &mut CoreBlock,
        modulation: [&[u16]; 6],
    ) -> Result<()> {
        ensure!(
            b.ready && b.format == cp.format && !b.cached_weights,
            "previous block incomplete, cached weights selected, or checkpoint format changed"
        );
        ensure!(
            modulation.iter().all(|m| m.len() == b.table_len),
            "invalid next modulation tables"
        );
        self.refill_core_weights(
            cp,
            &format!("blocks.{block}"),
            &b.norms,
            &b.weights,
            b.packed_staging.as_ref(),
            b.weight_scales.as_ref(),
        )?;
        for (dest, src) in b.modulation.iter().zip(modulation) {
            refill(dest, words_as_bytes(src))?;
        }
        std::mem::swap(&mut b.x, &mut b.output);
        b.ready = false;
        Ok(())
    }
    // At a new Euler step, replace weights/tables but do not consume
    // the old core output. Patch projection overwrites the input buffer.
    pub(super) fn restart_core_block(
        &self,
        cp: &Checkpoint,
        b: &mut CoreBlock,
        modulation: [&[u16]; 6],
    ) -> Result<()> {
        self.advance_core_block(cp, 0, b, modulation)?;
        Ok(())
    }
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
    #[cfg(all(test, not(feature = "native-gemm-tuning")))]
    pub(super) fn replace_prepared_gemm_for_test(
        &mut self,
        candidate: ComputePipelineState,
    ) -> ComputePipelineState {
        std::mem::replace(&mut self.core.cpu_half_gemm, candidate)
    }
    #[cfg(all(test, not(feature = "native-gemm-tuning")))]
    pub(super) fn replace_tiled_gemm_for_test(
        &mut self,
        candidate: ComputePipelineState,
    ) -> ComputePipelineState {
        std::mem::replace(&mut self.core.half_tile_gemm, candidate)
    }
    #[cfg(all(test, not(feature = "native-gemm-tuning")))]
    pub(super) fn set_fragment_reuse_for_test(
        &mut self,
        pipeline: ComputePipelineState,
        threads: u64,
    ) {
        self.core.half_fragment_gemm = pipeline;
        self.core.fragment_threads = threads;
    }
    #[cfg(all(test, not(feature = "native-gemm-tuning")))]
    pub(super) fn set_fragment_gate_for_test(&mut self, pipeline: Option<ComputePipelineState>) {
        self.core.fragment_gate = pipeline;
    }
    #[cfg(all(test, not(feature = "native-gemm-tuning")))]
    pub(super) fn set_fragment_pipelines_for_test(
        &mut self,
        value: Option<[ComputePipelineState; 3]>,
    ) {
        self.core.fragment_pipelines = value;
    }
    #[cfg(all(test, not(feature = "native-gemm-tuning")))]
    pub(super) fn set_targeted_tiled_for_test(&mut self, candidate: Option<ComputePipelineState>) {
        self.core.half_tile_targeted = candidate;
    }
    #[cfg(all(test, not(feature = "native-gemm-tuning")))]
    pub(super) fn set_tiled_geometry_for_test(&mut self, geometry: (u32, u32, u64)) {
        self.core.half_tile_geometry = geometry;
    }
    #[cfg(all(test, not(feature = "native-gemm-tuning")))]
    pub(super) fn set_phase_profile_for_test(&mut self, value: bool) {
        self.core.phase_profile = value;
    }
    #[cfg(all(test, not(feature = "native-gemm-tuning")))]
    pub(super) fn set_attention_lane_pack_for_test(&mut self, pack: Option<ComputePipelineState>) {
        self.core.attention_lane_pack = pack;
    }
    #[cfg(all(test, not(feature = "native-gemm-tuning")))]
    pub(super) fn replace_attention_for_test(
        &mut self,
        candidate: ComputePipelineState,
        groups: u32,
    ) {
        self.core.attention_test_override = true;
        self.core.attention_register8 = candidate;
        self.core.attention_test_groups = groups;
        self.core.attention_test_queries = groups * 8;
    }
    #[cfg(all(test, not(feature = "native-gemm-tuning")))]
    pub(super) fn set_attention_queries_for_test(&mut self, queries: u32) {
        self.core.attention_test_queries = queries;
    }
    #[cfg(all(test, not(feature = "native-gemm-tuning")))]
    pub(super) fn replace_checked_attention_for_test(
        &mut self,
        pipeline: ComputePipelineState,
        fallback: Option<ComputePipelineState>,
    ) {
        self.core.attention_checked = pipeline;
        self.core.attention_checked_fallback = fallback;
    }
    #[cfg(all(test, not(feature = "native-gemm-tuning")))]
    pub(super) fn benchmark_paired_projections(
        &self,
        b: &CoreBlock,
        candidates: &[(&str, &ComputePipelineState, u64)],
        m: u32,
        fragment_pack: Option<(&ComputePipelineState, &ComputePipelineState)>,
    ) -> Result<()> {
        ensure!(
            b.ready && !b.compact && m <= b.tokens,
            "retained real activation required"
        );
        let workspace = self.half_workspace(b)?;
        let scales = b
            .weight_scales
            .as_ref()
            .context("packed weights required")?;
        let direct_fragment = self.q4_direct == 5;
        let slice = match std::env::var("P_IMAGE_TEST_PROJECTION_SLICE") {
            Ok(v) => v.parse::<u32>()?,
            Err(std::env::VarError::NotPresent) => m,
            Err(e) => return Err(e.into()),
        };
        ensure!(
            slice == m || (direct_fragment && slice > 0 && slice.is_multiple_of(64)),
            "projection slices require direct fragments and aligned rows"
        );
        let operands = [(0usize, &b.h1), (1, &b.attn), (2, &b.h2), (3, &b.hidden)];
        for (index, input) in operands {
            if !direct_fragment && index % 2 != 0 {
                continue;
            }
            let (name, n, k) = PROJECTIONS[index];
            self.dispatch(
                if direct_fragment {
                    &self.core.half_fragment_pack
                } else {
                    &self.core.half_tile_pack
                },
                &[input, &workspace.a, &workspace.sa],
                Shape { m, n: 0, k },
                groups(m.div_ceil(64), 1),
                256,
            )?;
            let fragments = if let Some((pa, pb)) = fragment_pack {
                let a = self.buffer((m.div_ceil(64) * 64 * k * 2) as usize)?;
                let w = self.buffer((n * k * 2) as usize)?;
                for (operand, pipeline, src, dst, rows) in [
                    ("activation", pa, &workspace.a, &a, m),
                    ("weight", pb, &b.weights[index], &w, n),
                ] {
                    let mut samples = Vec::new();
                    for _ in 0..4 {
                        samples.push(self.dispatch(
                            pipeline,
                            &[src, dst],
                            Shape { m: rows, n: 0, k },
                            groups((rows.div_ceil(64) * k * 8).div_ceil(128), 1),
                            128,
                        )?);
                    }
                    println!(
                        "{}",
                        serde_json::json!({"fragment_pack":operand,"projection":name,"rows":rows,"wall_ms":samples,"bytes":dst.length()})
                    );
                }
                Some((a, w))
            } else {
                None
            };
            let reference = self.buffer((m * n * 2) as usize)?;
            let output = self.buffer((m * n * 2) as usize)?;
            let run = |pipeline: &ComputePipelineState,
                       output: &BufferRef,
                       threads: u64,
                       packed: bool|
             -> Result<(f64, f64)> {
                objc::rc::autoreleasepool(|| {
                    use objc::{msg_send, sel, sel_impl};
                    let t = Instant::now();
                    let (a, w) = if packed {
                        let (a, w) = fragments.as_ref().expect("fragment operands");
                        (a, w)
                    } else {
                        (&workspace.a, &b.weights[index])
                    };
                    let mut gpu_ms = 0.0;
                    for first in (0..m).step_by(slice as usize) {
                        let count = slice.min(m - first);
                        let cb = self.queue.new_command_buffer();
                        Self::encode_offsets(
                            cb,
                            pipeline,
                            (
                                &[a, w, output, &workspace.sa, &scales[index]],
                                &[
                                    u64::from(first) * u64::from(k) * 2,
                                    0,
                                    u64::from(first) * u64::from(n) * 2,
                                    u64::from(first / 64) * 4,
                                    0,
                                ],
                            ),
                            Shape { m: count, n, k },
                            groups(n / 64, count.div_ceil(64)),
                            threads,
                        );
                        cb.commit();
                        cb.wait_until_completed();
                        ensure!(
                            cb.status() == MTLCommandBufferStatus::Completed,
                            "projection {name}, row {first}: {}",
                            Self::command_error(cb)
                        );
                        #[allow(unexpected_cfgs)]
                        let start: f64 = unsafe { msg_send![cb, GPUStartTime] };
                        #[allow(unexpected_cfgs)]
                        let end: f64 = unsafe { msg_send![cb, GPUEndTime] };
                        gpu_ms += (end - start) * 1000.0;
                    }
                    Ok((gpu_ms, t.elapsed().as_secs_f64() * 1000.0))
                })
            };
            let baseline = if direct_fragment {
                &self.core.half_fragment_gemm
            } else {
                &self.core.half_tile_gemm
            };
            run(
                baseline,
                &reference,
                if direct_fragment {
                    self.core.fragment_threads
                } else {
                    128
                },
                false,
            )?;
            for round in 0..6 {
                for step in 0..candidates.len() {
                    let i = if round % 2 == 0 {
                        step
                    } else {
                        candidates.len() - 1 - step
                    };
                    let (route, pipeline, threads) = candidates[i];
                    let (gpu_ms, wall_ms) = run(
                        pipeline,
                        &output,
                        threads,
                        !direct_fragment && route.starts_with("gemm_fragment_packed"),
                    )?;
                    ensure!(
                        read_words(&reference) == read_words(&output),
                        "{name} {route} changed output"
                    );
                    println!(
                        "{}",
                        serde_json::json!({"projection":name,"route":route,"rows":m,"slice_rows":slice,"n":n,"k":k,"gpu_ms":gpu_ms,"wall_ms":wall_ms,"exact_words":m as usize*n as usize})
                    );
                }
            }
        }
        Ok(())
    }
    #[cfg(all(test, not(feature = "native-gemm-tuning")))]
    pub(super) fn benchmark_fused_tiled_gate(
        &self,
        b: &CoreBlock,
        pipeline: &ComputePipelineState,
        m: u32,
        fragment: bool,
        split_m: bool,
    ) -> Result<()> {
        ensure!(
            b.ready && !b.compact && m <= b.tokens,
            "retained real activation required"
        );
        let h = self.half_workspace(b)?;
        let scales = &b
            .weight_scales
            .as_ref()
            .context("packed weights required")?[2];
        self.dispatch(
            if fragment {
                &self.core.half_fragment_pack
            } else {
                &self.core.half_tile_pack
            },
            &[&b.h2, &h.a, &h.sa],
            Shape { m, n: 0, k: H },
            groups(m.div_ceil(64), 1),
            256,
        )?;
        let gate = self.buffer((m * 2 * F * 2) as usize)?;
        let reference = self.buffer((m * F * 2) as usize)?;
        let output = self.buffer((m * F * 2) as usize)?;
        let run = |fused: bool, out: &BufferRef| -> Result<(f64, f64)> {
            objc::rc::autoreleasepool(|| {
                use objc::{msg_send, sel, sel_impl};
                let t = Instant::now();
                let cb = self.queue.new_command_buffer();
                if fused {
                    Self::encode(
                        cb,
                        pipeline,
                        &[&h.a, &b.weights[2], out, &self.silu_table, &h.sa, scales],
                        Shape { m, n: F, k: H },
                        groups(F / if fragment { 64 } else { 32 }, m.div_ceil(64)),
                        if split_m { 256 } else { 128 },
                    );
                } else {
                    Self::encode(
                        cb,
                        if fragment {
                            &self.core.half_fragment_gemm
                        } else {
                            &self.core.half_tile_gemm
                        },
                        &[&h.a, &b.weights[2], &gate, &h.sa, scales],
                        Shape { m, n: 2 * F, k: H },
                        groups(2 * F / 64, m.div_ceil(64)),
                        if fragment {
                            self.core.fragment_threads
                        } else {
                            128
                        },
                    );
                    Self::encode(
                        cb,
                        &self.swiglu,
                        &[&gate, out, &self.silu_table],
                        Shape { m, n: F, k: 0 },
                        linear_groups(m * F),
                        128,
                    );
                }
                cb.commit();
                cb.wait_until_completed();
                ensure!(
                    cb.status() == MTLCommandBufferStatus::Completed,
                    "gate fusion: {}",
                    Self::command_error(cb)
                );
                #[allow(unexpected_cfgs)]
                let a: f64 = unsafe { msg_send![cb, GPUStartTime] };
                #[allow(unexpected_cfgs)]
                let z: f64 = unsafe { msg_send![cb, GPUEndTime] };
                Ok(((z - a) * 1000.0, t.elapsed().as_secs_f64() * 1000.0))
            })
        };
        run(false, &reference)?;
        for fused in [false, true, true, false, false, true, true, false] {
            let (gpu_ms, wall_ms) = run(fused, &output)?;
            ensure!(
                read_words(&reference) == read_words(&output),
                "fused gate changed BF16 hidden output"
            );
            println!(
                "{}",
                serde_json::json!({"projection":"mlp.fc1+swiglu","route":if fused {if split_m {"fused_fragment_gate_split_m"} else if fragment {"fused_fragment_gate"} else {"fused_tiled_gate"}} else {if fragment {"separate_fragment"} else {"separate"}},"rows":m,"gpu_ms":gpu_ms,"wall_ms":wall_ms,"exact_words":m as usize*F as usize,"intermediate_bytes_avoided":if fused{m as u64*2*F as u64*2}else{0}})
            );
        }
        Ok(())
    }
    pub fn run_core_block(&self, b: &mut CoreBlock) -> Result<f64> {
        if let Some(variant) = self.half_variant.filter(|_| b.tokens >= 2048) {
            #[cfg(not(feature = "native-gemm-tuning"))]
            ensure!(
                b.weight_scales.is_some(),
                "cpu8 requires original BF16 or CPU-prepared Q4 weights"
            );
            let workspace = match b.half_workspace.take() {
                Some(w) => w,
                None => self.half_workspace(b)?,
            };
            let variant = if variant == 9 && b.weight_scales.is_none() {
                0
            } else {
                variant
            };
            let result = self.run_core_block_half(b, &workspace, variant);
            b.half_workspace = Some(workspace);
            return result;
        }
        // Qualified on real 4MP inputs on M1 Max. Keep the baseline on
        // other hardware and short text/refiner sequences.
        let tile = if self.device_name() == "Apple M1 Max" && b.tokens >= 2048 {
            4
        } else {
            0
        };
        #[cfg(feature = "native-gemm-tuning")]
        let tile = if tile == 4 && self.ping_variant {
            TILES
                .iter()
                .position(|t| t.3 == "gemm_ping_128_64_8")
                .expect("ping tile")
        } else {
            tile
        };
        self.run_core_block_impl(b, true, tile, None)
    }
    #[cfg(feature = "native-gemm-tuning")]
    pub fn half_range(&self, b: &mut CoreBlock) -> Result<serde_json::Value> {
        self.run_core_block(b)?;
        let mut result = Vec::new();
        for (name, x, k) in [
            ("h1", &b.h1, H),
            ("h2", &b.h2, H),
            ("hidden", &b.hidden, F),
            ("qkv_weight", &b.weights[0], H),
            ("out_weight", &b.weights[1], A),
            ("fc1_weight", &b.weights[2], H),
            ("fc2_weight", &b.weights[3], F),
        ] {
            let x = read_words(x);
            let mut histogram = [0usize; 256];
            let mut blocks = vec![[0usize; 256]; x.len().div_ceil(64 * k as usize)];
            for (i, &w) in x.iter().enumerate() {
                if w & 0x7fff != 0 {
                    let exponent = ((w >> 7) & 255) as usize;
                    histogram[exponent] += 1;
                    blocks[i / (64 * k as usize)][exponent] += 1;
                }
            }
            let ranges=[0i32,1,2,3,4,6,8,10,12,14].map(|shift|{
                // All BF16 mantissas are exactly representable in scaled FP16
                // normal range [-14,15]; -17..-15 may also fit subnormal.
                let lo=(127-14-shift) as usize;let hi=(127+15-shift) as usize;
                let invalid=histogram[..lo].iter().sum::<usize>()+histogram[hi+1..].iter().sum::<usize>();
                let fallback=blocks.iter().filter(|b|b[..lo].iter().chain(&b[hi+1..]).any(|&v|v!=0)).count();
                serde_json::json!({"shift":shift,"outside_normal":invalid,"fallback_tiles_conservative":fallback})
            });
            result.push(serde_json::json!({"name":name,"elements":x.len(),"tiles":blocks.len(),"ranges":ranges,"min_exponent":histogram.iter().position(|&v|v>0).map(|i|i as i32-127),"max_exponent":histogram.iter().rposition(|&v|v>0).map(|i|i as i32-127)}));
        }
        Ok(serde_json::json!({"matrices":result}))
    }

    #[cfg(feature = "native-gemm-tuning")]
    pub fn benchmark_q4_fused(
        &self,
        cp: &Checkpoint,
        b: &mut CoreBlock,
    ) -> Result<serde_json::Value> {
        ensure!(
            cp.format == (Format::AffineQ4 { group: 64 }),
            "Q4 checkpoint required"
        );
        self.run_core_block(b)?;
        let m = b.tokens;
        let attn = self.buffer((m * A * 2) as usize)?;
        self.dispatch(
            &self.core.attention_register8,
            &[&b.q, &b.k, &b.v, &attn],
            Shape { m, n: HEADS, k: D },
            groups(m.div_ceil(64), HEADS),
            256,
        )?;
        let mut result = Vec::new();
        let focused = std::env::var("P_IMAGE_Q4_FOCUSED").as_deref() == Ok("1");
        let indices = (0..Q4_FUSED.len())
            .filter(|&i| !focused || matches!(i, 1 | 2 | 6 | 8 | 9 | 11))
            .collect::<Vec<_>>();
        for ((name, n, k), x, w) in PROJECTIONS
            .into_iter()
            .zip([&b.h1, &attn, &b.h2, &b.hidden])
            .zip(&b.weights)
            .map(|((p, x), w)| (p, x, w))
        {
            let p = self.upload(cp.view(&format!("blocks.0.{name}.weight"))?.data())?;
            let scale = self.upload(cp.view(&format!("blocks.0.{name}.scales"))?.data())?;
            let bias = self.upload(cp.view(&format!("blocks.0.{name}.biases"))?.data())?;
            let lut = self.buffer(n as usize * (k as usize / 64) * 32)?;
            let a = self.buffer(m as usize * n as usize * 2)?;
            let z = self.buffer(m as usize * n as usize * 2)?;
            let sh = Shape { m, n, k };
            let base = || {
                self.submit(|cb| {
                    Self::encode(
                        cb,
                        &self.expand,
                        &[&p, &scale, &bias, w],
                        sh,
                        linear_groups(n * (k / 8)),
                        128,
                    );
                    Self::encode(
                        cb,
                        &self.gemm[4],
                        &[x, w, &a],
                        sh,
                        Self::gemm_groups(sh, 4),
                        128,
                    );
                })
            };
            let run = |i: usize| {
                let (bm, bn, _) = Q4_FUSED[i];
                self.submit(|cb| {
                    let is_lut = Q4_FUSED[i].2.contains("_lut_");
                    if is_lut {
                        Self::encode(
                            cb,
                            &self.core.q4_lut,
                            &[&scale, &bias, &lut],
                            sh,
                            linear_groups(n * (k / 64)),
                            128,
                        );
                    }
                    let scales = if is_lut { &lut } else { &scale };
                    Self::encode(
                        cb,
                        &self.core.q4_fused[i],
                        &[x, &p, scales, &bias, &z],
                        sh,
                        groups(n.div_ceil(bn), m.div_ceil(bm)),
                        128,
                    );
                })
            };
            base()?;
            for &i in &indices {
                let name = Q4_FUSED[i].2;
                run(i)?;
                ensure!(
                    read_words(&a) == read_words(&z),
                    "fused Q4 mismatch: {name}"
                );
            }
            let mut times = vec![Vec::new(); indices.len() + 1];
            for round in 0..3 {
                for j in 0..times.len() {
                    let j = if round % 2 == 0 {
                        j
                    } else {
                        times.len() - 1 - j
                    };
                    times[j].push(if j == 0 {
                        base()?
                    } else {
                        run(indices[j - 1])?
                    });
                }
            }
            let medians = times
                .iter()
                .map(|t| {
                    let mut t = t.clone();
                    t.sort_by(f64::total_cmp);
                    t[1]
                })
                .collect::<Vec<_>>();
            result.push(serde_json::json!({"name":name,"elements":m as usize*n as usize,"expanded_bytes":w.length(),"packed_bytes":p.length()+scale.length()+bias.length(),"lut_bytes":lut.length(),"times_ms":times,"median_ms":medians,"exact":true}));
        }
        Ok(
            serde_json::json!({"tokens":m,"names":std::iter::once("expand+gemm_64_64_8_s4").chain(indices.iter().map(|&i|Q4_FUSED[i].2)).collect::<Vec<_>>(),"projections":result}),
        )
    }

    /// Actual model projections, with independent scratch so timing cannot
    /// overwrite a later input through the core block's aliased buffers.
    #[cfg(feature = "native-gemm-tuning")]
    pub fn benchmark_projection_ping(&self, b: &mut CoreBlock) -> Result<serde_json::Value> {
        self.run_core_block(b)?;
        let m = b.tokens;
        let attn = self.buffer((m * A * 2) as usize)?;
        let attention = || {
            self.dispatch(
                &self.core.attention_register8,
                &[&b.q, &b.k, &b.v, &attn],
                Shape { m, n: HEADS, k: D },
                groups(m.div_ceil(64), HEADS),
                256,
            )
        };
        let mut attention_ms = Vec::new();
        for _ in 0..3 {
            attention_ms.push(attention()?);
        }
        let mut result = Vec::new();
        let tiles = (0..TILES.len())
            .filter(|&i| {
                i == 4
                    || TILES[i].3 == "gemm_ping_128_64_8"
                    || TILES[i].3 == "gemm_ping_64_128_8"
                    || TILES[i].3 == "gemm_ping_64_64_8"
            })
            .collect::<Vec<_>>();
        for ((name, n, k), x, w) in PROJECTIONS
            .into_iter()
            .zip([&b.h1, &attn, &b.h2, &b.hidden])
            .zip(&b.weights)
            .map(|((p, x), w)| (p, x, w))
        {
            let a = self.buffer(m as usize * n as usize * 2)?;
            let z = self.buffer(m as usize * n as usize * 2)?;
            let sh = Shape { m, n, k };
            let run = |i: usize, y: &BufferRef| {
                self.dispatch(&self.gemm[i], &[x, w, y], sh, Self::gemm_groups(sh, i), 128)
            };
            run(4, &a)?;
            let mut times = vec![Vec::new(); tiles.len()];
            for (j, &i) in tiles.iter().enumerate() {
                run(i, &z)?;
                ensure!(
                    read_words(&a) == read_words(&z),
                    "projection differs: {name}, {}",
                    TILES[i].3
                );
                times[j].reserve(5);
            }
            for r in 0..5 {
                for j in 0..tiles.len() {
                    let j = if r % 2 == 0 { j } else { tiles.len() - 1 - j };
                    times[j].push(run(tiles[j], &z)?);
                }
            }
            for t in &mut times {
                t.sort_by(f64::total_cmp);
            }
            result.push(serde_json::json!({"name":name,"elements":m as usize*n as usize,"times_ms":times,"median_ms":times.iter().map(|t|t[2]).collect::<Vec<_>>(),"exact":true}));
        }
        Ok(
            serde_json::json!({"tokens":m,"tiles":tiles.iter().map(|&i|TILES[i].3).collect::<Vec<_>>(),"attention_ms":attention_ms,"projections":result}),
        )
    }

    #[cfg(feature = "native-gemm-tuning")]
    pub fn benchmark_packed_projection(&self, b: &mut CoreBlock) -> Result<serde_json::Value> {
        self.run_core_block(b)?;
        let m = b.tokens;
        let attn = self.buffer((m * A * 2) as usize)?;
        self.dispatch(
            &self.core.attention_register8,
            &[&b.q, &b.k, &b.v, &attn],
            Shape { m, n: HEADS, k: D },
            groups(m.div_ceil(64), HEADS),
            256,
        )?;
        let packed = self.buffer((2 * F * H * 2) as usize)?;
        let mut result = Vec::new();
        for ((name, n, k), x, w) in PROJECTIONS
            .into_iter()
            .zip([&b.h1, &attn, &b.h2, &b.hidden])
            .zip(&b.weights)
            .map(|((p, x), w)| (p, x, w))
        {
            let a = self.buffer(m as usize * n as usize * 2)?;
            let z = self.buffer(m as usize * n as usize * 2)?;
            let sh = Shape { m, n, k };
            let base = || {
                self.dispatch(
                    &self.gemm[4],
                    &[x, w, &a],
                    sh,
                    Self::gemm_groups(sh, 4),
                    128,
                )
            };
            let mut variants = Vec::new();
            for (i, (bm, bn)) in [(64u32, 64u32), (64, 128), (128, 64)]
                .into_iter()
                .enumerate()
            {
                ensure!(n.is_multiple_of(bn), "invalid weight tile");
                let run = || {
                    self.submit(|cb| {
                        Self::encode(
                            cb,
                            &self.core.pack_weight,
                            &[w, &packed],
                            Shape { m: bn, n, k },
                            linear_groups(n * k / 4),
                            128,
                        );
                        Self::encode(
                            cb,
                            &self.core.packed_gemm[i],
                            &[x, &packed, &z],
                            sh,
                            groups(n.div_ceil(bn), m.div_ceil(bm)),
                            128,
                        );
                    })
                };
                base()?;
                run()?;
                ensure!(
                    read_words(&a) == read_words(&z),
                    "packed projection differs: {name}"
                );
                let mut bt = Vec::new();
                let mut pt = Vec::new();
                for j in 0..3 {
                    if j % 2 == 0 {
                        bt.push(base()?);
                        pt.push(run()?);
                    } else {
                        pt.push(run()?);
                        bt.push(base()?);
                    }
                }
                bt.sort_by(f64::total_cmp);
                pt.sort_by(f64::total_cmp);
                variants.push(
                    serde_json::json!({"bm":bm,"bn":bn,"base_ms":bt,"packed_ms":pt,"exact":true}),
                );
            }
            result.push(serde_json::json!({"name":name,"variants":variants}));
        }
        Ok(serde_json::json!({"tokens":m,"workspace_bytes":packed.length(),"projections":result}))
    }

    #[cfg(all(test, not(feature = "native-gemm-tuning")))]
    pub(super) fn benchmark_half_tile_layout(&self, b: &mut CoreBlock) -> Result<()> {
        ensure!(
            b.weight_scales.is_some() && !b.compact,
            "requires prepared half noncompact block"
        );
        self.run_core_block(b)?;
        let m = b.tokens;
        let attn = self.buffer((m * A * 2) as usize)?;
        self.dispatch(
            &self.core.attention_register8,
            &[&b.q, &b.k, &b.v, &attn],
            Shape { m, n: HEADS, k: D },
            groups(m.div_ceil(64), HEADS),
            256,
        )?;
        let opts = CompileOptions::new();
        opts.set_language_version(MTLLanguageVersion::V3_1);
        opts.set_fast_math_enabled(false);
        let lib = self
            .device
            .new_library_with_source(
                concat!(
                    "#define NATIVE_GEMM_TUNING 1\n",
                    include_str!("projection.metal")
                ),
                &opts,
            )
            .map_err(anyhow::Error::msg)?;
        let pipeline = |name: &str| -> Result<ComputePipelineState> {
            let f = lib.get_function(name, None).map_err(anyhow::Error::msg)?;
            self.device
                .new_compute_pipeline_state_with_function(&f)
                .map_err(anyhow::Error::msg)
        };
        let pack = pipeline("pack_half_tile64")?;
        let variants = [
            ("weight8", 8, false, "gemm_half_tile_w8"),
            ("both8", 8, true, "gemm_half_tile_both8"),
            ("both16", 16, true, "gemm_half_tile_both16"),
            ("both32", 32, true, "gemm_half_tile_both32"),
        ];
        let pipelines = variants
            .iter()
            .map(|v| pipeline(v.3))
            .collect::<Result<Vec<_>>>()?;
        let scratch = self.half_workspace(b)?;
        for (index, ((name, n, k), x)) in PROJECTIONS
            .into_iter()
            .zip([&b.h1, &attn, &b.h2, &b.hidden])
            .enumerate()
        {
            let w = &b.weights[index];
            let sb = &b.weight_scales.as_ref().unwrap()[index];
            let a = self.buffer((m * n * 2) as usize)?;
            let z = self.buffer((m * n * 2) as usize)?;
            let pa = self.buffer((m.div_ceil(64) * 64 * k * 2) as usize)?;
            let pw = self.buffer((n.div_ceil(64) * 64 * k * 2) as usize)?;
            let sh = Shape { m, n, k };
            self.dispatch(
                &self.core.half_pack,
                &[x, &scratch.a, &scratch.sa],
                Shape { m, n: 0, k },
                groups(m.div_ceil(64), 1),
                256,
            )?;
            let baseline = |dest: &BufferRef| {
                self.dispatch(
                    &self.core.cpu_half_gemm,
                    &[&scratch.a, w, dest, &scratch.sa, sb],
                    sh,
                    groups(n.div_ceil(64), m.div_ceil(64)),
                    128,
                )
            };
            baseline(&a)?;
            let mut results = Vec::new();
            for (i, (label, bk, both, _)) in variants.iter().enumerate() {
                let repack = |src: &BufferRef, dest: &BufferRef, rows: u32| {
                    self.dispatch(
                        &pack,
                        &[src, dest],
                        Shape { m: rows, n: *bk, k },
                        linear_groups(rows.div_ceil(64) * 64 * k / 8),
                        128,
                    )
                };
                let wp = repack(w, &pw, n)?;
                let ap = if *both {
                    repack(&scratch.a, &pa, m)?
                } else {
                    0.
                };
                let src = if *both { &pa } else { &scratch.a };
                let run = || {
                    self.dispatch(
                        &pipelines[i],
                        &[src, &pw, &z, &scratch.sa, sb],
                        sh,
                        groups(n.div_ceil(64), m.div_ceil(64)),
                        128,
                    )
                };
                run()?;
                ensure!(
                    read_words(&a) == read_words(&z),
                    "layout changed {name} {label}"
                );
                let mut old = Vec::new();
                let mut new = Vec::new();
                for j in 0..4 {
                    if j % 2 == 0 {
                        old.push(baseline(&a)?);
                        new.push(run()?);
                    } else {
                        new.push(run()?);
                        old.push(baseline(&a)?);
                    }
                }
                ensure!(
                    read_words(&a) == read_words(&z),
                    "layout changed {name} {label}"
                );
                results.push(serde_json::json!({"layout":label,"baseline_ms":old,"candidate_ms":new,"weight_pack_ms":wp,"activation_repack_ms":ap,"exact":true}));
            }
            println!(
                "{}",
                serde_json::json!({"projection":name,"tokens":m,"n":n,"k":k,"variants":results})
            );
        }
        Ok(())
    }

    #[cfg(feature = "native-gemm-tuning")]
    pub fn benchmark_half_shapes(&self, b: &mut CoreBlock) -> Result<serde_json::Value> {
        self.run_core_block(b)?;
        let m = b.tokens;
        let attn = self.buffer((m * A * 2) as usize)?;
        self.dispatch(
            &self.core.attention_register8,
            &[&b.q, &b.k, &b.v, &attn],
            Shape { m, n: HEADS, k: D },
            groups(m.div_ceil(64), HEADS),
            256,
        )?;
        let scratch = self.half_workspace(b)?;
        let mut result = Vec::new();
        for ((name, n, k), x, w) in PROJECTIONS
            .into_iter()
            .zip([&b.h1, &attn, &b.h2, &b.hidden])
            .zip(&b.weights)
            .map(|((p, x), w)| (p, x, w))
        {
            let a = self.buffer(m as usize * n as usize * 2)?;
            let z = self.buffer(m as usize * n as usize * 2)?;
            let sh = Shape { m, n, k };
            self.submit(|cb| {
                for (src, dest, scale, rows) in [
                    (x, &scratch.a, &scratch.sa, m),
                    (w, &scratch.b, &scratch.sb, n),
                ] {
                    Self::encode(
                        cb,
                        &self.core.half_pack,
                        &[src, dest, scale],
                        Shape { m: rows, n: 0, k },
                        groups(rows.div_ceil(64), 1),
                        256,
                    );
                }
            })?;
            let run = |i: usize, y: &BufferRef| {
                let (bm, bn, _) = HALF_SHAPES[i];
                self.dispatch(
                    &self.core.half_shapes[i],
                    &[&scratch.a, &scratch.b, y, &scratch.sa, &scratch.sb],
                    sh,
                    groups(n.div_ceil(bn), m.div_ceil(bm)),
                    128,
                )
            };
            run(0, &a)?;
            for (i, &(_, _, name_tile)) in HALF_SHAPES.iter().enumerate().skip(1) {
                run(i, &z)?;
                ensure!(
                    read_words(&a) == read_words(&z),
                    "half shape changed output: {name} {}",
                    name_tile
                );
            }
            let mut times = vec![Vec::new(); HALF_SHAPES.len()];
            for r in 0..3 {
                for j in 0..times.len() {
                    let j = if r % 2 == 0 { j } else { times.len() - 1 - j };
                    times[j].push(run(j, &z)?);
                }
            }
            for t in &mut times {
                t.sort_by(f64::total_cmp);
            }
            result.push(serde_json::json!({"name":name,"times_ms":times,"median_ms":times.iter().map(|t|t[1]).collect::<Vec<_>>(),"exact":true}));
        }
        Ok(
            serde_json::json!({"tokens":m,"shapes":HALF_SHAPES,"projections":result,"scope":"GPU projection only, excludes packing; exact against current half projection"}),
        )
    }

    #[cfg(feature = "native-gemm-tuning")]
    pub fn benchmark_group_tiles(&self, b: &mut CoreBlock) -> Result<serde_json::Value> {
        self.run_core_block(b)?;
        let m = b.tokens;
        let attn = self.buffer((m * A * 2) as usize)?;
        self.dispatch(
            &self.core.attention_register8,
            &[&b.q, &b.k, &b.v, &attn],
            Shape { m, n: HEADS, k: D },
            groups(m.div_ceil(64), HEADS),
            256,
        )?;
        let scratch = self.half_workspace(b)?;
        let mut result = Vec::new();
        let focused = std::env::var("P_IMAGE_GROUP_FOCUSED").as_deref() == Ok("1");
        let indices: Vec<usize> = (0..GROUP_TILES.len())
            .filter(|&i| !focused || matches!(i, 0 | 3 | 4 | 8))
            .collect();
        for ((name, n, k), x, w) in PROJECTIONS
            .into_iter()
            .zip([&b.h1, &attn, &b.h2, &b.hidden])
            .zip(&b.weights)
            .map(|((p, x), w)| (p, x, w))
        {
            let a = self.buffer(m as usize * n as usize * 2)?;
            let z = self.buffer(m as usize * n as usize * 2)?;
            let sh = Shape { m, n, k };
            self.submit(|cb| {
                for (src, dest, scale, rows) in [
                    (x, &scratch.a, &scratch.sa, m),
                    (w, &scratch.b, &scratch.sb, n),
                ] {
                    Self::encode(
                        cb,
                        &self.core.half_pack,
                        &[src, dest, scale],
                        Shape { m: rows, n: 0, k },
                        groups(rows.div_ceil(64), 1),
                        256,
                    );
                }
            })?;
            let run = |i: usize, y: &BufferRef| {
                let (bm, bn, threads, _) = GROUP_TILES[i];
                self.dispatch(
                    &self.core.group_tiles[i],
                    &[&scratch.a, &scratch.b, y, &scratch.sa, &scratch.sb],
                    sh,
                    groups(n.div_ceil(bn), m.div_ceil(bm)),
                    threads,
                )
            };
            run(0, &a)?;
            for &i in indices.iter().skip(1) {
                let name_tile = GROUP_TILES[i].3;
                run(i, &z)?;
                ensure!(
                    read_words(&a) == read_words(&z),
                    "group tile changed output: {name} {}",
                    name_tile
                );
            }
            let mut times = vec![Vec::new(); indices.len()];
            for r in 0..if focused { 7 } else { 3 } {
                for j in 0..times.len() {
                    let j = if r % 2 == 0 { j } else { times.len() - 1 - j };
                    times[j].push(run(indices[j], &z)?);
                }
            }
            for t in &mut times {
                t.sort_by(f64::total_cmp);
            }
            result.push(serde_json::json!({"name":name,"times_ms":times,"median_ms":times.iter().map(|t|t[t.len()/2]).collect::<Vec<_>>(),"exact":true}));
        }
        Ok(
            serde_json::json!({"tokens":m,"shapes":indices.iter().map(|&i|GROUP_TILES[i]).collect::<Vec<_>>(),"projections":result,"scope":"GPU projection only, excludes packing; exact against current half projection"}),
        )
    }

    #[cfg(feature = "native-gemm-tuning")]
    pub fn benchmark_attention_mixed(&self, b: &mut CoreBlock) -> Result<serde_json::Value> {
        self.run_core_block(b)?;
        let m = b.tokens;
        let sh = Shape { m, n: HEADS, k: D };
        let a = self.buffer((m * A * 2) as usize)?;
        let z = self.buffer((m * A * 2) as usize)?;
        let pipelines = std::iter::once(&self.core.attention_wide)
            .chain(self.core.attention_mixed.iter())
            .collect::<Vec<_>>();
        let packed = [
            self.buffer((m * A * 2) as usize)?,
            self.buffer((m * A * 2) as usize)?,
            self.buffer((m * A * 2) as usize)?,
        ];
        let flags = self.buffer(HEADS as usize * 4)?;
        let nt = (m * 32).div_ceil(4096);
        let tiles = self.buffer((nt * HEADS * 4) as usize)?;
        let run = |i: usize, y: &BufferRef| {
            self.submit(|cb| {
                if i == 12 {
                    Self::encode(
                        cb,
                        &self.core.attention_check_tiles,
                        &[&b.q, &b.k, &tiles],
                        sh,
                        groups(nt, HEADS),
                        256,
                    );
                    Self::encode(
                        cb,
                        &self.core.attention_pack_tiles,
                        &[&b.q, &b.k, &packed[0], &packed[1], &tiles, &flags],
                        sh,
                        groups(nt, HEADS),
                        256,
                    );
                    Self::encode(
                        cb,
                        &self.core.attention_checked,
                        &[&packed[0], &packed[1], &b.v, y, &flags],
                        sh,
                        groups(m.div_ceil(64), HEADS),
                        256,
                    );
                    return;
                }
                if i == 11 {
                    Self::encode(
                        cb,
                        &self.core.attention_pack_checked,
                        &[&b.q, &b.k, &packed[0], &packed[1], &flags],
                        sh,
                        groups(HEADS, 1),
                        256,
                    );
                    Self::encode(
                        cb,
                        &self.core.attention_checked,
                        &[&packed[0], &packed[1], &b.v, y, &flags],
                        sh,
                        groups(m.div_ceil(64), HEADS),
                        256,
                    );
                    return;
                }
                let qk = matches!(i, 4 | 6 | 9);
                let pv = i == 5 || i == 6;
                for (index, src) in [&b.q, &b.k, &b.v].into_iter().enumerate() {
                    if (index < 2 && qk) || (index == 2 && pv) {
                        Self::encode(
                            cb,
                            &self.core.attention_pack_half,
                            &[src, &packed[index]],
                            Shape {
                                m: m * A,
                                n: 0,
                                k: if index < 2 { 32 } else { 16 },
                            },
                            linear_groups(m * A / 4),
                            128,
                        );
                    }
                }
                let q = if qk { &packed[0] } else { &b.q };
                let k = if qk { &packed[1] } else { &b.k };
                let v = if pv { &packed[2] } else { &b.v };
                Self::encode(
                    cb,
                    pipelines[i],
                    &[q, k, v, y],
                    sh,
                    groups(m.div_ceil(64), HEADS),
                    256,
                );
            })
        };
        let indices: Vec<usize> =
            if std::env::var("P_IMAGE_ATTENTION_MIXED_FOCUS").as_deref() == Ok("1") {
                vec![0, 11, 12]
            } else {
                (0..=pipelines.len() + 1).collect()
            };
        let names = [
            "wide_fp32",
            "half_qk",
            "half_pv",
            "half_both",
            "prepacked_qk",
            "prepacked_pv",
            "prepacked_both",
            "skip_rescale",
            "key32",
            "key32_qk",
            "key32_skip",
            "checked_qk",
            "tiled_checked_qk",
        ];
        run(0, &a)?;
        let mut stats = Vec::new();
        for &i in &indices {
            run(i, &z)?;
            let mut norm = 0f64;
            let mut err = 0f64;
            let mut max = 0f64;
            let mut changed = 0usize;
            for (&x, &y) in read_words(&a).iter().zip(read_words(&z)) {
                let x1 = from_bf16(x) as f64;
                let y1 = from_bf16(y) as f64;
                ensure!(x1.is_finite() && y1.is_finite(), "nonfinite attention");
                norm += x1 * x1;
                let d = (x1 - y1).abs();
                err += d * d;
                max = max.max(d);
                changed += usize::from(x != y);
            }
            stats.push(serde_json::json!({"relative_l2":(err/norm).sqrt(),"max_abs":max,"changed":changed}));
        }
        let mut times = vec![Vec::new(); indices.len()];
        for r in 0..7 {
            for j in 0..indices.len() {
                let j = if r % 2 == 0 { j } else { indices.len() - 1 - j };
                times[j].push(run(indices[j], &z)?);
            }
        }
        let median = times
            .iter()
            .map(|t| {
                let mut t = t.clone();
                t.sort_by(f64::total_cmp);
                t[3]
            })
            .collect::<Vec<_>>();
        let mut pack_times = [Vec::new(), Vec::new()];
        for r in 0..9 {
            for j in [r % 2, 1 - r % 2] {
                let ms = self.submit(|cb| {
                    if j == 0 {
                        Self::encode(
                            cb,
                            &self.core.attention_pack_checked,
                            &[&b.q, &b.k, &packed[0], &packed[1], &flags],
                            sh,
                            groups(HEADS, 1),
                            256,
                        );
                    } else {
                        Self::encode(
                            cb,
                            &self.core.attention_check_tiles,
                            &[&b.q, &b.k, &tiles],
                            sh,
                            groups(nt, HEADS),
                            256,
                        );
                        Self::encode(
                            cb,
                            &self.core.attention_pack_tiles,
                            &[&b.q, &b.k, &packed[0], &packed[1], &tiles, &flags],
                            sh,
                            groups(nt, HEADS),
                            256,
                        );
                    }
                })?;
                pack_times[j].push(ms);
            }
        }
        let pack_median = pack_times.each_ref().map(|v| {
            let mut v = v.clone();
            v.sort_by(f64::total_cmp);
            v[4]
        });
        let max_qkv = [&b.q, &b.k, &b.v].map(|b| {
            read_words(b)
                .iter()
                .map(|&x| from_bf16(x).abs())
                .fold(0f32, f32::max)
        });
        Ok(
            serde_json::json!({"tokens":m,"elements":read_words(&a).len(),"names":indices.iter().map(|&i|names[i]).collect::<Vec<_>>(),"times_ms":times,"median_ms":median,"errors":stats,"max_qkv":max_qkv,"pack_times_ms":pack_times,"pack_median_ms":pack_median,"tile_flag_bytes":tiles.length(),"checked_heads":unsafe{std::slice::from_raw_parts(flags.contents().cast::<u32>(),HEADS as usize)}.iter().sum::<u32>()}),
        )
    }

    /// Compare the register-only softmax with the current path on the actual
    /// Q/K/V generated by a completed core block. No synthetic inputs.
    #[cfg(feature = "native-gemm-tuning")]
    pub fn benchmark_attention_registers(&self, b: &mut CoreBlock) -> Result<serde_json::Value> {
        self.run_core_block(b)?;
        let m = b.tokens;
        let shape = Shape { m, n: HEADS, k: D };
        let run = |p: &ComputePipelineState, y: &BufferRef, g: u32| -> Result<f64> {
            ensure!(
                p.max_total_threads_per_threadgroup() >= u64::from(g * 32),
                "unsupported attention group count"
            );
            self.dispatch(
                p,
                &[&b.q, &b.k, &b.v, y],
                shape,
                groups(m.div_ceil(g * 8), HEADS),
                u64::from(g * 32),
            )
        };
        let a = self.buffer((m * A * 2) as usize)?;
        let z = self.buffer((m * A * 2) as usize)?;
        let focused = std::env::var("P_IMAGE_ATTENTION_FOCUSED").as_deref() == Ok("1");
        let mut variants = vec![(
            "attention_register8_pad8",
            8,
            &self.core.attention_register8,
        )];
        if !focused {
            variants.push(("attention_shared4", 4, &self.core.attention_shared4));
        }
        for ((name, g), p) in ATTENTION_TRIALS.iter().zip(&self.core.attention_trials) {
            if *name == "attention_register8_pad8" {
                continue;
            }
            if !focused
                || matches!(
                    *name,
                    "attention_wide1_g8" | "attention_load2_g8" | "attention_ping8_pad0"
                )
            {
                variants.push((name, *g, p));
            }
        }
        run(variants[0].2, &a, variants[0].1)?;
        let mut exact = Vec::new();
        for (_, g, p) in &variants {
            run(p, &z, *g)?;
            exact.push(read_words(&a) == read_words(&z));
        }
        let mut times = vec![Vec::new(); variants.len()];
        for round in 0..if focused { 9 } else { 5 } {
            for i in 0..variants.len() {
                let i = if round % 2 == 0 {
                    i
                } else {
                    variants.len() - 1 - i
                };
                times[i].push(run(variants[i].2, &z, variants[i].1)?);
            }
        }
        for (i, (_, g, p)) in variants.iter().enumerate() {
            run(p, &z, *g)?;
            exact[i] &= read_words(&a) == read_words(&z);
        }
        ensure!(exact.iter().all(|v| *v), "attention trial changed output");
        let medians = times
            .iter()
            .map(|t| {
                let mut t = t.clone();
                t.sort_by(f64::total_cmp);
                t[t.len() / 2]
            })
            .collect::<Vec<_>>();
        Ok(
            serde_json::json!({"tokens":m,"heads":HEADS,"elements":read_words(&a).len(),"names":variants.iter().map(|v|v.0).collect::<Vec<_>>(),"exact":exact,"times_ms":times,"median_ms":medians}),
        )
    }

    pub fn half_workspace(&self, b: &CoreBlock) -> Result<HalfWorkspace> {
        Ok(HalfWorkspace {
            #[cfg(test)]
            fragment_weight: if self.core.fragment_pipelines.is_some() {
                Some(self.buffer((2 * F * H * 2) as usize)?)
            } else {
                None
            },
            a: self.buffer(
                ((if matches!(self.q4_direct, 4 | 5) {
                    b.tokens.div_ceil(64) * 64
                } else {
                    b.tokens
                }) * F
                    * 2) as usize,
            )?,
            #[cfg(feature = "native-gemm-tuning")]
            b: self.buffer(if b.weight_scales.is_some() {
                2
            } else {
                (2 * F * H * 2) as usize
            })?,
            sa: self.buffer(b.tokens.div_ceil(64) as usize * 4)?,
            #[cfg(feature = "native-gemm-tuning")]
            sb: self.buffer((2 * F).div_ceil(64) as usize * 4)?,
        })
    }

    pub fn run_core_block_half(
        &self,
        b: &mut CoreBlock,
        w: &HalfWorkspace,
        k: usize,
    ) -> Result<f64> {
        ensure!(
            k < 10 && (k == 9) == b.weight_scales.is_some(),
            "invalid half tile or weight format"
        );
        self.run_core_block_impl(b, true, 4, Some((w, k)))
    }

    /// Diagnostic tile selection, not a public renderer option.
    pub fn run_core_block_variant(
        &self,
        b: &mut CoreBlock,
        shared: bool,
        tile: usize,
    ) -> Result<f64> {
        ensure!(!b.compact, "diagnostic requires noncompact block");
        ensure!(
            b.weight_scales.is_none(),
            "BF16 diagnostic cannot consume CPU packed weights"
        );
        self.run_core_block_impl(b, shared, tile, None)
    }
    fn encode_half_projection_slice(
        &self,
        cb: &CommandBufferRef,
        operands: (&BufferRef, &BufferRef, &BufferRef),
        workspace: (&HalfWorkspace, &BufferRef),
        s: Shape,
        first: u32,
        tiled: bool,
    ) {
        debug_assert_eq!(first % 64, 0);
        let (x, w, y) = operands;
        let (workspace, sb) = workspace;
        let (a, sa) = (&workspace.a, &workspace.sa);
        if tiled && self.q4_direct == 5 {
            Self::encode_offsets(
                cb,
                &self.core.half_fragment_pack,
                (&[x, a, sa], &[u64::from(first) * u64::from(s.k) * 2, 0, 0]),
                Shape {
                    m: s.m,
                    n: 0,
                    k: s.k,
                },
                groups(s.m.div_ceil(64), 1),
                256,
            );
            let threads = self.core.fragment_threads;
            Self::encode_offsets(
                cb,
                &self.core.half_fragment_gemm,
                (
                    &[a, w, y, sa, sb],
                    &[0, 0, u64::from(first) * u64::from(s.n) * 2, 0, 0],
                ),
                s,
                groups(s.n.div_ceil(64), s.m.div_ceil(64)),
                threads,
            );
            return;
        }
        #[cfg(test)]
        if tiled && let Some([gemm, pack_a, pack_b]) = &self.core.fragment_pipelines {
            Self::encode_offsets(
                cb,
                pack_a,
                (&[x, a, sa], &[u64::from(first) * u64::from(s.k) * 2, 0, 0]),
                Shape {
                    m: s.m,
                    n: 0,
                    k: s.k,
                },
                groups(s.m.div_ceil(64), 1),
                256,
            );
            let weight: &BufferRef = {
                let weight = workspace
                    .fragment_weight
                    .as_ref()
                    .expect("fragment workspace");
                Self::encode(
                    cb,
                    pack_b,
                    &[w, weight],
                    Shape {
                        m: s.n,
                        n: 0,
                        k: s.k,
                    },
                    groups((s.n.div_ceil(64) * s.k * 8).div_ceil(128), 1),
                    128,
                );
                weight
            };
            Self::encode_offsets(
                cb,
                gemm,
                (
                    &[a, weight, y, sa, sb],
                    &[0, 0, u64::from(first) * u64::from(s.n) * 2, 0, 0],
                ),
                s,
                groups(s.n.div_ceil(64), s.m.div_ceil(64)),
                128,
            );
            return;
        }

        // Only the input and destination are offset. Scratch is local to
        // this slice, including its per-64-row scale indices.
        Self::encode_offsets(
            cb,
            if tiled {
                &self.core.half_tile_pack
            } else {
                &self.core.half_pack
            },
            (&[x, a, sa], &[u64::from(first) * u64::from(s.k) * 2, 0, 0]),
            Shape {
                m: s.m,
                n: 0,
                k: s.k,
            },
            groups(s.m.div_ceil(64), 1),
            256,
        );
        let (bm, bn, threads) = (64, 64, 128);
        #[cfg(test)]
        let (bm, bn, threads) = if tiled {
            self.core.half_tile_geometry
        } else {
            (bm, bn, threads)
        };
        let pipeline = if tiled {
            &self.core.half_tile_gemm
        } else {
            &self.core.cpu_half_gemm
        };
        #[cfg(test)]
        let pipeline = if tiled && s.k == H && (s.n == 3 * A || s.n == 2 * F) {
            self.core.half_tile_targeted.as_ref().unwrap_or(pipeline)
        } else {
            pipeline
        };
        Self::encode_offsets(
            cb,
            pipeline,
            (
                &[a, w, y, sa, sb],
                &[0, 0, u64::from(first) * u64::from(s.n) * 2, 0, 0],
            ),
            s,
            groups(s.n.div_ceil(bn), s.m.div_ceil(bm)),
            threads,
        );
    }

    fn run_core_block_impl(
        &self,
        b: &mut CoreBlock,
        shared: bool,
        tile: usize,
        half: Option<(&HalfWorkspace, usize)>,
    ) -> Result<f64> {
        ensure!(
            b.weight_scales.is_none() || half.is_some_and(|(_, v)| v == 9),
            "CPU-packed weights require CPU half arithmetic"
        );
        #[cfg(not(feature = "native-gemm-tuning"))]
        ensure!(
            !b.gate_compact || {
                #[cfg(test)]
                {
                    self.core.fragment_gate.is_some()
                        && self.q4_direct == 5
                        && half.is_some_and(|(_, v)| v == 9)
                }
                #[cfg(not(test))]
                {
                    false
                }
            },
            "compact gate requires fusion kernel"
        );
        ensure!(tile < TILES.len(), "invalid tile");
        b.ready = false;
        #[cfg(feature = "native-gemm-tuning")]
        if self.packed_variant && b.tokens >= 2048 && half.is_none() && b.packed_workspace.is_none()
        {
            b.packed_workspace = Some(self.buffer((2 * F * H * 2) as usize)?);
        }
        let m = b.tokens;
        let shape = |n, k| Shape { m, n, k };
        let tiled = matches!(self.q4_direct, 4 | 5)
            && b.format == (Format::AffineQ4 { group: 64 })
            && b.weight_scales.is_some();
        let h = shape(H, 0);
        let encode_phase = |cb: &CommandBufferRef, mask: u16, row_slice: Option<(u32, u32)>| {
            let gemm = |x: &BufferRef, w: &BufferRef, y: &BufferRef, n, k| {
                let s = shape(n, k);
                if let Some((first, count)) = row_slice {
                    // Each aligned row slice preserves the original 64-row
                    // activation scaling groups and K accumulation order.
                    let s = Shape { m: count, n, k };
                    if let Some((h, 9)) = half {
                        let index = PROJECTIONS
                            .iter()
                            .position(|&(_, a, b)| a == n && b == k)
                            .expect("projection shape");
                        let scales = &b.weight_scales.as_ref().expect("CPU packed weights")[index];
                        self.encode_half_projection_slice(
                            cb,
                            (x, w, y),
                            (h, scales),
                            s,
                            first,
                            tiled,
                        );
                        return;
                    }
                    Self::encode_offsets(
                        cb,
                        &self.gemm[tile],
                        (
                            &[x, w, y],
                            &[
                                u64::from(first) * u64::from(k) * 2,
                                0,
                                u64::from(first) * u64::from(n) * 2,
                            ],
                        ),
                        s,
                        Self::gemm_groups(s, tile),
                        128,
                    );
                    return;
                }
                if let Some((h, variant)) = half {
                    if variant == 9 {
                        let index = PROJECTIONS
                            .iter()
                            .position(|&(_, a, b)| a == n && b == k)
                            .expect("projection shape");
                        let scales = &b.weight_scales.as_ref().expect("CPU packed weights")[index];
                        if tiled {
                            self.encode_half_projection_slice(
                                cb,
                                (x, w, y),
                                (h, scales),
                                s,
                                0,
                                true,
                            );
                            return;
                        }
                        Self::encode(
                            cb,
                            &self.core.half_pack,
                            &[x, &h.a, &h.sa],
                            Shape { m, n: 0, k },
                            groups(m.div_ceil(64), 1),
                            256,
                        );
                        let (pipeline, bm, bn) = (&self.core.cpu_half_gemm, 64u32, 64u32);
                        #[cfg(feature = "native-gemm-tuning")]
                        let (pipeline, bm, bn) = if self.half_shape_variant {
                            let variant = [13, 0, 12, 8][index];
                            let (bm, bn, _) = HALF_SHAPES[variant];
                            (&self.core.half_shapes[variant], bm, bn)
                        } else {
                            (pipeline, bm, bn)
                        };
                        let threads = 128;
                        #[cfg(feature = "native-gemm-tuning")]
                        let (pipeline, bm, bn, threads) = if self.group_variant {
                            let variant = [3, 0, 3, 4][index];
                            let (bm, bn, threads, _) = GROUP_TILES[variant];
                            (&self.core.group_tiles[variant], bm, bn, threads)
                        } else {
                            (pipeline, bm, bn, threads)
                        };
                        Self::encode(
                            cb,
                            pipeline,
                            &[&h.a, w, y, &h.sa, scales],
                            s,
                            groups(n.div_ceil(bn), m.div_ceil(bm)),
                            threads,
                        );
                        return;
                    }
                    #[cfg(feature = "native-gemm-tuning")]
                    {
                        for (src, dest, factors, rows) in [(x, &h.a, &h.sa, m), (w, &h.b, &h.sb, n)]
                        {
                            let sh = Shape { m: rows, n: 0, k };
                            if !(3..6).contains(&variant) {
                                Self::encode(
                                    cb,
                                    &self.core.half_pack,
                                    &[src, dest, factors],
                                    sh,
                                    groups(rows.div_ceil(64), 1),
                                    256,
                                );
                            } else {
                                Self::encode(
                                    cb,
                                    &self.core.half_scale,
                                    &[src, factors],
                                    sh,
                                    groups(rows.div_ceil(64), 1),
                                    256,
                                );
                            }
                        }
                        let (a, b) = if !(3..6).contains(&variant) {
                            (&*h.a, &*h.b)
                        } else {
                            (x, w)
                        };
                        Self::encode(
                            cb,
                            &self.core.half_gemm[variant],
                            &[a, b, y, &h.sa, &h.sb],
                            s,
                            groups(n.div_ceil(64), m.div_ceil(64)),
                            128,
                        );
                        return;
                    }
                    #[cfg(not(feature = "native-gemm-tuning"))]
                    unreachable!("validated CPU half variant");
                }

                #[cfg(feature = "native-gemm-tuning")]
                if self.packed_variant && m >= 2048 {
                    let packed = b.packed_workspace.as_ref().expect("packed workspace");
                    let (variant, bm, bn) = if n == 3 * A || n == 2 * F {
                        (2, 128u32, 64u32)
                    } else {
                        (0, 64, 64)
                    };
                    Self::encode(
                        cb,
                        &self.core.pack_weight,
                        &[w, packed],
                        Shape { m: bn, n, k },
                        linear_groups(n * k / 4),
                        128,
                    );
                    Self::encode(
                        cb,
                        &self.core.packed_gemm[variant],
                        &[x, packed, y],
                        s,
                        groups(n.div_ceil(bn), m.div_ceil(bm)),
                        128,
                    );
                    return;
                }
                // Mixed policy: the large FC1 and attention output benefit
                // from a wider output tile; retain the existing FC2 tile.
                #[cfg(feature = "native-gemm-tuning")]
                let tile = if self.ping_variant && TILES[tile].3 == "gemm_ping_128_64_8" {
                    if n == H && k == F {
                        4
                    } else if n == 2 * F || (n == H && k == A) {
                        TILES
                            .iter()
                            .position(|t| t.3 == "gemm_ping_64_128_8")
                            .expect("wide ping")
                    } else {
                        tile
                    }
                } else {
                    tile
                };
                Self::encode(
                    cb,
                    &self.gemm[tile],
                    &[x, w, y],
                    s,
                    Self::gemm_groups(s, tile),
                    128,
                );
            };
            let use_register = shared
                && self.device_name() == "Apple M1 Max"
                && m >= 2048
                && self
                    .core
                    .attention_register8
                    .max_total_threads_per_threadgroup()
                    >= 256;
            #[cfg(feature = "native-gemm-tuning")]
            let half_qk = self.half_qk == 1
                && b.compact
                && use_register
                && self.core.attention_mixed[3].max_total_threads_per_threadgroup() >= 256;
            if mask & 1 != 0 {
                Self::encode(
                    cb,
                    &self.core.rms,
                    &[
                        &b.x,
                        &b.norms[0],
                        &b.modulation[0],
                        &b.modulation[1],
                        &b.rows,
                        &b.h1,
                    ],
                    h,
                    groups(m, 1),
                    self.core.rms.max_total_threads_per_threadgroup().min(1024),
                );
            }
            if mask & 32 != 0 {
                gemm(&b.h1, &b.weights[0], &b.qkv, 3 * A, H);
            }
            if mask & 64 != 0 {
                let qkv = &self.core.qkv;
                #[cfg(feature = "native-gemm-tuning")]
                let qkv = if half_qk { &self.core.qkv_half } else { qkv };
                Self::encode(
                    cb,
                    qkv,
                    &[
                        &b.qkv,
                        &b.norms[2],
                        &b.norms[3],
                        &b.cos,
                        &b.sin,
                        &b.q,
                        &b.k,
                        &b.v,
                    ],
                    shape(
                        HEADS,
                        if b.format == Format::PublisherBf16 {
                            A
                        } else {
                            D
                        },
                    ),
                    groups(m, HEADS),
                    32,
                );
            }
            if mask & 2 != 0 {
                let (attention, queries, threads) = if use_register {
                    #[cfg(not(test))]
                    let g = 8;
                    #[cfg(test)]
                    let g = self.core.attention_test_groups;
                    #[cfg(not(test))]
                    let q = g * 8;
                    #[cfg(test)]
                    let q = self.core.attention_test_queries;
                    (&self.core.attention_register8, q, u64::from(g * 32))
                } else if shared {
                    (&self.core.attention_shared4, 32, 128)
                } else {
                    (&self.core.attention, 8, 32)
                };
                #[cfg(feature = "native-gemm-tuning")]
                let attention = if self.ping_variant && use_register {
                    let index = ATTENTION_TRIALS
                        .iter()
                        .position(|&(n, _)| n == "attention_ping8_pad16")
                        .expect("ping attention");
                    &self.core.attention_trials[index]
                } else {
                    attention
                };
                // Qualified with real BF16 7863-token data. Keep the
                // existing kernel on smaller sequences and Q4 checkpoints.
                let wide = self.wide_attention.unwrap_or(
                    !cfg!(feature = "native-gemm-tuning")
                        && m >= 7863
                        && b.format == Format::PublisherBf16,
                );
                let attention = if wide
                    && use_register
                    && self.core.attention_wide.max_total_threads_per_threadgroup() >= 256
                {
                    &self.core.attention_wide
                } else {
                    attention
                };
                // Exact BF16 inputs, FP32 MMA and softmax ordering are
                // unchanged. Share the BF16-to-FP32 conversion across
                // eight query groups; skip multiplication by one only.
                let float_stage = tiled
                    && use_register
                    && self.wide_attention.is_none()
                    && self
                        .core
                        .attention_float_stage
                        .max_total_threads_per_threadgroup()
                        >= 256;
                #[cfg(test)]
                let float_stage = float_stage && !self.core.attention_test_override;
                let attention = if float_stage {
                    &self.core.attention_float_stage
                } else {
                    attention
                };
                #[cfg(feature = "native-gemm-tuning")]
                let attention = if half_qk {
                    &self.core.attention_mixed[3]
                } else {
                    attention
                };
                let checked = b.qk_flags.as_ref().filter(|_| {
                    self.half_qk >= 2
                        && use_register
                        && self
                            .core
                            .attention_checked
                            .max_total_threads_per_threadgroup()
                            >= 256
                });
                if let Some(flags) = checked {
                    #[cfg(feature = "native-gemm-tuning")]
                    let tiled = b.qk_tiles.as_ref().filter(|_| self.half_qk == 3);
                    #[cfg(not(feature = "native-gemm-tuning"))]
                    let tiled: Option<&Buffer> = None;
                    if let Some(tiles) = tiled {
                        #[cfg(feature = "native-gemm-tuning")]
                        {
                            let nt = (m * 32).div_ceil(4096);
                            Self::encode(
                                cb,
                                &self.core.attention_check_tiles,
                                &[&b.q, &b.k, tiles],
                                shape(HEADS, D),
                                groups(nt, HEADS),
                                256,
                            );
                            Self::encode(
                                cb,
                                &self.core.attention_pack_tiles,
                                &[&b.q, &b.k, &b.q, &b.k, tiles, flags],
                                shape(HEADS, D),
                                groups(nt, HEADS),
                                256,
                            );
                        }
                        #[cfg(not(feature = "native-gemm-tuning"))]
                        let _ = tiles;
                    } else {
                        Self::encode(
                            cb,
                            &self.core.attention_pack_checked,
                            &[&b.q, &b.k, &b.q, &b.k, flags],
                            shape(HEADS, D),
                            groups(HEADS, 1),
                            256,
                        );
                    }
                    Self::encode(
                        cb,
                        &self.core.attention_checked,
                        &[&b.q, &b.k, &b.v, &b.attn, flags],
                        shape(HEADS, D),
                        groups(m.div_ceil(64), HEADS),
                        256,
                    );
                    #[cfg(test)]
                    if let Some(fallback) = &self.core.attention_checked_fallback {
                        Self::encode(
                            cb,
                            fallback,
                            &[&b.q, &b.k, &b.v, &b.attn, flags],
                            shape(HEADS, D),
                            groups(m.div_ceil(64), HEADS),
                            256,
                        );
                    }
                } else {
                    #[cfg(test)]
                    if let Some(pack) = &self.core.attention_lane_pack {
                        let bytes = u64::from(m.div_ceil(16) * 16) * u64::from(HEADS * D * 2);
                        assert!(
                            b.qkv.length() >= bytes * 2 && b.qkv.contents() != b.attn.contents()
                        );
                        Self::encode_offsets(
                            cb,
                            pack,
                            (&[&b.k, &b.v, &b.qkv, &b.qkv], &[0, 0, 0, bytes]),
                            shape(HEADS, D),
                            groups((m.div_ceil(16) * 16 * 64).div_ceil(256), HEADS),
                            256,
                        );
                        Self::encode_offsets(
                            cb,
                            attention,
                            (&[&b.q, &b.qkv, &b.qkv, &b.attn], &[0, 0, bytes, 0]),
                            shape(HEADS, D),
                            groups(m.div_ceil(queries), HEADS),
                            threads,
                        );
                    } else {
                        Self::encode(
                            cb,
                            attention,
                            &[&b.q, &b.k, &b.v, &b.attn],
                            shape(HEADS, D),
                            groups(m.div_ceil(queries), HEADS),
                            threads,
                        );
                    }
                    #[cfg(not(test))]
                    Self::encode(
                        cb,
                        attention,
                        &[&b.q, &b.k, &b.v, &b.attn],
                        shape(HEADS, D),
                        groups(m.div_ceil(queries), HEADS),
                        threads,
                    );
                }
            }
            if mask & 4 != 0 {
                gemm(&b.attn, &b.weights[1], &b.attention, H, A);
            }
            if mask & 128 != 0 {
                #[cfg(feature = "native-gemm-tuning")]
                let fuse_rms = self.fusion & 1 != 0
                    && self.core.fused_rms.max_total_threads_per_threadgroup()
                        >= self.core.rms.max_total_threads_per_threadgroup().min(1024);
                #[cfg(not(feature = "native-gemm-tuning"))]
                let fuse_rms = false;
                if fuse_rms {
                    #[cfg(feature = "native-gemm-tuning")]
                    Self::encode(
                        cb,
                        &self.core.fused_rms,
                        &[
                            &b.x,
                            &b.attention,
                            &b.modulation[2],
                            &b.norms[1],
                            &b.modulation[3],
                            &b.modulation[4],
                            &b.rows,
                            &b.residual,
                            &b.h2,
                        ],
                        h,
                        groups(m, 1),
                        self.core.rms.max_total_threads_per_threadgroup().min(1024),
                    );
                } else {
                    Self::encode(
                        cb,
                        &self.core.residual,
                        &[&b.x, &b.attention, &b.modulation[2], &b.rows, &b.residual],
                        h,
                        linear_groups(m * H),
                        128,
                    );
                    Self::encode(
                        cb,
                        &self.core.rms,
                        &[
                            &b.residual,
                            &b.norms[1],
                            &b.modulation[3],
                            &b.modulation[4],
                            &b.rows,
                            &b.h2,
                        ],
                        h,
                        groups(m, 1),
                        self.core.rms.max_total_threads_per_threadgroup().min(1024),
                    );
                }
            }
            #[cfg(feature = "native-gemm-tuning")]
            let fuse_gate = (self.fusion & 2 != 0 || b.gate_compact)
                && m >= 2048
                && (half.is_none() || half.is_some_and(|(_, v)| v == 9));
            #[cfg(not(feature = "native-gemm-tuning"))]
            let fuse_gate = false;
            #[cfg(all(test, not(feature = "native-gemm-tuning")))]
            let fuse_gate = fuse_gate || (b.gate_compact && self.core.fragment_gate.is_some());
            if mask & 8 != 0 {
                #[cfg(all(test, not(feature = "native-gemm-tuning")))]
                if let Some(pipeline) = self.core.fragment_gate.as_ref().filter(|_| b.gate_compact)
                {
                    let (workspace, _) = half.expect("fragment gate requires half workspace");
                    let (first, count) = row_slice.unwrap_or((0, m));
                    let scales = &b.weight_scales.as_ref().expect("fragment scales")[2];
                    Self::encode_offsets(
                        cb,
                        &self.core.half_fragment_pack,
                        (
                            &[&b.h2, &workspace.a, &workspace.sa],
                            &[u64::from(first) * u64::from(H) * 2, 0, 0],
                        ),
                        Shape {
                            m: count,
                            n: 0,
                            k: H,
                        },
                        groups(count.div_ceil(64), 1),
                        256,
                    );
                    Self::encode_offsets(
                        cb,
                        pipeline,
                        (
                            &[
                                &workspace.a,
                                &b.weights[2],
                                &b.hidden,
                                &self.silu_table,
                                &workspace.sa,
                                scales,
                            ],
                            &[0, 0, u64::from(first) * u64::from(F) * 2, 0, 0, 0],
                        ),
                        Shape {
                            m: count,
                            n: F,
                            k: H,
                        },
                        groups(F / 64, count.div_ceil(64)),
                        128,
                    );
                } else if !fuse_gate {
                    gemm(&b.h2, &b.weights[2], &b.gate_value, 2 * F, H);
                }
                #[cfg(not(all(test, not(feature = "native-gemm-tuning"))))]
                if fuse_gate {
                    #[cfg(feature = "native-gemm-tuning")]
                    if let Some((h, _)) = half {
                        Self::encode(
                            cb,
                            &self.core.half_pack,
                            &[&b.h2, &h.a, &h.sa],
                            shape(0, H),
                            groups(m.div_ceil(64), 1),
                            256,
                        );
                        Self::encode(
                            cb,
                            &self.core.fused_gate[1 + 2 * usize::from(b.gate_compact)],
                            &[
                                &h.a,
                                &b.weights[2],
                                &b.hidden,
                                &b.gate_value,
                                &self.silu_table,
                                &h.sa,
                                &b.weight_scales.as_ref().expect("half scales")[2],
                            ],
                            shape(F, H),
                            groups(F.div_ceil(32), m.div_ceil(64)),
                            128,
                        );
                    } else {
                        Self::encode(
                            cb,
                            &self.core.fused_gate[2 * usize::from(b.gate_compact)],
                            &[
                                &b.h2,
                                &b.weights[2],
                                &b.hidden,
                                &b.gate_value,
                                &self.silu_table,
                            ],
                            shape(F, H),
                            groups(F.div_ceil(32), m.div_ceil(64)),
                            128,
                        );
                    }
                } else {
                    gemm(&b.h2, &b.weights[2], &b.gate_value, 2 * F, H);
                }
            }
            if mask & 256 != 0 && !fuse_gate {
                Self::encode(
                    cb,
                    &self.swiglu,
                    &[&b.gate_value, &b.hidden, &self.silu_table],
                    shape(F, 0),
                    linear_groups(m * F),
                    128,
                );
            }
            if mask & 16 != 0 {
                gemm(&b.hidden, &b.weights[3], &b.mlp, H, F);
            }
            if mask & 512 != 0 {
                Self::encode(
                    cb,
                    &self.core.residual,
                    &[&b.residual, &b.mlp, &b.modulation[5], &b.rows, &b.output],
                    h,
                    linear_groups(m * H),
                    128,
                );
            }
        };
        use std::sync::atomic::Ordering;
        let start = Instant::now();
        let transient = |e: &anyhow::Error| {
            e.chain()
                .any(|c| c.to_string().contains("Impacting Interactivity"))
        };
        let split = |fine: bool| -> Result<()> {
            if fine
                && (half.is_none() || half.is_some_and(|(_, v)| v == 9))
                && !cfg!(feature = "native-gemm-tuning")
                && m >= 2048
            {
                // Separate the large projections into independent aligned row
                // slices; normal dispatch remains unchanged. Scratch buffers
                // still have their full dimensions for elementwise/attention.
                for phase in [1u16, 32, 64, 2, 4, 128, 8, 256, 16, 512] {
                    if matches!(phase, 32 | 4 | 8 | 16) {
                        for first in (0..m).step_by(512) {
                            let mut pending = vec![(first, (m - first).min(512))];
                            while let Some((first, count)) = pending.pop() {
                                match self
                                    .submit(|cb| encode_phase(cb, phase, Some((first, count))))
                                {
                                    Ok(_) => {}
                                    Err(error) if transient(&error) && count > 64 => {
                                        // A failed command may partially write its own output,
                                        // but never reads that output or modifies its inputs.
                                        // Retrying only the failed row interval is safe.
                                        let left = (count.div_ceil(128) * 64).min(count - 1);
                                        pending.push((first + left, count - left));
                                        pending.push((first, left));
                                    }
                                    Err(error) => {
                                        return Err(error.context(format!(
                                            "split projection {phase} rows {first}..{}",
                                            first + count
                                        )));
                                    }
                                }
                            }
                        }
                    } else {
                        self.submit(|cb| encode_phase(cb, phase, None))
                            .with_context(|| format!("split block phase {phase}"))?;
                    }
                }
            } else {
                for phase in [1u16 | 32 | 64, 2, 4 | 128, 8 | 256, 16 | 512] {
                    self.submit(|cb| encode_phase(cb, phase, None))
                        .with_context(|| format!("split block phase {phase}"))?;
                }
            }
            Ok(())
        };
        #[cfg(test)]
        if self.core.phase_profile && tiled {
            let mut phases = Vec::new();
            for (name, mask) in [
                ("rms", 1u16),
                ("qkv_projection", 32),
                ("qkv_rope", 64),
                ("attention", 2),
                ("out_projection", 4),
                ("residual_rms", 128),
                ("fc1", 8),
                ("swiglu", 256),
                ("fc2", 16),
                ("residual", 512),
            ] {
                let (wall_ms, gpu_ms) = objc::rc::autoreleasepool(|| -> Result<_> {
                    use objc::{msg_send, sel, sel_impl};
                    let t = Instant::now();
                    let cb = self.queue.new_command_buffer();
                    encode_phase(cb, mask, None);
                    cb.commit();
                    cb.wait_until_completed();
                    ensure!(
                        cb.status() == MTLCommandBufferStatus::Completed,
                        "profile phase {name}: {}",
                        Self::command_error(cb)
                    );
                    #[allow(unexpected_cfgs)]
                    let a: f64 = unsafe { msg_send![cb, GPUStartTime] };
                    #[allow(unexpected_cfgs)]
                    let z: f64 = unsafe { msg_send![cb, GPUEndTime] };
                    Ok((t.elapsed().as_secs_f64() * 1000.0, (z - a) * 1000.0))
                })?;
                phases.push(serde_json::json!({"phase":name,"wall_ms":wall_ms,"gpu_ms":gpu_ms}));
            }
            let accepted = b.qk_flags.as_ref().map(|flags| {
                let flags = unsafe {
                    std::slice::from_raw_parts(flags.contents().cast::<u32>(), HEADS as usize)
                };
                flags.iter().filter(|&&v| v == 1).count()
            });
            println!(
                "{}",
                serde_json::json!({"phase_profile":phases,"tokens":m,"checked_heads":accepted})
            );
            b.ready = true;
            return Ok(start.elapsed().as_secs_f64() * 1000.0);
        }
        let forced = self.split_blocks.load(Ordering::Relaxed);
        let force_fine = self.split_projections;
        let mut remaining = self.split_recovery.load(Ordering::Relaxed);
        let mut needs_split = forced || force_fine || remaining > 0;
        if !needs_split && let Err(error) = self.submit(|cb| encode_phase(cb, 1023, None)) {
            if !transient(&error) {
                return Err(error);
            }
            eprintln!("Metal interactivity error; retrying block in smaller submissions: {error}");
            needs_split = true;
            remaining = 8;
        }
        if needs_split {
            // Restart the complete layer, not a partially written phase.
            // In particular the Q/K phase may already have packed its input.
            for attempt in 0..=3 {
                match split(force_fine || remaining > 0 || attempt > 0) {
                    Ok(()) => break,
                    Err(error) if attempt < 3 && transient(&error) => {
                        eprintln!(
                            "Metal interactivity during split block; restarting layer (retry {}/3): {error:#}",
                            attempt + 1
                        );
                        remaining = 8;
                        std::thread::sleep(std::time::Duration::from_millis(
                            [250, 1000, 2500][attempt],
                        ));
                    }
                    Err(error) => return Err(error.context("split block execution exhausted")),
                }
            }
        }
        self.split_recovery
            .store(remaining.saturating_sub(1), Ordering::Relaxed);
        b.ready = true;
        Ok(start.elapsed().as_secs_f64() * 1000.0)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(all(feature = "native-gemm-tuning", target_arch = "aarch64"))]
    #[test]
    fn cpu_half_pack_matches_gpu_conversion() -> Result<()> {
        objc::rc::autoreleasepool(|| {
            let gpu = Runtime::new()?;
            let mut input = (0..65536u32)
                .filter_map(|x| {
                    let exp = (x >> 7) & 255;
                    (exp <= 130).then_some(x as u16)
                })
                .collect::<Vec<_>>();
            input.resize(input.len().next_multiple_of(512), 0);
            let k = 512u32;
            let m = (input.len() / 512) as u32;
            let src = gpu.upload(words_as_bytes(&input))?;
            let dest = gpu.buffer(input.len() * 2)?;
            let inv = gpu.buffer(m.div_ceil(64) as usize * 4)?;
            gpu.dispatch(
                &gpu.core.half_pack,
                &[&src, &dest, &inv],
                Shape { m, n: 0, k },
                groups(m.div_ceil(64), 1),
                256,
            )?;
            let mut factors = Vec::new();
            for x in input.chunks_mut(64 * k as usize) {
                factors.push(pack_half_cpu_group(x)?);
            }
            assert_eq!(read_words(&dest), input);
            let expected =
                unsafe { std::slice::from_raw_parts(inv.contents().cast::<f32>(), factors.len()) };
            assert_eq!(expected, factors);
            Ok(())
        })
    }
    #[cfg(feature = "native-gemm-tuning")]
    #[test]
    fn group_tiles_preserve_partial_edges() -> Result<()> {
        objc::rc::autoreleasepool(|| {
            let gpu = Runtime::new()?;
            for (m, n, k) in [(1u32, 1u32, 64u32), (67, 129, 128), (129, 67, 64)] {
                let pack = |rows: u32, offset: u32| -> Result<(Buffer, Buffer)> {
                    let src = fixture(rows as usize, k as usize)
                        .into_iter()
                        .enumerate()
                        .map(|(i, x)| {
                            bf16(
                                from_bf16(x)
                                    * 2f32.powi(((i / (64 * k as usize)) as u32 + offset) as i32),
                            )
                        })
                        .collect::<Vec<_>>();
                    let src = gpu.upload(words_as_bytes(&src))?;
                    let dst = gpu.buffer((rows * k * 2) as usize)?;
                    let factors = gpu.buffer(rows.div_ceil(64) as usize * 4)?;
                    gpu.dispatch(
                        &gpu.core.half_pack,
                        &[&src, &dst, &factors],
                        Shape { m: rows, n: 0, k },
                        groups(rows.div_ceil(64), 1),
                        256,
                    )?;
                    Ok((dst, factors))
                };
                let (a, sa) = pack(m, 0)?;
                let (b, sb) = pack(n, 1)?;
                let expected = gpu.buffer((m * n * 2) as usize)?;
                let output = gpu.buffer((m * n * 2) as usize)?;
                for (i, &(bm, bn, threads, name)) in GROUP_TILES.iter().enumerate() {
                    let dst = if i == 0 { &expected } else { &output };
                    gpu.dispatch(
                        &gpu.core.group_tiles[i],
                        &[&a, &b, dst, &sa, &sb],
                        Shape { m, n, k },
                        groups(n.div_ceil(bn), m.div_ceil(bm)),
                        threads,
                    )?;
                    if i > 0 {
                        assert_eq!(
                            read_words(&expected),
                            read_words(&output),
                            "group tile {name}, {m}x{n}x{k}"
                        );
                    }
                }
            }
            Ok(())
        })
    }
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn cpu_q4_expansion_matches_gpu() -> Result<()> {
        objc::rc::autoreleasepool(|| {
            let gpu = Runtime::new()?;
            let n = 67u32;
            let k = 128u32;
            let packed = (0..n * k / 2)
                .map(|i| ((i * 137 + 29) % 256) as u8)
                .collect::<Vec<_>>();
            let scales = (0..n * k / 64)
                .map(|i| bf16((i as f32 % 19. - 9.) * 0.0037))
                .collect::<Vec<_>>();
            let biases = (0..n * k / 64)
                .map(|i| bf16((i as f32 % 23. - 11.) * 0.0029))
                .collect::<Vec<_>>();
            let p = gpu.upload(&packed)?;
            let a = gpu.upload(words_as_bytes(&scales))?;
            let b = gpu.upload(words_as_bytes(&biases))?;
            let out = gpu.buffer((n * k * 2) as usize)?;
            gpu.dispatch(
                &gpu.expand,
                &[&p, &a, &b, &out],
                Shape { m: 1, n, k },
                linear_groups(n * k / 8),
                128,
            )?;
            let mut cpu = vec![0u16; (n * k) as usize];
            expand_q4_cpu(
                &packed,
                words_as_bytes(&scales),
                words_as_bytes(&biases),
                &mut cpu,
            )?;
            assert_eq!(read_words(&out), cpu);
            Ok(())
        })
    }
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn fused_q4_half_matches_two_pass() -> Result<()> {
        for mode in 0..7 {
            let packed = (0..1024)
                .map(|i| match mode {
                    0 => 0,
                    1 => 0xff,
                    2 => 0x77,
                    3 => 0x26,
                    _ => ((i * 137 + 29) % 256) as u8,
                })
                .collect::<Vec<_>>();
            let scales = (0..32)
                .map(|i| {
                    bf16(if mode == 5 {
                        0.
                    } else {
                        (i as f32 % 19. - 9.) * 0.0037
                    })
                })
                .collect::<Vec<_>>();
            let biases = (0..32)
                .map(|i| {
                    bf16(if mode == 6 {
                        0.
                    } else {
                        (i as f32 % 23. - 11.) * 0.0029
                    })
                })
                .collect::<Vec<_>>();
            let mut a = vec![0u16; 2048];
            let mut b = a.clone();
            expand_q4_cpu(
                &packed,
                words_as_bytes(&scales),
                words_as_bytes(&biases),
                &mut a,
            )?;
            let sa = pack_half_cpu_group(&mut a)?;
            let sb = expand_q4_half_cpu::<false>(
                &packed,
                words_as_bytes(&scales),
                words_as_bytes(&biases),
                &mut b,
                0,
            )?;
            assert_eq!(sa.to_bits(), sb.to_bits(), "mode {mode}");
            assert_eq!(a, b, "mode {mode}");
        }
        Ok(())
    }
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn direct_q4_half_tiles_preserve_every_word_and_scale() -> Result<()> {
        let k = 192usize;
        let n = 64 * k;
        let packed = (0..n / 2)
            .map(|i| ((i * 137 + 29) % 256) as u8)
            .collect::<Vec<_>>();
        let scales = (0..n / 64)
            .map(|i| bf16((i as f32 % 19. - 9.) * 0.0037))
            .collect::<Vec<_>>();
        let biases = (0..n / 64)
            .map(|i| bf16((i as f32 % 23. - 11.) * 0.0029))
            .collect::<Vec<_>>();
        let mut row = vec![0; n];
        let mut tile = vec![0; n];
        let a = expand_q4_half_cpu::<false>(
            &packed,
            words_as_bytes(&scales),
            words_as_bytes(&biases),
            &mut row,
            k,
        )?;
        let b = expand_q4_half_cpu::<true>(
            &packed,
            words_as_bytes(&scales),
            words_as_bytes(&biases),
            &mut tile,
            k,
        )?;
        assert_eq!(a.to_bits(), b.to_bits());
        for r in 0..64 {
            for c in 0..k {
                assert_eq!(row[r * k + c], tile[(c / 8) * 512 + r * 8 + c % 8]);
            }
        }
        Ok(())
    }
    #[cfg(target_arch = "aarch64")]
    #[test]
    #[ignore = "requires actual Q4 checkpoint"]
    fn tiled_q4_write_order_real() -> Result<()> {
        let cp = Checkpoint::open(std::path::Path::new(&std::env::var(
            "P_IMAGE_TEST_CHECKPOINT",
        )?))?;
        ensure!(cp.format == (Format::AffineQ4 { group: 64 }), "Q4 required");
        for (name, n, k) in PROJECTIONS {
            let key = format!("blocks.0.{name}");
            let n = n as usize;
            let k = k as usize;
            let packed = cp.view(&format!("{key}.weight"))?;
            let scales = cp.view(&format!("{key}.scales"))?;
            let biases = cp.view(&format!("{key}.biases"))?;
            let p = packed.data();
            let a = scales.data();
            let b = biases.data();
            let mut out = vec![0u16; n * k];
            let mut expected = None;
            let mut times = [Vec::new(), Vec::new()];
            for blocked in [false, true, true, false, false, true] {
                let mut factors = Vec::with_capacity(n / 64);
                let start = Instant::now();
                for (i, stripe) in out.chunks_mut(64 * k).enumerate() {
                    let off = i * 64 * k;
                    let end = off + stripe.len();
                    let (p, a, b) = (
                        &p[off / 2..end / 2],
                        &a[off / 32..end / 32],
                        &b[off / 32..end / 32],
                    );
                    factors.push(if blocked {
                        expand_q4_half_cpu_order::<true, true>(p, a, b, stripe, k)?
                    } else {
                        expand_q4_half_cpu_order::<true, false>(p, a, b, stripe, k)?
                    });
                }
                times[usize::from(blocked)].push(start.elapsed().as_secs_f64() * 1000.);
                use std::hash::{Hash, Hasher};
                let mut hash = std::collections::hash_map::DefaultHasher::new();
                out.hash(&mut hash);
                for f in factors {
                    f.to_bits().hash(&mut hash);
                }
                let h = hash.finish();
                if let Some(e) = expected {
                    assert_eq!(e, h, "{name}");
                } else {
                    expected = Some(h);
                }
            }
            println!(
                "{}",
                serde_json::json!({"projection":name,"words":n*k,"row_order_ms":times[0],"blocked_order_ms":times[1],"hash":format!("{:016x}",expected.unwrap())})
            );
        }
        Ok(())
    }

    #[cfg(all(feature = "native-gemm-tuning", target_arch = "aarch64"))]
    #[test]
    #[ignore = "requires actual Q4 checkpoint; CPU-only weight preparation comparison"]
    fn q4_cpu_pack_real() -> Result<()> {
        objc::rc::autoreleasepool(|| {
            let cp = Checkpoint::open(std::path::Path::new(&std::env::var(
                "P_IMAGE_TEST_CHECKPOINT",
            )?))?;
            ensure!(cp.format == (Format::AffineQ4 { group: 64 }), "Q4 required");
            let mut gpu = Runtime::new()?;
            let norms = [
                gpu.buffer(H as usize * 2)?,
                gpu.buffer(H as usize * 2)?,
                gpu.buffer(D as usize * 2)?,
                gpu.buffer(D as usize * 2)?,
            ];
            let weights = PROJECTIONS
                .iter()
                .map(|&(_, n, k)| gpu.buffer(n as usize * k as usize * 2))
                .collect::<Result<Vec<_>>>()?
                .try_into()
                .map_err(|_| anyhow::anyhow!("invalid weights"))?;
            let scales = gpu.allocate_half_scales()?;
            let mut times = [Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new()];
            let mut expected = None;
            use std::hash::{Hash, Hasher};
            for mode in [0usize, 1, 2, 3, 4, 4, 3, 2, 1, 0, 0, 1, 2, 3, 4] {
                gpu.q4_direct = mode.saturating_sub(1) as u8;
                let start = Instant::now();
                if mode == 0 {
                    gpu.refill_core_weights(&cp, "blocks.0", &norms, &weights, None, None)?;
                    gpu.pack_core_half(&weights, &scales)?;
                } else {
                    gpu.refill_core_weights(
                        &cp,
                        "blocks.0",
                        &norms,
                        &weights,
                        None,
                        Some(&scales),
                    )?;
                }
                times[mode].push(start.elapsed().as_secs_f64());
                let mut hash = std::collections::hash_map::DefaultHasher::new();
                for w in &weights {
                    read_words(w).hash(&mut hash);
                }
                for s in &scales {
                    read_words(s).hash(&mut hash);
                }
                let h = hash.finish();
                if let Some(expected) = expected {
                    assert_eq!(expected, h);
                } else {
                    expected = Some(h);
                }
            }
            println!(
                "{}",
                serde_json::json!({"separate_seconds":times[0],"striped_seconds":times[1],"direct_seconds":times[2],"inplace_seconds":times[3],"fused_seconds":times[4],"weight_elements":PROJECTIONS.iter().map(|&(_,n,k)|n as u64*k as u64).sum::<u64>(),"hash":format!("{:016x}",expected.unwrap())})
            );
            Ok(())
        })
    }
    #[cfg(all(feature = "native-gemm-tuning", target_arch = "aarch64"))]
    #[test]
    #[ignore = "requires full local Q4 checkpoint"]
    fn q4_cpu_stream_real() -> Result<()> {
        objc::rc::autoreleasepool(|| {
            let cp = Checkpoint::open(std::path::Path::new(&std::env::var(
                "P_IMAGE_TEST_CHECKPOINT",
            )?))?;
            ensure!(cp.format == (Format::AffineQ4 { group: 64 }), "Q4 required");
            let gpu = Runtime::new()?;
            let norms = [
                gpu.buffer(H as usize * 2)?,
                gpu.buffer(H as usize * 2)?,
                gpu.buffer(D as usize * 2)?,
                gpu.buffer(D as usize * 2)?,
            ];
            let weights = PROJECTIONS
                .iter()
                .map(|&(_, n, k)| gpu.buffer(n as usize * k as usize * 2))
                .collect::<Result<Vec<_>>>()?
                .try_into()
                .map_err(|_| anyhow::anyhow!("invalid weights"))?;
            let scales = gpu.allocate_half_scales()?;
            use std::hash::{Hash, Hasher};
            let mut hash = std::collections::hash_map::DefaultHasher::new();
            let mut times = Vec::new();
            for i in 0..cp.block_count() {
                let start = Instant::now();
                gpu.refill_core_weights(
                    &cp,
                    &format!("blocks.{i}"),
                    &norms,
                    &weights,
                    None,
                    Some(&scales),
                )?;
                times.push(start.elapsed().as_secs_f64());
                // Entire scales and a deterministic weight sample in every layer.
                for w in &weights {
                    let data = read_words(w);
                    for v in data.iter().step_by(997) {
                        v.hash(&mut hash);
                    }
                }
                for s in &scales {
                    read_words(s).hash(&mut hash);
                }
            }
            println!(
                "{}",
                serde_json::json!({"mode":gpu.q4_direct,"layers":times.len(),"prepare_seconds":times.iter().sum::<f64>(),"layer_seconds":times,"sample_hash":format!("{:016x}",hash.finish())})
            );
            Ok(())
        })
    }
    #[cfg(all(target_arch = "aarch64", not(feature = "native-gemm-tuning")))]
    #[test]
    fn fragment_stripes_cover_partial_final_workgroups() -> Result<()> {
        objc::rc::autoreleasepool(|| {
            let gpu = Runtime::new()?;
            let opts = CompileOptions::new();
            opts.set_language_version(MTLLanguageVersion::V3_1);
            opts.set_fast_math_enabled(false);
            let lib = gpu
                .device
                .new_library_with_source(
                    concat!(
                        "#define NATIVE_GEMM_TUNING 1\n",
                        include_str!("projection.metal")
                    ),
                    &opts,
                )
                .map_err(anyhow::Error::msg)?;
            let candidates = [
                ("gemm_fragment_packed", 128),
                ("gemm_fragment_packed_stripe1", 128),
                ("gemm_fragment_packed_stripe8", 128),
                ("gemm_fragment_packed_stripe16", 128),
                ("gemm_fragment_packed_wide_n_pair", 64),
                ("gemm_fragment_packed_wide_n_walk", 64),
                ("gemm_fragment_packed_wide_n_prefetch", 64),
            ]
            .into_iter()
            .map(|(name, threads)| {
                let f = lib.get_function(name, None).map_err(anyhow::Error::msg)?;
                let p = gpu
                    .device
                    .new_compute_pipeline_state_with_function(&f)
                    .map_err(anyhow::Error::msg)?;
                Ok((name, p, threads))
            })
            .collect::<Result<Vec<_>>>()?;
            let s = Shape {
                m: 1025,
                n: 192,
                k: 128,
            };
            let x = gpu.upload(words_as_bytes(&fixture(s.m as usize, s.k as usize)))?;
            let w = gpu.upload(words_as_bytes(&fixture(s.n as usize, s.k as usize)))?;
            let a = gpu.buffer((s.m.div_ceil(64) * 64 * s.k * 2) as usize)?;
            let sa = gpu.buffer((s.m.div_ceil(64) * 4) as usize)?;
            let tiled = gpu.buffer((s.n * s.k * 2) as usize)?;
            let sb = gpu.buffer((s.n.div_ceil(64) * 4) as usize)?;
            gpu.dispatch(
                &gpu.core.half_fragment_pack,
                &[&x, &a, &sa],
                Shape {
                    m: s.m,
                    n: 0,
                    k: s.k,
                },
                groups(s.m.div_ceil(64), 1),
                256,
            )?;
            gpu.dispatch(
                &gpu.core.half_tile_pack,
                &[&w, &tiled, &sb],
                Shape {
                    m: s.n,
                    n: 0,
                    k: s.k,
                },
                groups(s.n.div_ceil(64), 1),
                256,
            )?;
            let mut packed = vec![0u16; (s.n * s.k) as usize];
            fragment_weight_cpu(read_words(&tiled), &mut packed)?;
            let packed = gpu.upload(words_as_bytes(&packed))?;
            let expected = gpu.buffer((s.m * s.n * 2) as usize)?;
            let actual = gpu.buffer((s.m * s.n * 2) as usize)?;
            gpu.dispatch(
                &gpu.core.half_fragment_gemm,
                &[&a, &packed, &expected, &sa, &sb],
                s,
                groups(s.n.div_ceil(64), s.m.div_ceil(64)),
                gpu.core.fragment_threads,
            )?;
            for (name, p, threads) in candidates {
                unsafe {
                    std::ptr::write_bytes(
                        actual.contents().cast::<u8>(),
                        0xff,
                        actual.length() as usize,
                    );
                }
                gpu.dispatch(
                    &p,
                    &[&a, &packed, &actual, &sa, &sb],
                    s,
                    groups(s.n.div_ceil(64), s.m.div_ceil(64)),
                    threads,
                )?;
                assert_eq!(read_words(&expected), read_words(&actual), "{name}");
            }
            Ok(())
        })
    }
    #[test]
    fn half_projection_row_slices_match_original() -> Result<()> {
        objc::rc::autoreleasepool(|| {
            let mut gpu = Runtime::new()?;
            // Real 8MP token count and partial final group. Narrow synthetic
            // projection tests exact recovery arithmetic, not throughput.
            let s = Shape {
                m: 7995,
                n: 128,
                k: 128,
            };
            let x = fixture(s.m as usize, s.k as usize);
            let w = fixture(s.n as usize, s.k as usize);
            let x = gpu.upload(words_as_bytes(&x))?;
            let w = gpu.upload(words_as_bytes(&w))?;
            let a = gpu.buffer((s.m.div_ceil(64) * 64 * s.k * 2) as usize)?;
            let sa = gpu.buffer((s.m.div_ceil(64) * 4) as usize)?;
            let workspace = HalfWorkspace {
                a,
                sa,
                fragment_weight: None,
                #[cfg(feature = "native-gemm-tuning")]
                b: gpu.buffer(2)?,
                #[cfg(feature = "native-gemm-tuning")]
                sb: gpu.buffer(4)?,
            };
            let wh = gpu.buffer((s.n * s.k * 2) as usize)?;
            let sb = gpu.buffer((s.n.div_ceil(64) * 4) as usize)?;
            let full = gpu.buffer((s.m * s.n * 2) as usize)?;
            let sliced = gpu.buffer((s.m * s.n * 2) as usize)?;
            gpu.dispatch(
                &gpu.core.half_pack,
                &[&w, &wh, &sb],
                Shape {
                    m: s.n,
                    n: 0,
                    k: s.k,
                },
                groups(s.n.div_ceil(64), 1),
                256,
            )?;
            gpu.submit(|cb| {
                gpu.encode_half_projection_slice(
                    cb,
                    (&x, &wh, &full),
                    (&workspace, &sb),
                    s,
                    0,
                    false,
                )
            })?;
            let tw = gpu.buffer((s.n * s.k * 2) as usize)?;
            let ts = gpu.buffer((s.n.div_ceil(64) * 4) as usize)?;
            gpu.dispatch(
                &gpu.core.half_tile_pack,
                &[&w, &tw, &ts],
                Shape {
                    m: s.n,
                    n: 0,
                    k: s.k,
                },
                groups(s.n.div_ceil(64), 1),
                256,
            )?;
            assert_eq!(read_words(&sb), read_words(&ts));
            let fragment = {
                let data = read_words(&tw);
                let mut words = vec![0; data.len()];
                #[cfg(target_arch = "aarch64")]
                fragment_weight_cpu(data, &mut words)?;
                gpu.upload(words_as_bytes(&words))?
            };
            for mode in [0, 4, 5] {
                gpu.q4_direct = mode;
                let tiled = mode != 0;
                let (weights, scales) = match mode {
                    5 => (&fragment, &ts),
                    4 => (&tw, &ts),
                    _ => (&wh, &sb),
                };
                for chunk in [512u32, 64] {
                    for first in (0..s.m).step_by(chunk as usize) {
                        let sub = Shape {
                            m: (s.m - first).min(chunk),
                            ..s
                        };
                        gpu.submit(|cb| {
                            gpu.encode_half_projection_slice(
                                cb,
                                (&x, weights, &sliced),
                                (&workspace, scales),
                                sub,
                                first,
                                tiled,
                            )
                        })?;
                    }
                    assert_eq!(read_words(&full), read_words(&sliced), "chunk {chunk}");
                }
            }
            Ok(())
        })
    }
    #[test]
    fn publisher_and_quantized_qkv_layouts_are_equivalent() -> Result<()> {
        objc::rc::autoreleasepool(|| {
            let gpu = Runtime::new()?;
            let (m, heads) = (3u32, 2u32);
            let interleaved = fixture(m as usize, (heads * 3 * D) as usize);
            let mut contiguous = vec![0u16; interleaved.len()];
            for t in 0..m as usize {
                for h in 0..heads as usize {
                    for qkv in 0..3 {
                        let src = ((t * heads as usize + h) * 3 + qkv) * D as usize;
                        let dst = ((t * 3 + qkv) * heads as usize + h) * D as usize;
                        contiguous[dst..dst + D as usize]
                            .copy_from_slice(&interleaved[src..src + D as usize]);
                    }
                }
            }
            let norm = gpu.upload(words_as_bytes(&vec![bf16(1.0); D as usize]))?;
            let cos = gpu.upload(words_as_bytes(&vec![bf16(0.75); (m * 96) as usize]))?;
            let sin = gpu.upload(words_as_bytes(&vec![bf16(0.5); (m * 96) as usize]))?;
            let run = |x: &[u16], stride: u32| -> Result<[Vec<u16>; 3]> {
                let input = gpu.upload(words_as_bytes(x))?;
                let q = gpu.buffer((m * heads * D * 2) as usize)?;
                let k = gpu.buffer((m * heads * D * 2) as usize)?;
                let v = gpu.buffer((m * heads * D * 2) as usize)?;
                gpu.dispatch(
                    &gpu.core.qkv,
                    &[&input, &norm, &norm, &cos, &sin, &q, &k, &v],
                    Shape {
                        m,
                        n: heads,
                        k: stride,
                    },
                    groups(m, heads),
                    32,
                )?;
                Ok([
                    read_words(&q).to_vec(),
                    read_words(&k).to_vec(),
                    read_words(&v).to_vec(),
                ])
            };
            let a = run(&interleaved, D)?;
            let b = run(&contiguous, heads * D)?;
            assert_eq!(a, b);
            for h in 0..heads as usize {
                for t in 0..m as usize {
                    let src = ((t * heads as usize + h) * 3 + 2) * D as usize;
                    let dst = (h * m as usize + t) * D as usize;
                    assert_eq!(
                        &a[2][dst..dst + D as usize],
                        &interleaved[src..src + D as usize]
                    );
                }
            }
            Ok(())
        })
    }

    #[cfg(feature = "native-gemm-tuning")]
    #[test]
    fn tiled_qk_all_bf16_patterns_match_roundtrip() -> Result<()> {
        objc::rc::autoreleasepool(|| {
            let gpu = Runtime::new()?;
            let m = 1u32;
            let heads = 512u32;
            let words = (0..=u16::MAX).collect::<Vec<_>>();
            let q = gpu.upload(words_as_bytes(&words))?;
            let k = gpu.upload(words_as_bytes(&words))?;
            let a = gpu.buffer(words.len() * 2)?;
            let b = gpu.buffer(words.len() * 2)?;
            let c = gpu.buffer(words.len() * 2)?;
            let d = gpu.buffer(words.len() * 2)?;
            let flags = gpu.buffer(heads as usize * 4)?;
            let tiles = gpu.buffer(heads as usize * 4)?;
            let sh = Shape { m, n: heads, k: D };
            gpu.dispatch(
                &gpu.core.attention_pack_checked,
                &[&q, &k, &a, &b, &flags],
                sh,
                groups(heads, 1),
                256,
            )?;
            let expected = unsafe {
                std::slice::from_raw_parts(flags.contents().cast::<u32>(), heads as usize)
            }
            .to_vec();
            gpu.dispatch(
                &gpu.core.attention_check_tiles,
                &[&q, &k, &tiles],
                sh,
                groups(1, heads),
                256,
            )?;
            gpu.dispatch(
                &gpu.core.attention_pack_tiles,
                &[&q, &k, &c, &d, &tiles, &flags],
                sh,
                groups(1, heads),
                256,
            )?;
            assert_eq!(
                unsafe {
                    std::slice::from_raw_parts(flags.contents().cast::<u32>(), heads as usize)
                },
                expected
            );
            assert_eq!(read_words(&a), read_words(&c));
            assert_eq!(read_words(&b), read_words(&d));
            Ok(())
        })
    }
    #[cfg(feature = "native-gemm-tuning")]
    #[test]
    fn tiled_qk_checks_all_tiles_before_overwriting() -> Result<()> {
        objc::rc::autoreleasepool(|| {
            let gpu = Runtime::new()?;
            for m in [129u32, 257, 513] {
                let heads = 4u32;
                let count = (m * D) as usize;
                let nt = (m * 32).div_ceil(4096);
                let mut q = (0..count * heads as usize)
                    .map(|i| bf16((i as i32 % 31 - 15) as f32 / 16.0))
                    .collect::<Vec<_>>();
                let mut k = q.iter().rev().copied().collect::<Vec<_>>();
                q[2 * count - 1] = bf16(2f32.powi(-40));
                k[3 * count - 1] = bf16(128.0);
                let qb = gpu.upload(words_as_bytes(&q))?;
                let kb = gpu.upload(words_as_bytes(&k))?;
                let a = gpu.buffer(count * heads as usize * 2)?;
                let b = gpu.buffer(count * heads as usize * 2)?;
                let flags = gpu.buffer(heads as usize * 4)?;
                let tiles = gpu.buffer((heads * nt * 4) as usize)?;
                let sh = Shape { m, n: heads, k: D };
                gpu.dispatch(
                    &gpu.core.attention_pack_checked,
                    &[&qb, &kb, &a, &b, &flags],
                    sh,
                    groups(heads, 1),
                    256,
                )?;
                let expected_a = read_words(&a).to_vec();
                let expected_b = read_words(&b).to_vec();
                let expected_flags = unsafe {
                    std::slice::from_raw_parts(flags.contents().cast::<u32>(), heads as usize)
                }
                .to_vec();
                assert_eq!(expected_flags, &[1, 0, 0, 1]);
                gpu.dispatch(
                    &gpu.core.attention_check_tiles,
                    &[&qb, &kb, &tiles],
                    sh,
                    groups(nt, heads),
                    256,
                )?;
                gpu.dispatch(
                    &gpu.core.attention_pack_tiles,
                    &[&qb, &kb, &qb, &kb, &tiles, &flags],
                    sh,
                    groups(nt, heads),
                    256,
                )?;
                assert_eq!(read_words(&qb), expected_a);
                assert_eq!(read_words(&kb), expected_b);
                assert_eq!(
                    unsafe {
                        std::slice::from_raw_parts(flags.contents().cast::<u32>(), heads as usize)
                    },
                    expected_flags
                );
            }
            Ok(())
        })
    }
    #[test]
    fn checked_qk_handles_precision_fallback_and_partial_tiles() -> Result<()> {
        objc::rc::autoreleasepool(|| {
            let gpu = Runtime::new()?;
            for m in [1u32, 17, 65, 129] {
                let count = (m * D) as usize;
                let heads = 4u32;
                let mut q = (0..count * heads as usize)
                    .map(|i| bf16((i as i32 % 31 - 15) as f32 / 16.0))
                    .collect::<Vec<_>>();
                let mut k = q.iter().rev().copied().collect::<Vec<_>>();
                q[count] = bf16(2f32.powi(-40)); // not representable in scaled half
                k[count * 2] = bf16(128.0); // exceeds scaled FP16 range
                let v = fixture((m * heads) as usize, D as usize);
                let qb = gpu.upload(words_as_bytes(&q))?;
                let kb = gpu.upload(words_as_bytes(&k))?;
                let vb = gpu.upload(words_as_bytes(&v))?;
                let a = gpu.buffer(count * heads as usize * 2)?;
                let b = gpu.buffer(count * heads as usize * 2)?;
                let flags = gpu.buffer(heads as usize * 4)?;
                let sh = Shape { m, n: 2, k: D }; // two batches, two heads each
                gpu.dispatch(
                    &gpu.core.attention_wide,
                    &[&qb, &kb, &vb, &a],
                    sh,
                    groups(m.div_ceil(64), heads),
                    256,
                )?;
                gpu.dispatch(
                    &gpu.core.attention_pack_checked,
                    &[&qb, &kb, &qb, &kb, &flags],
                    sh,
                    groups(heads, 1),
                    256,
                )?;
                let got = unsafe {
                    std::slice::from_raw_parts(flags.contents().cast::<u32>(), heads as usize)
                };
                assert_eq!(got, &[1, 0, 0, 1], "fallback at {m} tokens");
                for i in [1, 2] {
                    assert_eq!(
                        &read_words(&qb)[i * count..(i + 1) * count],
                        &q[i * count..(i + 1) * count]
                    );
                    assert_eq!(
                        &read_words(&kb)[i * count..(i + 1) * count],
                        &k[i * count..(i + 1) * count]
                    );
                }
                gpu.dispatch(
                    &gpu.core.attention_checked,
                    &[&qb, &kb, &vb, &b, &flags],
                    sh,
                    groups(m.div_ceil(64), heads),
                    256,
                )?;
                assert_eq!(read_words(&a), read_words(&b), "attention fallback at {m}");
            }
            Ok(())
        })
    }
    #[test]
    fn register_attention_preserves_partial_tiles_and_heads() -> Result<()> {
        objc::rc::autoreleasepool(|| {
            let gpu = Runtime::new()?;
            if gpu
                .core
                .attention_register8
                .max_total_threads_per_threadgroup()
                < 256
            {
                return Ok(());
            }
            for m in [1u32, 15, 16, 17, 31, 32, 33, 63, 64, 65, 129] {
                let heads = 2;
                let batches = 2;
                let count = (m * heads * batches * D) as usize;
                let q = fixture((m * heads * batches) as usize, D as usize);
                let k = q.iter().rev().copied().collect::<Vec<_>>();
                let v = q
                    .iter()
                    .enumerate()
                    .map(|(i, &v)| bf16(from_bf16(v) * 0.5 + (i % 13) as f32 * 0.03125))
                    .collect::<Vec<_>>();
                let qb = gpu.upload(words_as_bytes(&q))?;
                let kb = gpu.upload(words_as_bytes(&k))?;
                let vb = gpu.upload(words_as_bytes(&v))?;
                let a = gpu.buffer(count * 2)?;
                let b = gpu.buffer(count * 2)?;
                let shape = Shape { m, n: heads, k: D };
                gpu.dispatch(
                    &gpu.core.attention_shared4,
                    &[&qb, &kb, &vb, &a],
                    shape,
                    groups(m.div_ceil(32), heads * batches),
                    128,
                )?;
                gpu.dispatch(
                    &gpu.core.attention_register8,
                    &[&qb, &kb, &vb, &b],
                    shape,
                    groups(m.div_ceil(64), heads * batches),
                    256,
                )?;
                assert_eq!(
                    read_words(&a),
                    read_words(&b),
                    "register attention mismatch at {m} tokens"
                );
                if gpu
                    .core
                    .attention_float_stage
                    .max_total_threads_per_threadgroup()
                    >= 256
                {
                    gpu.dispatch(
                        &gpu.core.attention_float_stage,
                        &[&qb, &kb, &vb, &b],
                        shape,
                        groups(m.div_ceil(64), heads * batches),
                        256,
                    )?;
                    assert_eq!(
                        read_words(&a),
                        read_words(&b),
                        "float-stage attention mismatch at {m} tokens"
                    );
                }
                if gpu.core.attention_wide.max_total_threads_per_threadgroup() >= 256 {
                    gpu.dispatch(
                        &gpu.core.attention_wide,
                        &[&qb, &kb, &vb, &b],
                        shape,
                        groups(m.div_ceil(64), heads * batches),
                        256,
                    )?;
                    assert_eq!(
                        read_words(&a),
                        read_words(&b),
                        "wide attention mismatch at {m} tokens"
                    );
                }
            }
            Ok(())
        })
    }

    #[test]
    fn lane_attention_preserves_padded_keys_and_batches() -> Result<()> {
        objc::rc::autoreleasepool(|| {
            let gpu = Runtime::new()?;
            let opts = CompileOptions::new();
            opts.set_language_version(MTLLanguageVersion::V3_1);
            opts.set_fast_math_enabled(false);
            let lib = gpu
                .device
                .new_library_with_source(
                    concat!(
                        "#define NATIVE_GEMM_TUNING 1\n",
                        include_str!("projection.metal"),
                        "\n",
                        include_str!("block.metal")
                    ),
                    &opts,
                )
                .map_err(anyhow::Error::msg)?;
            let p = |name: &str| -> Result<ComputePipelineState> {
                let f = lib.get_function(name, None).map_err(anyhow::Error::msg)?;
                gpu.device
                    .new_compute_pipeline_state_with_function(&f)
                    .map_err(anyhow::Error::msg)
            };
            let pack = p("attention_pack_lane")?;
            let trials: [(ComputePipelineState, u32, u32, bool); 8] = [
                (p("attention_lane8")?, 8, 64, false),
                (p("attention_lane4")?, 4, 32, false),
                (p("attention_global_lane8")?, 8, 64, true),
                (p("attention_global_lane4")?, 4, 32, true),
                (p("attention_direct_lane8")?, 8, 64, true),
                (p("attention_direct_lane4")?, 4, 32, true),
                (p("attention_query_pair4")?, 4, 64, false),
                (p("attention_query_pair8")?, 8, 128, false),
            ];
            for m in [1u32, 15, 16, 17, 31, 33, 65, 129] {
                let heads = 2;
                let batches = 2;
                let n = heads * batches;
                let q = fixture((m * n) as usize, D as usize);
                let k = q.iter().rev().copied().collect::<Vec<_>>();
                let v = q
                    .iter()
                    .enumerate()
                    .map(|(i, &v)| bf16(from_bf16(v) * 0.5 + (i % 13) as f32 * 0.03125))
                    .collect::<Vec<_>>();
                let qb = gpu.upload(words_as_bytes(&q))?;
                let kb = gpu.upload(words_as_bytes(&k))?;
                let vb = gpu.upload(words_as_bytes(&v))?;
                let a = gpu.buffer((m * n * D * 2) as usize)?;
                let b = gpu.buffer((m * n * D * 2) as usize)?;
                let bytes = u64::from(m.div_ceil(16) * 16 * n * D * 2);
                let scratch = gpu.buffer((bytes * 2) as usize)?;
                let shape = Shape { m, n: heads, k: D };
                gpu.dispatch(
                    &gpu.core.attention_float_stage,
                    &[&qb, &kb, &vb, &a],
                    shape,
                    groups(m.div_ceil(64), n),
                    256,
                )?;
                gpu.submit(|cb| {
                    Runtime::encode_offsets(
                        cb,
                        &pack,
                        (&[&kb, &vb, &scratch, &scratch], &[0, 0, 0, bytes]),
                        shape,
                        groups((m.div_ceil(16) * 16 * 64).div_ceil(256), n),
                        256,
                    )
                })?;
                for (p, g, queries, global) in &trials {
                    if *global {
                        gpu.submit(|cb| {
                            Runtime::encode_offsets(
                                cb,
                                p,
                                (&[&qb, &scratch, &scratch, &b], &[0, 0, bytes, 0]),
                                shape,
                                groups(m.div_ceil(*queries), n),
                                u64::from(g * 32),
                            )
                        })?;
                    } else {
                        gpu.dispatch(
                            p,
                            &[&qb, &kb, &vb, &b],
                            shape,
                            groups(m.div_ceil(*queries), n),
                            u64::from(g * 32),
                        )?;
                    }
                    assert_eq!(
                        read_words(&a),
                        read_words(&b),
                        "lane attention mismatch {m}, {g}, {queries}, {global}"
                    );
                }
            }
            Ok(())
        })
    }

    #[test]
    fn online_attention_partial_tiles() -> Result<()> {
        objc::rc::autoreleasepool(|| {
            let gpu = Runtime::new()?;
            let m = 37u32;
            let q = fixture(m as usize, D as usize);
            let k = fixture(m as usize, D as usize)
                .into_iter()
                .rev()
                .collect::<Vec<_>>();
            let v = fixture(m as usize, D as usize)
                .into_iter()
                .map(|x| bf16(from_bf16(x) * 0.5))
                .collect::<Vec<_>>();
            let qb = gpu.upload(words_as_bytes(&q))?;
            let kb = gpu.upload(words_as_bytes(&k))?;
            let vb = gpu.upload(words_as_bytes(&v))?;
            let y = gpu.buffer((m * D * 2) as usize)?;
            gpu.dispatch(
                &gpu.core.attention,
                &[&qb, &kb, &vb, &y],
                Shape { m, n: 1, k: D },
                groups(m.div_ceil(8), 1),
                32,
            )?;
            let direct = read_words(&y).to_vec();
            gpu.dispatch(
                &gpu.core.attention_shared4,
                &[&qb, &kb, &vb, &y],
                Shape { m, n: 1, k: D },
                groups(m.div_ceil(32), 1),
                128,
            )?;
            // The two stable online algorithms use different key-tile
            // sizes and reduction orders, so bit equality is not required.
            // Both must meet the same independent FP64 accuracy criterion.
            let actual = read_words(&y);
            let mut max_err = 0f32;
            for r in 0..m as usize {
                let mut p = Vec::new();
                for c in 0..m as usize {
                    let dot = (0..D as usize)
                        .map(|d| {
                            f64::from(from_bf16(q[r * D as usize + d]))
                                * f64::from(from_bf16(k[c * D as usize + d]))
                        })
                        .sum::<f64>();
                    p.push((dot / (D as f64).sqrt()).exp());
                }
                let sum = p.iter().sum::<f64>();
                for d in 0..D as usize {
                    let expected = p
                        .iter()
                        .enumerate()
                        .map(|(c, w)| w * f64::from(from_bf16(v[c * D as usize + d])))
                        .sum::<f64>()
                        / sum;
                    let error = (from_bf16(actual[r * D as usize + d]) - expected as f32).abs();
                    max_err = max_err.max(error);
                    assert!(error < 0.001, "attention error {error} at {r},{d}");
                    let direct_error =
                        (from_bf16(direct[r * D as usize + d]) - expected as f32).abs();
                    assert!(
                        direct_error < 0.001,
                        "direct attention error {direct_error} at {r},{d}"
                    );
                }
            }
            eprintln!("attention max abs vs FP64: {max_err}");
            Ok(())
        })
    }
}
