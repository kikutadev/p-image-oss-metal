//! Independent text-to-image denoiser with prepared refined text and noise.
//! FP32 scheduler and heads, BF16 core, no MLX calls.
use super::*;
use safetensors::tensor::{Dtype as ST, TensorView};
const H: usize = 5376;
pub const SIGMAS: [f64; 9] = [
    1., 0.984753, 0.967905, 0.951688, 0.925372, 0.881923, 0.810083, 0.528718, 0.,
];

pub(super) struct Pipelines {
    patch: ComputePipelineState,
    norm: ComputePipelineState,
    euler: ComputePipelineState,
    apply_delta: ComputePipelineState,
}
impl Pipelines {
    pub(super) fn new(p: &impl Fn(&str) -> Result<ComputePipelineState>) -> Result<Self> {
        Ok(Self {
            patch: p("patch_input")?,
            norm: p("final_norm")?,
            euler: p("patch_output_euler")?,
            apply_delta: p("apply_middle_delta")?,
        })
    }
}
pub struct DenoiseInput<'a> {
    pub text: &'a [u16],  // refined [text_tokens,5376] BF16
    pub video: &'a [f32], // initial patchified [image_tokens,96]
    pub audio: &'a [f32], // initial [4,32]
    pub height: u32,      // latent grid, not pixels
    pub width: u32,
    /// Number of immutable expanded DiT blocks to keep across steps.
    pub resident_blocks: usize,
    /// Strictly descending noise levels, terminal zero. Inputs already contain noise at the first level.
    pub sigmas: &'a [f64],
}
pub struct DenoiseResult {
    pub video: Vec<f32>,
    pub audio: Vec<f32>,
    pub steps_seconds: Vec<f64>,
    pub prepare_seconds: f64,
    pub resident_blocks: usize,
    pub q4_prefetch: bool,
    pub q4_cpu_mode: Option<u8>,
    pub evaluated_layers: usize,
    pub residual_reuse_step: Option<usize>,
    pub residual_reuse_requested: Option<usize>,
    pub residual_head_relative_l2: Option<f64>,
}
// Request-local cache. No reuse across prompts, requests or seeds.
struct MiddleCache {
    snapshots: Option<[Buffer; 2]>,
    reuse_step: usize, // zero-based
    head_relative_l2: Option<f64>,
    max_head_relative_l2: Option<f64>,
    reused: bool,
}
fn head_distance(reference: &[u16], current: &[u16]) -> Result<f64> {
    ensure!(reference.len() == current.len(), "head shape changed");
    let (mut norm, mut err) = (0f64, 0f64);
    for (&a, &b) in reference.iter().zip(current).step_by(97) {
        let a = from_bf16(a) as f64;
        let b = from_bf16(b) as f64;
        norm += a * a;
        err += (a - b) * (a - b);
    }
    ensure!(
        norm.is_finite() && err.is_finite() && norm > 0.,
        "invalid cached head"
    );
    Ok((err / norm).sqrt())
}
/// Mix a clean patchified latent with fresh seed noise, following the
/// reference FP32 rounding order. Return the first remaining scheduler step.
pub fn prepare_refinement(video: &mut [f32], clean: &[f32], steps: usize) -> Result<usize> {
    ensure!((1..=7).contains(&steps), "refinement requires 1..=7 steps");
    let first = 8 - steps;
    mix_refinement(video, clean, SIGMAS[first])?;
    Ok(first)
}

/// Validate a schedule before allocating or submitting GPU work.
pub fn validate_sigmas(sigmas: &[f64]) -> Result<()> {
    ensure!(
        (2..=9).contains(&sigmas.len())
            && sigmas.last() == Some(&0.)
            && sigmas[..sigmas.len() - 1]
                .iter()
                .all(|x| x.is_finite() && *x > 0. && *x <= 1.)
            && sigmas.windows(2).all(|w| (w[0] as f32) > (w[1] as f32))
            && sigmas[sigmas.len() - 2] as f32 > 0.,
        "expected 1..=8 descending noise levels in (0,1], followed by zero"
    );
    Ok(())
}
pub fn mix_refinement(video: &mut [f32], clean: &[f32], sigma: f64) -> Result<()> {
    ensure!(
        sigma.is_finite() && sigma > 0. && sigma < 1. && (sigma as f32) > 0. && (sigma as f32) < 1.,
        "refinement sigma must be in (0,1)"
    );
    ensure!(
        !video.is_empty()
            && video.len() == clean.len()
            && video.iter().chain(clean).all(|x| x.is_finite()),
        "invalid refinement input"
    );
    let t = (1. - sigma) as f32;
    for (noise, clean) in video.iter_mut().zip(clean) {
        *noise = *clean * t + *noise * (1. - t);
    }
    ensure!(
        video.iter().all(|x| x.is_finite()),
        "nonfinite refinement input"
    );
    Ok(())
}

fn floats(view: TensorView<'_>, shape: &[usize]) -> Result<Vec<f32>> {
    ensure!(
        view.dtype() == ST::F32 && view.shape() == shape,
        "unexpected FP32 tensor"
    );
    Ok(view
        .data()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect())
}
fn fbytes(x: &[f32]) -> &[u8] {
    // F32 is padding-free, little-endian on the target host.
    unsafe { std::slice::from_raw_parts(x.as_ptr().cast(), x.len() * 4) }
}
fn read_floats(b: &BufferRef) -> Vec<f32> {
    // Called only after GPU command completion and before releasing buffer.
    unsafe { std::slice::from_raw_parts(b.contents().cast::<f32>(), b.length() as usize / 4) }
        .to_vec()
}
fn groups(x: u32) -> MTLSize {
    MTLSize {
        width: u64::from(x),
        height: 1,
        depth: 1,
    }
}
fn time_embedding(cp: &Checkpoint, sigmas: &[f64]) -> Result<Vec<[f32; 16]>> {
    let table = floats(cp.view("adaln_t_table")?, &[4097, 16])?;
    Ok(sigmas[..sigmas.len() - 1]
        .iter()
        .map(|&sigma| {
            let p = (1. - sigma) as f32 * 4096.;
            let i = (p.floor() as usize).min(4095);
            let f = p - i as f32;
            std::array::from_fn(|j| table[i * 16 + j] * (1. - f) + table[(i + 1) * 16 + j] * f)
        })
        .collect())
}
fn timestep_project(cp: &Checkpoint, stem: &str, n: usize, temb: &[f32; 16]) -> Result<Vec<f32>> {
    let w = cp.view(&format!("{stem}.weight"))?;
    let b = floats(cp.view(&format!("{stem}.bias"))?, &[n])?;
    let w = floats(w, &[n, 16])?;
    Ok(w.as_chunks::<16>()
        .0
        .iter()
        .zip(b)
        .map(|(r, b)| {
            // FP32 dot product with explicit multiply-add, bias last.
            r.iter()
                .zip(temb)
                .fold(0.0f32, |a, (&x, &y)| x.mul_add(y, a))
                + b
        })
        .collect())
}
fn modulation(cp: &Checkpoint, i: usize, t: &[f32; 16]) -> Result<[Vec<u16>; 6]> {
    let m = timestep_project(cp, &format!("blocks.{i}.adaln_proj.linear"), 18 * H, t)?;
    Ok(std::array::from_fn(|j| {
        (0..3)
            .flat_map(|r| {
                m[(r * 6 + j) * H..(r * 6 + j + 1) * H]
                    .iter()
                    .map(|&v| bf16(v))
            })
            .collect()
    }))
}
fn rotary(text: usize, h: u32, w: u32) -> (Vec<u32>, Vec<u16>, Vec<u16>) {
    let area = f64::from(h * w).sqrt();
    let axis = |n: u32| {
        let ratio = f64::from(n) / area;
        let left = (1. - ratio) / 2.;
        let step = ((left + ratio) - left) / f64::from(n / 2);
        (0..n / 2)
            .map(|i| ((left + f64::from(i) * step) * 32.) as f32)
            .collect::<Vec<_>>()
    };
    let xs = axis(w);
    let ys = axis(h);
    let mut pos = (0..text).map(|i| [i as f32, 0., 0.]).collect::<Vec<_>>();
    let mut rows = vec![1; text];
    for x in [xs[0], xs[xs.len() - 1]] {
        for i in 0..2 {
            pos.push([(text + i) as f32, 0., x]);
            rows.push(2);
        }
    }
    for y in ys {
        for &x in &xs {
            pos.push([text as f32, y, x]);
            rows.push(0);
        }
    }
    // Fixed publisher frequencies, shared with the existing oracle.
    let f = [
        0x3f800000, 0x3f0ff59a, 0x3ea1e89c, 0x3e361887, 0x3dcccccd, 0x3d6655c2, 0x3d0186e3,
        0x3c91ad39, 0x3c23d70a, 0x3bb8449c, 0x3b4f3e38, 0x3ae91528, 0x3a83126f, 0x3a136a17,
        0x39a5cb60, 0x393a7753,
    ]
    .map(f32::from_bits);
    let mut cos = Vec::with_capacity(pos.len() * 96);
    let mut sin = Vec::with_capacity(pos.len() * 96);
    for p in pos {
        for _ in 0..2 {
            for a in p {
                for v in f {
                    let t = a * v;
                    cos.push(bf16(t.cos()));
                    sin.push(bf16(t.sin()));
                }
            }
        }
    }
    (rows, cos, sin)
}
struct Head {
    w: Buffer,
    b: Buffer,
}
impl Runtime {
    fn head(&self, cp: &Checkpoint, name: &str, n: usize, k: usize) -> Result<Head> {
        let w = cp.view(&format!("{name}.weight"))?;
        let b = cp.view(&format!("{name}.bias"))?;
        ensure!(
            w.dtype() == ST::F32 && w.shape() == [n, k] && b.dtype() == ST::F32 && b.shape() == [n],
            "unexpected head {name}"
        );
        Ok(Head {
            w: self.upload(w.data())?,
            b: self.upload(b.data())?,
        })
    }
    #[allow(clippy::too_many_arguments)]
    fn run_denoise_layers(
        &self,
        cp: &Checkpoint,
        b: &mut block::CoreBlock,
        resident: &[block::SpareCoreWeights],
        streaming: &mut Option<block::SpareCoreWeights>,
        spare: &mut Option<block::SpareCoreWeights>,
        packed: &mut Option<block::PackedCoreWeights>,
        temb: &[f32; 16],
        layers: usize,
    ) -> Result<()> {
        ensure!(
            layers > resident.len() && layers <= cp.block_count(),
            "invalid core layer range"
        );
        let progress = |i: usize| {
            if (i + 1).is_multiple_of(5) || i + 1 == layers {
                eprintln!("DiT layer {}/{}", i + 1, layers);
            }
        };
        let first_streamed = resident.len();
        if !resident.is_empty() {
            for (i, entry) in resident.iter().enumerate() {
                if i > 0 {
                    let tables = modulation(cp, i, temb)?;
                    self.select_cached_core(
                        b,
                        entry,
                        std::array::from_fn(|j| tables[j].as_slice()),
                    )?;
                }
                self.run_core_block(b)?;
                progress(i);
            }
            self.restore_streaming_weights(
                b,
                streaming.as_ref().context("missing stream weights")?,
            );
            let tables = modulation(cp, first_streamed, temb)?;
            self.advance_core_block(
                cp,
                first_streamed,
                b,
                std::array::from_fn(|j| tables[j].as_slice()),
            )?;
        }
        if let Some(spare) = spare.as_mut() {
            for i in first_streamed..layers - 1 {
                self.run_bf16_prefetch_next(cp, b, spare, i + 1, || modulation(cp, i + 1, temb))?;
                progress(i);
            }
            self.run_core_block(b)?;
            progress(layers - 1);
        } else if let Some(packed) = packed.as_mut() {
            for i in first_streamed..layers - 1 {
                self.run_q4_prefetch_next(cp, b, packed, i + 1, || modulation(cp, i + 1, temb))?;
                progress(i);
            }
            self.run_core_block(b)?;
            progress(layers - 1);
        } else {
            for i in first_streamed..layers {
                if i > first_streamed {
                    let tables = modulation(cp, i, temb)?;
                    self.advance_core_block(
                        cp,
                        i,
                        b,
                        std::array::from_fn(|j| tables[j].as_slice()),
                    )?;
                }
                self.run_core_block(b)?;
                progress(i);
            }
        }
        if !resident.is_empty() {
            // Prefetch may swap the streaming weight/norm buffers.
            *streaming = Some(self.retain_streaming_weights(b));
        }
        Ok(())
    }

    // Only the selected source and target steps use this scheduler.
    // Each prefetch advances both the activation and weight ownership.
    // During reuse the next loaded weight is block 46, never block 4.
    fn run_residual_step(
        &self,
        cp: &Checkpoint,
        b: &mut block::CoreBlock,
        spare: &mut block::SpareCoreWeights,
        temb: &[f32; 16],
        cache: &mut MiddleCache,
        reuse: bool,
    ) -> Result<bool> {
        let n = u32::try_from(b.x.length() / 2)?;
        let [head, tail] = cache
            .snapshots
            .as_ref()
            .context("missing residual snapshots")?;
        let guarded = reuse && cache.max_head_relative_l2.is_some();
        for i in 0..4 {
            if guarded && i == 3 {
                self.run_core_block(b)?;
                break;
            }
            let next = if reuse && i == 3 { 46 } else { i + 1 };
            self.run_bf16_prefetch_next(cp, b, spare, next, || modulation(cp, next, temb))?;
        }
        let mut use_cache = reuse;
        if reuse {
            let current = if guarded { &b.output } else { &b.x };
            let distance = head_distance(read_words(head), read_words(current))?;
            cache.head_relative_l2 = Some(distance);
            if let Some(max) = cache.max_head_relative_l2 {
                use_cache = distance <= max;
                let next = if use_cache { 46 } else { 4 };
                let tables = modulation(cp, next, temb)?;
                self.advance_core_block(
                    cp,
                    next,
                    b,
                    std::array::from_fn(|i| tables[i].as_slice()),
                )?;
            }
        }
        let sh = Shape { m: n, n: 0, k: 0 };
        if use_cache {
            self.dispatch(
                &self.denoiser.apply_delta,
                &[&b.x, head, tail],
                sh,
                groups(n.div_ceil(128)),
                128,
            )?;
        } else {
            // GPU work completed by prefetch; destination is exclusive.
            if !reuse {
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        b.x.contents().cast::<u8>(),
                        head.contents().cast::<u8>(),
                        b.x.length() as usize,
                    );
                }
            }
            for i in 4..46 {
                self.run_bf16_prefetch_next(cp, b, spare, i + 1, || modulation(cp, i + 1, temb))?;
            }
            if !reuse {
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        b.x.contents().cast::<u8>(),
                        tail.contents().cast::<u8>(),
                        b.x.length() as usize,
                    );
                }
            }
        }
        for i in 46..49 {
            self.run_bf16_prefetch_next(cp, b, spare, i + 1, || modulation(cp, i + 1, temb))?;
        }
        self.run_core_block(b)?;
        Ok(use_cache)
    }

    pub fn denoise_text(
        &self,
        cp: &Checkpoint,
        input: DenoiseInput<'_>,
        mut on_step: impl FnMut(usize, f64),
    ) -> Result<DenoiseResult> {
        ensure!(
            cp.block_count() == 50
                && matches!(
                    cp.format,
                    Format::AffineQ4 { group: 64 } | Format::PublisherBf16
                ),
            "expected G64 Q4 or original BF16 core"
        );
        validate_sigmas(input.sigmas)?;
        let (h, w) = (input.height, input.width);
        ensure!(
            (2..=512).contains(&h) && (2..=512).contains(&w) && h % 2 == 0 && w % 2 == 0,
            "invalid latent grid"
        );
        #[cfg(not(feature = "native-gemm-tuning"))]
        ensure!(
            self.half_variant.is_none()
                || cp.format == Format::PublisherBf16
                || (self.q4_cpu && cp.format == (Format::AffineQ4 { group: 64 })),
            "cpu8 requires BF16 or CPU-prepared G64 Q4 checkpoint"
        );
        let nt = input.text.len() / H;
        let nv = (h * w / 4) as usize;
        ensure!(
            nt > 0
                && input.text.len() == nt * H
                && input.video.len() == nv * 96
                && input.audio.len() == 128,
            "invalid prepared input shapes"
        );
        let tokens = u32::try_from(nt + 4 + nv)?;
        ensure!(tokens <= 16640, "too many tokens");
        ensure!(
            input.video.iter().chain(input.audio).all(|v| v.is_finite()),
            "nonfinite noise"
        );
        // Bound this opt-in cache to 16 blocks (~11.5 GiB) on the current
        // 32 GiB target. Cache capacity is not a process footprint claim.
        ensure!(input.resident_blocks <= 16, "resident blocks must be 0..16");
        let start = Instant::now();
        let (rows, cos, sin) = rotary(nt, h, w);
        let temb = time_embedding(cp, input.sigmas)?;
        let mods = modulation(cp, 0, &temb[0])?;
        let empty = vec![0u16; tokens as usize * H];
        let mut b = self.core_block_render(
            cp,
            BlockInput {
                tokens,
                x: &empty,
                rows: &rows,
                cos: &cos,
                sin: &sin,
                modulation: std::array::from_fn(|i| mods[i].as_slice()),
            },
        )?;
        drop(empty);
        let vp = self.head(cp, "video_patch_proj", H, 96)?;
        let ap = self.head(cp, "audio_patch_proj", H, 32)?;
        let vo = self.head(cp, "final_layer.video_out", 96, H)?;
        let ao = self.head(cp, "final_layer.audio_out", 32, H)?;
        let norm = cp.view("final_layer.norm.weight")?;
        ensure!(
            norm.dtype() == ST::BF16 && norm.shape() == [H],
            "invalid final norm"
        );
        let norm = self.upload(norm.data())?;
        let final_hidden = self.buffer((nv + 4) * H * 4)?;
        let video = self.upload(fbytes(input.video))?;
        let audio = self.upload(fbytes(input.audio))?;
        // BF16 reads directly into a spare dense set; optional Q4 prefetch
        // reads into separate packed staging, then expands on the GPU.
        let mut spare = if b.uses_cpu_weights() {
            Some(self.spare_bf16_weights(&b)?)
        } else {
            None
        };
        let use_q4_prefetch =
            if !b.uses_cpu_weights() && cp.format == (Format::AffineQ4 { group: 64 }) {
                match std::env::var("P_IMAGE_Q4_PREFETCH") {
                    Ok(v) if v == "1" => true,
                    Ok(v) if v == "0" => false,
                    Ok(_) => anyhow::bail!("P_IMAGE_Q4_PREFETCH must be 0 or 1"),
                    Err(std::env::VarError::NotPresent) => {
                        self.device_name() == "Apple M1 Max" && tokens >= 2048
                    }
                    Err(e) => return Err(e.into()),
                }
            } else {
                false
            };
        let mut packed = if use_q4_prefetch {
            Some(self.packed_core_weights(&b)?)
        } else {
            None
        };
        let resident = self.cache_core_weights(cp, &b, input.resident_blocks)?;
        let mut streaming = (!resident.is_empty()).then(|| self.retain_streaming_weights(&b));
        let mut cache = match std::env::var("P_IMAGE_RESIDUAL_REUSE_STEP") {
            Err(std::env::VarError::NotPresent) => None,
            Ok(v) => {
                let step = v.parse::<usize>()?;
                ensure!(
                    (2..input.sigmas.len() - 1).contains(&step),
                    "reuse requires an interior 1-based step"
                );
                ensure!(
                    cp.format == Format::PublisherBf16
                        && input.resident_blocks == 0
                        && spare.is_some(),
                    "residual reuse requires streamed BF16 and no resident cache"
                );
                let max_head_relative_l2 = match std::env::var("P_IMAGE_RESIDUAL_REUSE_MAX_REL_L2")
                {
                    Ok(v) => {
                        let value = v.parse::<f64>()?;
                        ensure!(
                            value.is_finite() && value >= 0.,
                            "invalid residual reuse threshold"
                        );
                        Some(value)
                    }
                    Err(std::env::VarError::NotPresent) => None,
                    Err(e) => return Err(e.into()),
                };
                Some(MiddleCache {
                    snapshots: Some([
                        self.buffer(tokens as usize * H * 2)?,
                        self.buffer(tokens as usize * H * 2)?,
                    ]),
                    reuse_step: step - 1,
                    head_relative_l2: None,
                    max_head_relative_l2,
                    reused: false,
                })
            }
            Err(e) => return Err(e.into()),
        };
        let mut evaluated_layers = 0;
        let prepare_seconds = start.elapsed().as_secs_f64();
        let mut steps_seconds = Vec::new();
        for (step, embedding) in temb.iter().enumerate() {
            let start = Instant::now();
            if step > 0 {
                let mods = modulation(cp, 0, embedding)?;
                if let Some(first) = resident.first() {
                    self.select_cached_core(
                        &mut b,
                        first,
                        std::array::from_fn(|i| mods[i].as_slice()),
                    )?;
                } else {
                    self.restart_core_block(
                        cp,
                        &mut b,
                        std::array::from_fn(|i| mods[i].as_slice()),
                    )?;
                }
            }
            // Copy immutable text once per step into the exclusively owned
            // shared input buffer, before any commands using it are submitted.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    input.text.as_ptr(),
                    b.x.contents().cast::<u16>(),
                    input.text.len(),
                );
            }
            self.submit(|cb| {
                for (sample, head, m, n, k) in [
                    (&audio, &ap, 4, 32, nt as u32),
                    (&video, &vp, nv as u32, 96, nt as u32 + 4),
                ] {
                    Self::encode(
                        cb,
                        &self.denoiser.patch,
                        &[sample, &head.w, &head.b, &b.x],
                        Shape { m, n, k },
                        groups((m * H as u32).div_ceil(4)),
                        128,
                    );
                }
            })?;
            if let Some(c) = cache
                .as_mut()
                .filter(|c| step == c.reuse_step || step + 1 == c.reuse_step)
            {
                let reuse = step == c.reuse_step;
                let used = self.run_residual_step(
                    cp,
                    &mut b,
                    spare.as_mut().context("missing BF16 spare")?,
                    embedding,
                    c,
                    reuse,
                )?;
                evaluated_layers += if used { 8 } else { 50 };
                if reuse {
                    c.snapshots = None;
                    c.reused = used;
                    eprintln!(
                        "residual reuse step {}: skipped {} middle blocks, head relative L2 {:.6}",
                        step + 1,
                        if used { 42 } else { 0 },
                        c.head_relative_l2.unwrap_or_default()
                    );
                }
            } else {
                self.run_denoise_layers(
                    cp,
                    &mut b,
                    &resident,
                    &mut streaming,
                    &mut spare,
                    &mut packed,
                    embedding,
                    50,
                )?;
                evaluated_layers += 50;
            }
            let m = timestep_project(cp, "final_layer.adaln_proj.linear", 2 * H, embedding)?;
            let m = self.upload(fbytes(&m))?;
            let t = (1. - input.sigmas[step]) as f32;
            let ratio = input.sigmas[step + 1] as f32 / input.sigmas[step] as f32;
            let factors = self.upload(fbytes(&[1. - t, ratio]))?;
            self.submit(|cb| {
                Self::encode(
                    cb,
                    &self.denoiser.norm,
                    &[&b.output, &norm, &m, &final_hidden],
                    Shape {
                        m: (nv + 4) as u32,
                        n: H as u32,
                        k: nt as u32,
                    },
                    groups((nv + 4) as u32),
                    128,
                );
                for (sample, head, m, n, k) in
                    [(&audio, &ao, 4, 32, 0), (&video, &vo, nv as u32, 96, 4)]
                {
                    Self::encode(
                        cb,
                        &self.denoiser.euler,
                        &[&final_hidden, &head.w, &head.b, &factors, sample],
                        Shape { m, n, k },
                        groups((m * n).div_ceil(4)),
                        128,
                    );
                }
            })?;
            let seconds = start.elapsed().as_secs_f64();
            steps_seconds.push(seconds);
            on_step(step + 1, seconds);
        }
        let video = read_floats(&video);
        let audio = read_floats(&audio);
        ensure!(
            video.iter().chain(&audio).all(|x| x.is_finite()),
            "nonfinite denoise result"
        );
        Ok(DenoiseResult {
            video,
            audio,
            steps_seconds,
            prepare_seconds,
            resident_blocks: input.resident_blocks,
            q4_prefetch: packed.is_some(),
            evaluated_layers,
            residual_reuse_step: cache
                .as_ref()
                .filter(|c| c.reused)
                .map(|c| c.reuse_step + 1),
            residual_reuse_requested: cache.as_ref().map(|c| c.reuse_step + 1),
            residual_head_relative_l2: cache.as_ref().and_then(|c| c.head_relative_l2),
            q4_cpu_mode: (cp.format == (Format::AffineQ4 { group: 64 }) && b.uses_cpu_weights())
                .then_some(self.q4_direct),
        })
    }
}

#[cfg(test)]
mod tests;
