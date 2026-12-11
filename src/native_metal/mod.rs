//! Independent Metal execution path. No MLX arrays, scheduler or allocator.
use crate::checkpoint::{Checkpoint, Format};
use anyhow::{Context, Result, ensure};
mod api;
use api::{
    Buffer, CommandBuffer, CommandQueue, CompileOptions, ComputePipelineState, Device,
    MTLCommandBufferStatus, MTLLanguageVersion, MTLSize,
};
use std::time::Instant;

// The same compile-time shader assembly is used in runtime and research.
// Order matters: later kernels depend on earlier declarations.
macro_rules! shader_parts {
    ($($file:literal),+ $(,)?) => {
        concat!($(include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/src/native_metal/shaders/", $file))),+)
    };
}

macro_rules! projection_source {
    () => {
        shader_parts!(
            "common.metal",
            "q4_expand.metal",
            "q4_research.metal",
            "gemm.metal",
            "gemm_entries.metal",
            "half_preparation.metal",
            "fragment_gate.metal",
            "fragment_research.metal",
            "gemm_research.metal",
            "dense_prepared.metal",
            "swiglu.metal",
            "dense.metal",
        )
    };
}

macro_rules! block_source {
    () => {
        shader_parts!(
            "block_norm.metal",
            "attention.metal",
            "attention_research.metal",
            "checked_attention.metal",
            "checked_research.metal",
            "condition_project.metal",
        )
    };
}

mod block;
mod denoise;
mod noise;
mod text;
mod vae;
pub use block::{BlockInput, BlockTrace, CoreBlock};
pub use denoise::{
    DenoiseInput, DenoiseResult, DenoiseSession, MAX_RESIDENT_BLOCKS, SIGMAS, mix_refinement,
    prepare_refinement, validate_sigmas,
};
pub use vae::DecodedImage;

// A transient interactivity abort is recoverable only when the caller can
// replay from intact inputs. Other Metal errors must propagate.
fn is_interactivity_error(error: &anyhow::Error) -> bool {
    error
        .chain()
        .any(|cause| cause.to_string().contains("Impacting Interactivity"))
}
// Zero marks the final attempt; no retry follows it.
const RETRY_BACKOFF_MS: [u64; 4] = [250, 1000, 2500, 0];

#[repr(C)]
#[derive(Clone, Copy)]
struct Shape {
    m: u32,
    n: u32,
    k: u32,
}

pub const TILES: &[(u32, u32, u32, &str)] = &[
    (64, 64, 16, "gemm_64_64_16"),
    (64, 64, 32, "gemm_64_64_32"),
    (64, 32, 32, "gemm_64_32_32"),
    (32, 64, 32, "gemm_32_64_32"),
    (64, 64, 8, "gemm_64_64_8_s4"),
    #[cfg(feature = "native-gemm-tuning")]
    (64, 64, 16, "gemm_64_64_16_s4"),
    #[cfg(feature = "native-gemm-tuning")]
    (64, 64, 16, "gemm_64_64_16_s8"),
    #[cfg(feature = "native-gemm-tuning")]
    (64, 64, 16, "gemm_64_64_16_snake"),
    #[cfg(feature = "native-gemm-tuning")]
    (64, 64, 16, "gemm_64_64_16_s4_snake"),
    #[cfg(feature = "native-gemm-tuning")]
    (64, 128, 16, "gemm_64_128_16_s4"),
    #[cfg(feature = "native-gemm-tuning")]
    (128, 64, 16, "gemm_128_64_16_s4"),
    #[cfg(feature = "native-gemm-tuning")]
    (64, 64, 16, "gemm_64_64_16_contig"),
    #[cfg(feature = "native-gemm-tuning")]
    (64, 64, 16, "gemm_64_64_16_contig_s4"),
    #[cfg(feature = "native-gemm-tuning")]
    (32, 64, 16, "gemm_32_64_16_s4"),
    #[cfg(feature = "native-gemm-tuning")]
    (64, 64, 8, "gemm_64_64_8_pad4"),
    #[cfg(feature = "native-gemm-tuning")]
    (64, 64, 8, "gemm_64_64_8_pad16"),
    #[cfg(feature = "native-gemm-tuning")]
    (64, 64, 8, "gemm_64_64_8_pad32"),
    #[cfg(feature = "native-gemm-tuning")]
    (64, 64, 8, "gemm_64_64_8_float_a"),
    #[cfg(feature = "native-gemm-tuning")]
    (64, 64, 8, "gemm_64_64_8_float_b"),
    #[cfg(feature = "native-gemm-tuning")]
    (64, 64, 8, "gemm_64_64_8_float_ab"),
    #[cfg(feature = "native-gemm-tuning")]
    (64, 64, 16, "gemm_64_64_16_float_ab"),
    #[cfg(feature = "native-gemm-tuning")]
    (64, 64, 8, "gemm_half_64_64_8_s16"),
    #[cfg(feature = "native-gemm-tuning")]
    (64, 64, 16, "gemm_half_64_64_16_s16"),
    #[cfg(feature = "native-gemm-tuning")]
    (64, 64, 32, "gemm_half_64_64_32_s16"),
    #[cfg(feature = "native-gemm-tuning")]
    (64, 64, 16, "gemm_half_64_64_16_s64"),
    #[cfg(feature = "native-gemm-tuning")]
    (64, 128, 16, "gemm_half_64_128_16_s16"),
    #[cfg(feature = "native-gemm-tuning")]
    (64, 64, 8, "gemm_ping_64_64_8"),
    #[cfg(feature = "native-gemm-tuning")]
    (64, 64, 16, "gemm_ping_64_64_16"),
    #[cfg(feature = "native-gemm-tuning")]
    (64, 64, 32, "gemm_ping_64_64_32"),
    #[cfg(feature = "native-gemm-tuning")]
    (64, 64, 8, "gemm_ping_64_64_8_pad4"),
    #[cfg(feature = "native-gemm-tuning")]
    (64, 128, 8, "gemm_ping_64_128_8"),
    #[cfg(feature = "native-gemm-tuning")]
    (128, 64, 8, "gemm_ping_128_64_8"),
    #[cfg(feature = "native-gemm-tuning")]
    (64, 64, 8, "gemm_direct_a8"),
    #[cfg(feature = "native-gemm-tuning")]
    (64, 64, 8, "gemm_direct_b8"),
    #[cfg(feature = "native-gemm-tuning")]
    (64, 64, 8, "gemm_direct_ab8"),
    #[cfg(feature = "native-gemm-tuning")]
    (64, 64, 16, "gemm_direct_ab16"),
    #[cfg(feature = "native-gemm-tuning")]
    (64, 64, 16, "gemm_direct_a16_ping"),
    #[cfg(feature = "native-gemm-tuning")]
    (64, 64, 16, "gemm_direct_b16_ping"),
    #[cfg(feature = "native-gemm-tuning")]
    (64, 128, 8, "gemm_direct_ab8_wide"),
    #[cfg(feature = "native-gemm-tuning")]
    (128, 64, 8, "gemm_direct_ab8_tall"),
    #[cfg(feature = "native-gemm-tuning")]
    (64, 64, 8, "gemm_direct_wideload8"),
    #[cfg(feature = "native-gemm-tuning")]
    (64, 64, 16, "gemm_direct_wideload16"),
    #[cfg(feature = "native-gemm-tuning")]
    (64, 64, 8, "gemm_direct_wideload8_ping"),
];

pub fn bf16(x: f32) -> u16 {
    let u = x.to_bits();
    if x.is_nan() {
        return ((u >> 16) as u16) | 0x40;
    }
    (u.wrapping_add(0x7fff + ((u >> 16) & 1)) >> 16) as u16
}
pub fn from_bf16(x: u16) -> f32 {
    f32::from_bits(u32::from(x) << 16)
}

// Reproducible, finite, nontrivial BF16 activations shared by the reference test.
pub fn fixture(rows: usize, k: usize) -> Vec<u16> {
    let mut x = 42u32;
    (0..rows * k)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            bf16(((x >> 8) as f32 / 8388608.0) - 1.0)
        })
        .collect()
}

/// Host and GPU time are distinct; GPU duration is the command-buffer
/// execution interval, not per-kernel occupancy.
#[derive(Default, Clone, serde::Serialize)]
pub struct CommandTiming {
    pub completed: u64,
    pub missing_gpu_times: u64,
    pub encode_ms: f64,
    pub commit_ms: f64,
    pub host_wait_ms: f64,
    pub gpu_ms: f64,
    pub max_gpu_ms: f64,
}
/// Retained-reference command buffer. The queue uses Metal's default
/// resource hazard tracking. Dropping on an error still drains the GPU.
struct PendingCommand<'a> {
    runtime: &'a Runtime,
    cb: CommandBuffer,
    started: Instant,
    encode_ms: f64,
    commit_ms: f64,
    completed: bool,
}
impl PendingCommand<'_> {
    fn finish(mut self) -> Result<f64> {
        let t = self.runtime.command_timing.as_ref().map(|_| Instant::now());
        self.cb.wait_until_completed();
        self.completed = true;
        let wait_ms = t.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1000.0);
        if self.cb.status() != MTLCommandBufferStatus::Completed {
            let error = Runtime::command_error(&self.cb);
            if error.contains("GPU Hang") || error.contains("CallbackErrorHang") {
                anyhow::bail!(
                    "Metal GPU command was aborted. Let other heavy GPU jobs finish, then retry. If it persists, use a smaller image or Q4 Low Memory. Metal command failed: {:?}, {}",
                    self.cb.status(),
                    error
                );
            }
            anyhow::bail!("Metal command failed: {:?}, {}", self.cb.status(), error);
        }
        if let Some(stats) = &self.runtime.command_timing {
            let (start, end) = self.cb.gpu_times();
            let mut stats = stats.lock().unwrap_or_else(|e| e.into_inner());
            stats.completed += 1;
            stats.encode_ms += self.encode_ms;
            stats.commit_ms += self.commit_ms;
            stats.host_wait_ms += wait_ms;
            if start.is_finite() && end.is_finite() && start > 0.0 && end >= start {
                let duration = (end - start) * 1000.0;
                stats.gpu_ms += duration;
                stats.max_gpu_ms = stats.max_gpu_ms.max(duration);
            } else {
                stats.missing_gpu_times += 1;
            }
        }
        Ok(self.started.elapsed().as_secs_f64() * 1000.0)
    }
}
impl Drop for PendingCommand<'_> {
    fn drop(&mut self) {
        if !self.completed {
            self.cb.wait_until_completed();
        }
    }
}

pub struct Runtime {
    device: Device,
    queue: CommandQueue,
    command_timing: Option<std::sync::Mutex<CommandTiming>>,
    expand: ComputePipelineState,
    gemm: Vec<ComputePipelineState>,
    swiglu: ComputePipelineState,
    silu_table: Buffer,
    core: block::Pipelines,
    denoiser: denoise::Pipelines,
    normal: ComputePipelineState,
    vae: vae::Pipelines,
    text: text::Pipelines,
    half_variant: Option<usize>,
    q4_cpu: bool,
    q4_direct: u8,
    #[cfg(feature = "native-gemm-tuning")]
    fusion: u8,
    wide_attention: Option<bool>,
    half_qk: u8,
    split_blocks: std::sync::atomic::AtomicBool,
    split_projections: bool,
    split_recovery: std::sync::atomic::AtomicU32,
    #[cfg(feature = "native-gemm-tuning")]
    half_shape_variant: bool,
    #[cfg(feature = "native-gemm-tuning")]
    group_variant: bool,
    #[cfg(feature = "native-gemm-tuning")]
    ping_variant: bool,
    #[cfg(feature = "native-gemm-tuning")]
    packed_variant: bool,
}
impl Runtime {
    pub fn new() -> Result<Self> {
        let half_variant = match std::env::var("P_IMAGE_HALF_PREPARED") {
            #[cfg(feature = "native-gemm-tuning")]
            Ok(v) if v == "8" => Some(0),
            #[cfg(feature = "native-gemm-tuning")]
            Ok(v) if v == "32" => Some(2),
            Ok(v) if v == "cpu8" => Some(9),
            Ok(v) if v == "0" => None,
            Ok(_) => anyhow::bail!(
                "P_IMAGE_HALF_PREPARED requires cpu8 or 0 (8 and 32 require native-gemm-tuning)"
            ),
            Err(std::env::VarError::NotPresent) => None,
            Err(e) => return Err(e.into()),
        };
        let q4_cpu = match std::env::var("P_IMAGE_Q4_CPU") {
            Ok(v) if v == "1" => true,
            Ok(v) if v == "0" => false,
            Err(std::env::VarError::NotPresent) => false,
            _ => anyhow::bail!("P_IMAGE_Q4_CPU must be 0 or 1"),
        };
        ensure!(
            !q4_cpu || cfg!(target_arch = "aarch64"),
            "CPU Q4 requires Apple Silicon"
        );
        let q4_direct = match std::env::var("P_IMAGE_Q4_DIRECT").as_deref() {
            Ok("1") => 1,
            #[cfg(feature = "native-gemm-tuning")]
            Ok("0") => 0,
            #[cfg(feature = "native-gemm-tuning")]
            Ok("2") => 2,
            Ok("3") => 3,
            Ok("4") => 4,
            Ok("5") => 5,
            Err(std::env::VarError::NotPresent) => {
                if cfg!(feature = "native-gemm-tuning") {
                    0
                } else {
                    1
                }
            }
            _ => anyhow::bail!("P_IMAGE_Q4_DIRECT requires 1, 3, 4 or 5 (0 and 2 are tuning-only)"),
        };
        ensure!(
            !matches!(q4_direct, 4 | 5) || (q4_cpu && half_variant == Some(9)),
            "tiled preparation requires CPU-prepared Q4 half weights"
        );
        let device = Device::system_default().context("Metal GPU unavailable")?;
        let opts = CompileOptions::new();
        opts.set_language_version(MTLLanguageVersion::V3_1);
        opts.set_fast_math_enabled(false);
        let source = concat!(
            projection_source!(),
            "\n",
            block_source!(),
            "\n",
            include_str!("denoise.metal"),
            "\n",
            include_str!("noise.metal"),
            "\n",
            include_str!("vae.metal"),
            "\n",
            include_str!("text.metal")
        );
        #[cfg(feature = "native-gemm-tuning")]
        let tuned_source = format!("#define NATIVE_GEMM_TUNING 1\n{source}");
        #[cfg(feature = "native-gemm-tuning")]
        let source = tuned_source.as_str();
        let lib = device
            .new_library_with_source(source, &opts)
            .map_err(anyhow::Error::msg)?;
        let pipeline = |name: &str| -> Result<ComputePipelineState> {
            let f = lib.get_function(name).map_err(anyhow::Error::msg)?;
            let p = device
                .new_compute_pipeline_state_with_function(&f)
                .map_err(anyhow::Error::msg)?;
            ensure!(
                p.thread_execution_width() == 32 && p.max_total_threads_per_threadgroup() >= 128,
                "unsupported Metal SIMD layout"
            );
            Ok(p)
        };
        let expand = pipeline("expand_g64")?;
        let gemm = TILES
            .iter()
            .map(|t| pipeline(t.3))
            .collect::<Result<Vec<_>>>()?;
        let swiglu = pipeline("swiglu_table")?;
        let init = pipeline("silu_table")?;
        let core = block::Pipelines::new(&pipeline)?;
        let denoiser = denoise::Pipelines::new(&pipeline)?;
        let normal = pipeline("normal_from_bits")?;
        let vae = vae::Pipelines::new(&pipeline)?;
        let text = text::Pipelines::new(&pipeline)?;
        let queue = device
            .new_command_queue()
            .context("Metal command queue allocation failed")?;
        let silu_table = device
            .new_shared_buffer(65536 * 2)
            .context("SiLU table allocation failed")?;
        ensure!(
            !silu_table.contents().is_null(),
            "SiLU table allocation failed"
        );
        let runtime = Self {
            device,
            queue,
            command_timing: (std::env::var_os("P_IMAGE_COMMAND_TIMING").as_deref()
                == Some(std::ffi::OsStr::new("1")))
            .then(Default::default),
            expand,
            gemm,
            swiglu,
            silu_table,
            core,
            denoiser,
            normal,
            vae,
            text,
            half_variant,
            q4_cpu,
            q4_direct,
            #[cfg(feature = "native-gemm-tuning")]
            fusion: std::env::var("P_IMAGE_FUSION")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(0),
            split_projections: match std::env::var("P_IMAGE_SPLIT_PROJECTIONS") {
                Ok(v) if v == "1" => true,
                Ok(v) if v == "0" => false,
                Ok(_) => anyhow::bail!("P_IMAGE_SPLIT_PROJECTIONS must be 0 or 1"),
                Err(std::env::VarError::NotPresent) => false,
                Err(e) => return Err(e.into()),
            },
            split_recovery: std::sync::atomic::AtomicU32::new(0),
            split_blocks: std::sync::atomic::AtomicBool::new(
                match std::env::var("P_IMAGE_SPLIT_BLOCK").as_deref() {
                    Ok("1") => true,
                    Ok("0") | Err(std::env::VarError::NotPresent) => false,
                    _ => anyhow::bail!("P_IMAGE_SPLIT_BLOCK must be 0 or 1"),
                },
            ),
            half_qk: match std::env::var("P_IMAGE_HALF_QK").as_deref() {
                #[cfg(feature = "native-gemm-tuning")]
                Ok("1") => 1,
                Ok("2") => 2,
                #[cfg(feature = "native-gemm-tuning")]
                Ok("3") => 3,
                Ok("0") | Err(std::env::VarError::NotPresent) => 0,
                _ => anyhow::bail!("P_IMAGE_HALF_QK must be 0 or 2 (1 and 3 are tuning-only)"),
            },
            wide_attention: match std::env::var("P_IMAGE_WIDE_ATTENTION") {
                Ok(v) if v == "0" => Some(false),
                Ok(v) if v == "1" => Some(true),
                Ok(_) => anyhow::bail!("P_IMAGE_WIDE_ATTENTION must be 0 or 1"),
                Err(std::env::VarError::NotPresent) => None,
                Err(e) => return Err(e.into()),
            },
            #[cfg(feature = "native-gemm-tuning")]
            group_variant: std::env::var("P_IMAGE_GROUP_TILES").as_deref() == Ok("1"),
            #[cfg(feature = "native-gemm-tuning")]
            half_shape_variant: std::env::var("P_IMAGE_HALF_SHAPES").as_deref() == Ok("1"),
            #[cfg(feature = "native-gemm-tuning")]
            ping_variant: std::env::var("P_IMAGE_PING").as_deref() == Ok("1"),
            #[cfg(feature = "native-gemm-tuning")]
            packed_variant: std::env::var("P_IMAGE_PACKED_GEMM").as_deref() == Ok("1"),
        };
        runtime.dispatch(
            &init,
            &[&runtime.silu_table],
            Shape { m: 0, n: 0, k: 0 },
            MTLSize {
                width: 512,
                height: 1,
                depth: 1,
            },
            128,
        )?;
        Ok(runtime)
    }
    /// Current Metal resource allocation, not a physical-memory peak.
    /// Peak sampled at explicit Metal resource allocation boundaries.
    pub fn allocation_observation(&self) -> (u64, u64) {
        self.device.allocation_observation()
    }
    pub fn allocated_bytes(&self) -> u64 {
        self.device.current_allocated_size()
    }
    pub fn device_name(&self) -> &str {
        self.device.name()
    }
    fn buffer(&self, len: usize) -> Result<Buffer> {
        ensure!(
            len > 0 && len as u64 <= self.device.max_buffer_length(),
            "invalid Metal buffer size"
        );
        let b = self
            .device
            .new_shared_buffer(len as u64)
            .context("Metal allocation failed")?;
        ensure!(!b.contents().is_null(), "Metal allocation failed");
        Ok(b)
    }
    fn upload(&self, bytes: &[u8]) -> Result<Buffer> {
        let b = self.buffer(bytes.len())?;
        // The new shared buffer is exclusively owned and not submitted to GPU yet.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), b.contents().cast::<u8>(), bytes.len());
        }
        Ok(b)
    }
    fn encode(
        cb: &CommandBuffer,
        p: &ComputePipelineState,
        bufs: &[&Buffer],
        s: Shape,
        groups: MTLSize,
        threads: u64,
    ) {
        Self::encode_offsets(cb, p, (bufs, &[]), s, groups, threads);
    }
    // The recovery path binds aligned row slices of dense activations.
    // Empty offsets preserve the normal dispatch without extra allocations.
    fn encode_offsets(
        cb: &CommandBuffer,
        p: &ComputePipelineState,
        bindings: (&[&Buffer], &[u64]),
        s: Shape,
        groups: MTLSize,
        threads: u64,
    ) {
        let (bufs, offsets) = bindings;
        // Shape is repr(C), three initialized u32 fields, without padding.
        let bytes = unsafe {
            std::slice::from_raw_parts(
                (&s as *const Shape).cast::<u8>(),
                std::mem::size_of::<Shape>(),
            )
        };
        cb.encode(
            p,
            bufs,
            offsets,
            bytes,
            groups,
            MTLSize {
                width: threads,
                height: 1,
                depth: 1,
            },
        );
    }
    fn command_error(cb: &CommandBuffer) -> String {
        cb.error_description()
    }
    pub fn command_timing(&self) -> Option<CommandTiming> {
        self.command_timing
            .as_ref()
            .map(|s| s.lock().unwrap_or_else(|e| e.into_inner()).clone())
    }
    fn begin_command(&self, encode: impl FnOnce(&CommandBuffer)) -> Result<PendingCommand<'_>> {
        let started = Instant::now();
        let cb = self
            .queue
            .new_command_buffer()
            .context("Metal command buffer allocation failed")?;
        encode(&cb);
        let measured = self.command_timing.is_some();
        let encode_ms = if measured {
            started.elapsed().as_secs_f64() * 1000.0
        } else {
            0.0
        };
        let t = measured.then(Instant::now);
        cb.commit();
        let commit_ms = t.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1000.0);
        Ok(PendingCommand {
            runtime: self,
            cb,
            started,
            encode_ms,
            commit_ms,
            completed: false,
        })
    }
    fn submit_async(&self, encode: impl FnOnce(&CommandBuffer)) -> Result<PendingCommand<'_>> {
        objc::rc::autoreleasepool(|| self.begin_command(encode))
    }
    fn submit(&self, encode: impl FnOnce(&CommandBuffer)) -> Result<f64> {
        objc::rc::autoreleasepool(|| self.begin_command(encode)?.finish())
    }
    fn dispatch(
        &self,
        p: &ComputePipelineState,
        bufs: &[&Buffer],
        s: Shape,
        groups: MTLSize,
        threads: u64,
    ) -> Result<f64> {
        self.submit(|cb| Self::encode(cb, p, bufs, s, groups, threads))
    }
    fn expand_weight(
        &self,
        cp: &Checkpoint,
        key: &str,
        rows: u32,
        verify: bool,
    ) -> Result<(Shape, Buffer, f64)> {
        ensure!(
            cp.format == Format::AffineQ4 { group: 64 },
            "native projection requires G64 Q4"
        );
        cp.verify_linear(key)?;
        let w = cp.view(&format!("{key}.weight"))?;
        let a = cp.view(&format!("{key}.scales"))?;
        let b = cp.view(&format!("{key}.biases"))?;
        let n = u32::try_from(w.shape()[0])?;
        let k = u32::try_from(w.shape()[1].checked_mul(8).context("K overflow")?)?;
        ensure!(
            rows > 0 && rows <= 16640 && n > 0 && k > 0 && k % 64 == 0,
            "invalid shape"
        );
        ensure!(
            n.checked_mul(k).is_some()
                && rows.checked_mul(n).is_some()
                && rows.checked_mul(k).is_some(),
            "index overflow"
        );
        let s = Shape { m: rows, n, k };
        let packed = self.upload(w.data())?;
        let scale = self.upload(a.data())?;
        let bias = self.upload(b.data())?;
        let expanded = self.buffer(n as usize * k as usize * 2)?;
        let expand_ms = self.dispatch(
            &self.expand,
            &[&packed, &scale, &bias, &expanded],
            s,
            MTLSize {
                width: u64::from((n * (k / 8)).div_ceil(128)),
                height: 1,
                depth: 1,
            },
            128,
        )?;
        // Check the whole expanded buffer against original quantization data.
        if verify {
            let actual = read_words(&expanded);
            for (i, &word) in actual.iter().enumerate() {
                let group = i / 64;
                let q = (w.data()[i / 2] >> ((i % 2) * 4)) & 15;
                let scale = from_bf16(u16::from_le_bytes(
                    a.data()[group * 2..group * 2 + 2].try_into()?,
                ));
                let bias = from_bf16(u16::from_le_bytes(
                    b.data()[group * 2..group * 2 + 2].try_into()?,
                ));
                ensure!(
                    word == bf16((q as f32).mul_add(scale, bias)),
                    "Q4 expansion mismatch at {i}"
                );
            }
        }
        Ok((s, expanded, expand_ms))
    }
    pub fn projection(&self, cp: &Checkpoint, key: &str, rows: u32) -> Result<Projection> {
        let (s, expanded, expand_ms) = self.expand_weight(cp, key, rows, true)?;
        let (n, k) = (s.n, s.k);
        let fixture = fixture(rows as usize, k as usize);
        let input = self.upload(words_as_bytes(&fixture))?;
        let output = self.buffer(rows as usize * n as usize * 2)?;
        Ok(Projection {
            shape: s,
            input,
            expanded,
            output,
            expand_ms,
            ready: false,
        })
    }
    fn gemm_groups(s: Shape, tile: usize) -> MTLSize {
        let (bm, bn, _, _) = TILES[tile];
        MTLSize {
            width: u64::from(s.n.div_ceil(bn)),
            height: u64::from(s.m.div_ceil(bm)),
            depth: 1,
        }
    }
    pub fn run(&self, p: &mut Projection, tile: usize) -> Result<f64> {
        let (_, _, bk, _) = *TILES.get(tile).context("invalid tile")?;
        let s = p.shape;
        ensure!(s.k.is_multiple_of(bk), "K is not tile aligned");
        p.ready = false;
        let ms = self.dispatch(
            &self.gemm[tile],
            &[&p.input, &p.expanded, &p.output],
            s,
            Self::gemm_groups(s, tile),
            128,
        )?;
        p.ready = true;
        Ok(ms)
    }
    /// Entire FC1 -> SwiGLU -> FC2 graph, using resident weights and scratch.
    pub fn mlp(&self, cp: &Checkpoint, block: usize, rows: u32) -> Result<Mlp> {
        let (first, w1, t1) =
            self.expand_weight(cp, &format!("blocks.{block}.mlp.fc1"), rows, false)?;
        let (second, w2, t2) =
            self.expand_weight(cp, &format!("blocks.{block}.mlp.fc2"), rows, false)?;
        ensure!(
            Some(first.n) == second.k.checked_mul(2) && first.k == second.n,
            "invalid MLP shapes"
        );
        let input = self.upload(words_as_bytes(&fixture(rows as usize, first.k as usize)))?;
        Ok(Mlp {
            first,
            second,
            w1,
            w2,
            input,
            gate_value: self.buffer(rows as usize * first.n as usize * 2)?,
            hidden: self.buffer(rows as usize * second.k as usize * 2)?,
            output: self.buffer(rows as usize * second.n as usize * 2)?,
            expand_ms: t1 + t2,
            ready: false,
        })
    }
    pub fn run_mlp(&self, p: &mut Mlp, tile1: usize, tile2: usize) -> Result<f64> {
        ensure!(
            tile1 < TILES.len() && tile2 < TILES.len(),
            "invalid MLP tile"
        );
        ensure!(
            p.first.k.is_multiple_of(TILES[tile1].2) && p.second.k.is_multiple_of(TILES[tile2].2),
            "unaligned MLP"
        );
        p.ready = false;
        let ms = self.submit(|cb| {
            Self::encode(
                cb,
                &self.gemm[tile1],
                &[&p.input, &p.w1, &p.gate_value],
                p.first,
                Self::gemm_groups(p.first, tile1),
                128,
            );
            let shape = Shape {
                m: p.first.m,
                n: p.second.k,
                k: 0,
            };
            Self::encode(
                cb,
                &self.swiglu,
                &[&p.gate_value, &p.hidden, &self.silu_table],
                shape,
                MTLSize {
                    width: u64::from((shape.m * shape.n).div_ceil(128)),
                    height: 1,
                    depth: 1,
                },
                128,
            );
            Self::encode(
                cb,
                &self.gemm[tile2],
                &[&p.hidden, &p.w2, &p.output],
                p.second,
                Self::gemm_groups(p.second, tile2),
                128,
            );
        })?;
        p.ready = true;
        Ok(ms)
    }
}

fn words_as_bytes(v: &[u16]) -> &[u8] {
    // u16 has no padding; host is little-endian Apple silicon.
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), v.len() * 2) }
}
fn read_words(b: &Buffer) -> &[u16] {
    // Internal callers read only completed, exclusively owned shared buffers.
    unsafe { std::slice::from_raw_parts(b.contents().cast(), b.length() as usize / 2) }
}
pub struct Projection {
    shape: Shape,
    input: Buffer,
    expanded: Buffer,
    output: Buffer,
    pub expand_ms: f64,
    ready: bool,
}
impl Projection {
    pub fn shape(&self) -> [u32; 3] {
        [self.shape.m, self.shape.n, self.shape.k]
    }
    pub fn output(&self) -> &[u16] {
        assert!(self.ready, "projection not executed");
        read_words(&self.output)
    }
    pub fn cpu_sample_error(&self) -> f64 {
        let s = self.shape;
        let x = read_words(&self.input);
        let w = read_words(&self.expanded);
        let y = self.output();
        let mut max = 0f64;
        for r in [0, s.m / 2, s.m - 1] {
            for c in [0, s.n / 2, s.n - 1] {
                let start = r as usize * s.k as usize;
                let wstart = c as usize * s.k as usize;
                let mut sum = 0f64;
                for k in 0..s.k as usize {
                    sum += f64::from(from_bf16(x[start + k])) * f64::from(from_bf16(w[wstart + k]));
                }
                let actual = from_bf16(y[(r * s.n + c) as usize]);
                max = max.max((f64::from(actual) - sum).abs());
            }
        }
        max
    }
}

pub struct Mlp {
    first: Shape,
    second: Shape,
    w1: Buffer,
    w2: Buffer,
    input: Buffer,
    gate_value: Buffer,
    hidden: Buffer,
    output: Buffer,
    pub expand_ms: f64,
    ready: bool,
}
impl Mlp {
    pub fn output(&self) -> &[u16] {
        assert!(self.ready, "MLP not executed");
        read_words(&self.output)
    }
    pub fn activation(&self) -> &[u16] {
        assert!(self.ready, "MLP not executed");
        read_words(&self.hidden)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bf16_rounding_ties_to_even() {
        assert_eq!(bf16(f32::from_bits(0x3f808000)), 0x3f80);
        assert_eq!(bf16(f32::from_bits(0x3f818000)), 0x3f82);
        assert_eq!(from_bf16(bf16(-1.5)), -1.5);
        assert!(from_bf16(bf16(f32::NAN)).is_nan());
    }

    #[test]
    #[ignore = "full 4 MP activation timing; run serially on GPU"]
    fn swiglu_table_benchmark() -> Result<()> {
        objc::rc::autoreleasepool(|| {
            let runtime = Runtime::new()?;
            let opts = CompileOptions::new();
            opts.set_language_version(MTLLanguageVersion::V3_1);
            opts.set_fast_math_enabled(false);
            let lib = runtime
                .device
                .new_library_with_source(projection_source!(), &opts)
                .map_err(anyhow::Error::msg)?;
            let pipeline = |name: &str| -> Result<ComputePipelineState> {
                let f = lib.get_function(name).map_err(anyhow::Error::msg)?;
                runtime
                    .device
                    .new_compute_pipeline_state_with_function(&f)
                    .map_err(anyhow::Error::msg)
            };
            let table = runtime.buffer(65536 * 2)?;
            let init = pipeline("silu_table")?;
            let lookup = pipeline("swiglu_table")?;
            let original_pipeline = pipeline("swiglu_bf16")?;
            let init_ms = runtime.dispatch(
                &init,
                &[&table],
                Shape { m: 0, n: 0, k: 0 },
                MTLSize {
                    width: 512,
                    height: 1,
                    depth: 1,
                },
                128,
            )?;
            let shape = Shape {
                m: 4039,
                n: 14336,
                k: 0,
            };
            let count = (shape.m * shape.n) as usize;
            let input = runtime.buffer(count * 4)?;
            // Exclusive CPU access before submission. First rows enumerate
            // every BF16 bit pattern; remaining values span typical activations.
            let words = unsafe {
                std::slice::from_raw_parts_mut(input.contents().cast::<u16>(), count * 2)
            };
            let mut state = 42u32;
            for r in 0..shape.m as usize {
                for j in 0..shape.n as usize {
                    state ^= state << 13;
                    state ^= state >> 17;
                    state ^= state << 5;
                    let v = (state >> 8) as f32 / 8388608.0 - 1.0;
                    let i = r * shape.n as usize + j;
                    let p = r * shape.n as usize * 2 + j;
                    words[p] = if i < 65536 { i as u16 } else { bf16(v * 12.0) };
                    words[p + shape.n as usize] = if i < 65536 {
                        bf16(1.0)
                    } else {
                        bf16(v * 4.0 + 0.25)
                    };
                }
            }
            let a = runtime.buffer(count * 2)?;
            let b = runtime.buffer(count * 2)?;
            let groups = MTLSize {
                width: (count as u64).div_ceil(128),
                height: 1,
                depth: 1,
            };
            let run_a = || runtime.dispatch(&original_pipeline, &[&input, &a], shape, groups, 128);
            let run_b = || runtime.dispatch(&lookup, &[&input, &b, &table], shape, groups, 128);
            run_a()?;
            run_b()?;
            let mut exact = 0usize;
            let mut nan_equivalent = 0usize;
            for (&a, &b) in read_words(&a).iter().zip(read_words(&b)) {
                if a == b {
                    exact += 1
                } else if from_bf16(a).is_nan() && from_bf16(b).is_nan() {
                    nan_equivalent += 1
                } else {
                    anyhow::bail!("lookup mismatch: {a:04x} vs {b:04x}")
                }
            }
            let mut original = Vec::new();
            let mut candidate = Vec::new();
            for i in 0..7 {
                if i % 2 == 0 {
                    original.push(run_a()?);
                    candidate.push(run_b()?);
                } else {
                    candidate.push(run_b()?);
                    original.push(run_a()?);
                }
            }
            println!(
                "{}",
                serde_json::json!({"elements":count,"exact":exact,"nan_equivalent":nan_equivalent,"original_ms":original,"candidate_ms":candidate,"table_bytes":table.length(),"init_ms":init_ms})
            );
            Ok(())
        })
    }

    #[test]
    fn dense_projection_row_slices_match_original() -> Result<()> {
        objc::rc::autoreleasepool(|| {
            let gpu = Runtime::new()?;
            // A real high-resolution token count, deliberately small projection
            // widths for the regression suite, not a performance benchmark.
            let s = Shape {
                m: 4039,
                n: 128,
                k: 128,
            };
            let x: Vec<u16> = (0..s.m * s.k)
                .map(|i| bf16(((i % 173) as f32 - 86.) / 31.))
                .collect();
            let w: Vec<u16> = (0..s.n * s.k)
                .map(|i| bf16(((i % 97) as f32 - 48.) / 57.))
                .collect();
            let x = gpu.upload(words_as_bytes(&x))?;
            let w = gpu.upload(words_as_bytes(&w))?;
            let a = gpu.buffer((s.m * s.n * 2) as usize)?;
            let b = gpu.buffer((s.m * s.n * 2) as usize)?;
            for tile in [0, 4] {
                gpu.dispatch(
                    &gpu.gemm[tile],
                    &[&x, &w, &a],
                    s,
                    Runtime::gemm_groups(s, tile),
                    128,
                )?;
                for first in (0..s.m).step_by(512) {
                    let sub = Shape {
                        m: (s.m - first).min(512),
                        ..s
                    };
                    gpu.submit(|cb| {
                        Runtime::encode_offsets(
                            cb,
                            &gpu.gemm[tile],
                            (
                                &[&x, &w, &b],
                                &[
                                    u64::from(first) * u64::from(s.k) * 2,
                                    0,
                                    u64::from(first) * u64::from(s.n) * 2,
                                ],
                            ),
                            sub,
                            Runtime::gemm_groups(sub, tile),
                            128,
                        )
                    })?;
                }
                assert_eq!(read_words(&a), read_words(&b), "tile {tile}");
            }
            Ok(())
        })
    }
    #[cfg(feature = "native-gemm-tuning")]
    #[test]
    #[ignore = "requires actual Q4 checkpoint; real projection expansion benchmark"]
    fn q4_vector_expand_real_weights() -> Result<()> {
        objc::rc::autoreleasepool(|| {
            let gpu = Runtime::new()?;
            let cp = Checkpoint::open(std::path::Path::new(&std::env::var(
                "P_IMAGE_TEST_CHECKPOINT",
            )?))?;
            ensure!(cp.format == (Format::AffineQ4 { group: 64 }), "Q4 required");
            let opts = CompileOptions::new();
            opts.set_language_version(MTLLanguageVersion::V3_1);
            opts.set_fast_math_enabled(false);
            let lib = gpu
                .device
                .new_library_with_source(
                    concat!("#define NATIVE_GEMM_TUNING 1\n", projection_source!()),
                    &opts,
                )
                .map_err(anyhow::Error::msg)?;
            let function = lib
                .get_function("expand_g64_vector")
                .map_err(anyhow::Error::msg)?;
            let vector = gpu
                .device
                .new_compute_pipeline_state_with_function(&function)
                .map_err(anyhow::Error::msg)?;
            for key in [
                "blocks.0.attn.qkv_proj",
                "blocks.0.attn.out_proj",
                "blocks.0.mlp.fc1",
                "blocks.0.mlp.fc2",
            ] {
                objc::rc::autoreleasepool(|| -> Result<()> {
                    cp.verify_linear(key)?;
                    let w = cp.view(&format!("{key}.weight"))?;
                    let (n, k) = (w.shape()[0] as u32, w.shape()[1] as u32 * 8);
                    let shape = Shape { m: 4039, n, k };
                    let read = |suffix: &str| -> Result<Buffer> {
                        let key = format!("{key}.{suffix}");
                        let len = cp.view(&key)?.data().len();
                        let dest = gpu.buffer(len)?;
                        cp.read_into(&key, unsafe {
                            std::slice::from_raw_parts_mut(dest.contents().cast::<u8>(), len)
                        })?;
                        Ok(dest)
                    };
                    let packed = read("weight")?;
                    let scale = read("scales")?;
                    let bias = read("biases")?;
                    let a = gpu.buffer((n * k * 2) as usize)?;
                    let b = gpu.buffer((n * k * 2) as usize)?;
                    let run = |p: &ComputePipelineState, out: &Buffer| {
                        gpu.dispatch(
                            p,
                            &[&packed, &scale, &bias, out],
                            shape,
                            MTLSize {
                                width: u64::from((n * (k / 8)).div_ceil(128)),
                                height: 1,
                                depth: 1,
                            },
                            128,
                        )
                    };
                    run(&gpu.expand, &a)?;
                    run(&vector, &b)?;
                    assert_eq!(read_words(&a), read_words(&b), "{key}");
                    let mut old = Vec::new();
                    let mut new = Vec::new();
                    for i in 0..5 {
                        if i % 2 == 0 {
                            old.push(run(&gpu.expand, &a)?);
                            new.push(run(&vector, &b)?);
                        } else {
                            new.push(run(&vector, &b)?);
                            old.push(run(&gpu.expand, &a)?);
                        }
                    }
                    println!(
                        "{}",
                        serde_json::json!({"key":key,"weights":n as u64*k as u64,"scalar_ms":old,"vector_ms":new,"exact":true})
                    );
                    Ok(())
                })?;
            }
            Ok(())
        })
    }
    // Small integer-valued regression only; practical speed is measured
    // separately using the actual 4039-token projection shapes.
    #[test]
    fn gemm_all_tiles_cover_partial_edges() -> Result<()> {
        objc::rc::autoreleasepool(|| {
            let runtime = Runtime::new()?;
            let shape = Shape {
                m: 67,
                n: 69,
                k: 64,
            };
            let x: Vec<u16> = (0..shape.m * shape.k)
                .map(|i| bf16((i % 7) as f32 - 3.0))
                .collect();
            let w: Vec<u16> = (0..shape.n * shape.k)
                .map(|i| bf16((i % 5) as f32 - 2.0))
                .collect();
            let mut p = Projection {
                shape,
                input: runtime.upload(words_as_bytes(&x))?,
                expanded: runtime.upload(words_as_bytes(&w))?,
                output: runtime.buffer((shape.m * shape.n * 2) as usize)?,
                expand_ms: 0.0,
                ready: false,
            };
            let mut expected = Vec::new();
            for r in x.chunks_exact(shape.k as usize) {
                for c in w.chunks_exact(shape.k as usize) {
                    expected.push(bf16(
                        r.iter()
                            .zip(c)
                            .map(|(&a, &b)| from_bf16(a) * from_bf16(b))
                            .sum::<f32>(),
                    ));
                }
            }
            for tile in 0..TILES.len() {
                runtime.run(&mut p, tile)?;
                assert_eq!(p.output(), expected, "tile {tile}");
            }
            Ok(())
        })
    }
}
