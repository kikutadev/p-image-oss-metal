//! Narrow Metal SDK bindings for the synchronous inference engine.
//! No Objective-C blocks, callback handlers, or general graphics API.
//! Signatures and ownership follow the macOS Metal and Foundation headers.
#![allow(unexpected_cfgs)] // objc 0.2 message macros check an old feature name.

use objc::{
    class, msg_send,
    runtime::{NO, Object, YES},
    sel, sel_impl,
};
use std::{
    cell::Cell,
    ffi::{CStr, c_char, c_void},
    ptr::{self, NonNull},
};

#[link(name = "Metal", kind = "framework")]
unsafe extern "C" {
    fn MTLCreateSystemDefaultDevice() -> *mut Object;
}
#[link(name = "Foundation", kind = "framework")]
unsafe extern "C" {}

/// Owns exactly one Objective-C +1 reference. `new`/`Create` returns
/// ownership; `commandBuffer`/`computeCommandEncoder` are +0 and retained.
struct Retained(NonNull<Object>);
impl Retained {
    // SAFETY: non-null inputs must be live objects with a transferred +1.
    unsafe fn from_owned(p: *mut Object) -> Option<Self> {
        NonNull::new(p).map(Self)
    }
    // SAFETY: non-null inputs must be live borrowed Objective-C objects.
    unsafe fn retain(p: *mut Object) -> Option<Self> {
        if p.is_null() {
            return None;
        }
        let retained: *mut Object = unsafe { msg_send![p, retain] };
        unsafe { Self::from_owned(retained) }
    }
    fn as_ptr(&self) -> *mut Object {
        self.0.as_ptr()
    }
}
impl Clone for Retained {
    fn clone(&self) -> Self {
        // The owned reference keeps the object alive throughout retain.
        unsafe { Self::retain(self.as_ptr()).expect("retain returned nil") }
    }
}
impl Drop for Retained {
    fn drop(&mut self) {
        unsafe {
            let _: () = msg_send![self.as_ptr(), release];
        }
    }
}

// NSString takes a copy of UTF-8 bytes (NSUTF8StringEncoding = 4).
fn ns_string(text: &str) -> Retained {
    unsafe {
        let allocated: *mut Object = msg_send![class!(NSString), alloc];
        let p: *mut Object =
            msg_send![allocated, initWithBytes:text.as_ptr() length:text.len() encoding:4usize];
        Retained::from_owned(p).expect("NSString allocation failed")
    }
}

// SAFETY: the NSString, if non-null, must remain live while copying.
unsafe fn string_value(p: *mut Object) -> Option<String> {
    if p.is_null() {
        return None;
    }
    let bytes: *const c_char = unsafe { msg_send![p, UTF8String] };
    if bytes.is_null() {
        return None;
    }
    Some(
        unsafe { CStr::from_ptr(bytes) }
            .to_string_lossy()
            .into_owned(),
    )
}

// SAFETY: err is nil or a live NSError inside the current autorelease pool.
unsafe fn error_text(err: *mut Object) -> String {
    if err.is_null() {
        return "no NSError".into();
    }
    let code: isize = unsafe { msg_send![err, code] };
    let description: *mut Object = unsafe { msg_send![err, localizedDescription] };
    match unsafe { string_value(description) } {
        Some(s) => format!("code {code}: {s}"),
        None => format!("code {code}"),
    }
}

// Apple's MTLSize is three NSUInteger fields. macOS is 64-bit.
#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct MTLSize {
    pub width: u64,
    pub height: u64,
    pub depth: u64,
}

#[derive(Debug, PartialEq, Eq)]
pub(super) enum MTLCommandBufferStatus {
    Completed,
    Error,
    Other(u64),
}
#[repr(u64)]
pub(super) enum MTLLanguageVersion {
    V3_1 = 0x30001,
}

pub(super) struct Device {
    object: Retained,
    name: String,
    // Enabled only for a broker-requested report. Count explicit allocation
    // boundaries, not inferred physical residency or host-wide GPU growth.
    track_allocations: bool,
    allocation_peak: std::sync::atomic::AtomicU64,
    allocation_samples: std::sync::atomic::AtomicU64,
}
pub(super) struct CommandQueue(Retained);
#[derive(Clone)]
pub(super) struct Buffer(Retained);
#[derive(Clone)]
pub(super) struct ComputePipelineState(Retained);
pub(super) struct CompileOptions(Retained);
pub(super) struct Library(Retained);
pub(super) struct Function(Retained);
pub(super) struct CommandBuffer {
    object: Retained,
    encoding_failed: Cell<bool>,
}
struct ComputeEncoder(Retained);

// Metal devices, queues, buffers and immutable pipeline states support
// concurrent use. Buffer contents are exposed only as raw pointers;
// inference owns synchronization of CPU writes and GPU submissions.
// Command buffers, encoders and mutable compile options remain non-Sync.
unsafe impl Send for Device {}
unsafe impl Sync for Device {}
unsafe impl Send for CommandQueue {}
unsafe impl Sync for CommandQueue {}
unsafe impl Send for Buffer {}
unsafe impl Sync for Buffer {}
unsafe impl Send for ComputePipelineState {}
unsafe impl Sync for ComputePipelineState {}

impl Device {
    pub(super) fn system_default() -> Option<Self> {
        unsafe {
            let object = Retained::from_owned(MTLCreateSystemDefaultDevice())?;
            let name: *mut Object = msg_send![object.as_ptr(), name];
            Some(Self {
                object,
                name: string_value(name).unwrap_or_default(),
                track_allocations: std::env::var_os("AI_RUNTIME_METAL_REPORT").is_some(),
                allocation_peak: 0.into(),
                allocation_samples: 0.into(),
            })
        }
    }
    pub(super) fn name(&self) -> &str {
        &self.name
    }
    pub(super) fn max_buffer_length(&self) -> u64 {
        unsafe { msg_send![self.object.as_ptr(), maxBufferLength] }
    }
    pub(super) fn recommended_working_set_size(&self) -> u64 {
        unsafe { msg_send![self.object.as_ptr(), recommendedMaxWorkingSetSize] }
    }
    pub(super) fn current_allocated_size(&self) -> u64 {
        unsafe { msg_send![self.object.as_ptr(), currentAllocatedSize] }
    }
    fn observe_allocation(&self) {
        use std::sync::atomic::Ordering::Relaxed;
        if self.track_allocations {
            self.allocation_peak
                .fetch_max(self.current_allocated_size(), Relaxed);
            self.allocation_samples.fetch_add(1, Relaxed);
        }
    }
    pub(super) fn allocation_observation(&self) -> (u64, u64) {
        use std::sync::atomic::Ordering::Relaxed;
        self.observe_allocation();
        (
            self.allocation_peak.load(Relaxed),
            self.allocation_samples.load(Relaxed),
        )
    }
    pub(super) fn new_command_queue(&self) -> Option<CommandQueue> {
        unsafe {
            Retained::from_owned(msg_send![self.object.as_ptr(), newCommandQueue]).map(CommandQueue)
        }
    }
    pub(super) fn new_shared_buffer(&self, length: u64) -> Option<Buffer> {
        // MTLResourceStorageModeShared = 0; default CPU cache mode.
        let buffer = unsafe {
            Retained::from_owned(
                msg_send![self.object.as_ptr(), newBufferWithLength:length options:0u64],
            )
            .map(Buffer)
        };
        self.observe_allocation();
        buffer
    }
    pub(super) fn new_library_with_source(
        &self,
        source: &str,
        options: &CompileOptions,
    ) -> Result<Library, String> {
        let source = ns_string(source);
        unsafe {
            let mut err: *mut Object = ptr::null_mut();
            let p: *mut Object = msg_send![self.object.as_ptr(), newLibraryWithSource:source.as_ptr() options:options.0.as_ptr() error:&mut err];
            match Retained::from_owned(p) {
                Some(library) => {
                    if !err.is_null() {
                        eprintln!("Metal shader diagnostic: {}", error_text(err));
                    }
                    Ok(Library(library))
                }
                None => Err(error_text(err)),
            }
        }
    }
    pub(super) fn new_compute_pipeline_state_with_function(
        &self,
        function: &Function,
    ) -> Result<ComputePipelineState, String> {
        let result = unsafe {
            let mut err: *mut Object = ptr::null_mut();
            let p: *mut Object = msg_send![self.object.as_ptr(), newComputePipelineStateWithFunction:function.0.as_ptr() error:&mut err];
            Retained::from_owned(p)
                .map(ComputePipelineState)
                .ok_or_else(|| error_text(err))
        };
        self.observe_allocation();
        result
    }
}
impl CompileOptions {
    pub(super) fn new() -> Self {
        unsafe {
            Self(
                Retained::from_owned(msg_send![class!(MTLCompileOptions), new])
                    .expect("MTLCompileOptions allocation failed"),
            )
        }
    }
    pub(super) fn set_fast_math_enabled(&self, enabled: bool) {
        unsafe {
            let _: () = msg_send![self.0.as_ptr(), setFastMathEnabled:if enabled {YES} else {NO}];
        }
    }
    pub(super) fn set_language_version(&self, version: MTLLanguageVersion) {
        unsafe {
            let _: () = msg_send![self.0.as_ptr(), setLanguageVersion:version as u64];
        }
    }
}
impl Library {
    pub(super) fn get_function(&self, name: &str) -> Result<Function, String> {
        let ns = ns_string(name);
        unsafe {
            Retained::from_owned(msg_send![self.0.as_ptr(), newFunctionWithName:ns.as_ptr()])
                .map(Function)
                .ok_or_else(|| format!("Metal function not found: {name}"))
        }
    }
}
impl Buffer {
    pub(super) fn length(&self) -> u64 {
        unsafe { msg_send![self.0.as_ptr(), length] }
    }
    pub(super) fn contents(&self) -> *mut c_void {
        unsafe { msg_send![self.0.as_ptr(), contents] }
    }
}
impl ComputePipelineState {
    pub(super) fn thread_execution_width(&self) -> u64 {
        unsafe { msg_send![self.0.as_ptr(), threadExecutionWidth] }
    }
    pub(super) fn max_total_threads_per_threadgroup(&self) -> u64 {
        unsafe { msg_send![self.0.as_ptr(), maxTotalThreadsPerThreadgroup] }
    }
}
impl CommandQueue {
    pub(super) fn new_command_buffer(&self) -> Option<CommandBuffer> {
        unsafe {
            Retained::retain(msg_send![self.0.as_ptr(), commandBuffer]).map(|object| {
                CommandBuffer {
                    object,
                    encoding_failed: Cell::new(false),
                }
            })
        }
    }
}
impl CommandBuffer {
    pub(super) fn commit(&self) {
        if !self.encoding_failed.get() {
            unsafe {
                let _: () = msg_send![self.object.as_ptr(), commit];
            }
        }
    }
    pub(super) fn wait_until_completed(&self) {
        if !self.encoding_failed.get() {
            unsafe {
                let _: () = msg_send![self.object.as_ptr(), waitUntilCompleted];
            }
        }
    }
    pub(super) fn status(&self) -> MTLCommandBufferStatus {
        if self.encoding_failed.get() {
            return MTLCommandBufferStatus::Error;
        }
        let status: u64 = unsafe { msg_send![self.object.as_ptr(), status] };
        match status {
            4 => MTLCommandBufferStatus::Completed,
            5 => MTLCommandBufferStatus::Error,
            other => MTLCommandBufferStatus::Other(other),
        }
    }
    pub(super) fn error_description(&self) -> String {
        if self.encoding_failed.get() {
            return "Metal compute encoder allocation failed".into();
        }
        unsafe { error_text(msg_send![self.object.as_ptr(), error]) }
    }
    #[cfg(test)]
    pub(super) fn gpu_times(&self) -> (f64, f64) {
        unsafe {
            (
                msg_send![self.object.as_ptr(), GPUStartTime],
                msg_send![self.object.as_ptr(), GPUEndTime],
            )
        }
    }
    pub(super) fn encode(
        &self,
        pipeline: &ComputePipelineState,
        buffers: &[&Buffer],
        offsets: &[u64],
        constants: &[u8],
        groups: MTLSize,
        threads: MTLSize,
    ) {
        if self.encoding_failed.get() {
            return;
        }
        unsafe {
            let Some(encoder) =
                Retained::retain(msg_send![self.object.as_ptr(), computeCommandEncoder])
                    .map(ComputeEncoder)
            else {
                self.encoding_failed.set(true);
                return;
            };
            let enc = encoder.0.as_ptr();
            let _: () = msg_send![enc, setComputePipelineState:pipeline.0.as_ptr()];
            for (i, b) in buffers.iter().enumerate() {
                let offset = offsets.get(i).copied().unwrap_or(0);
                let _: () = msg_send![enc, setBuffer:b.0.as_ptr() offset:offset atIndex:i];
            }
            // Metal copies inline constant bytes before this call returns.
            let _: () = msg_send![enc, setBytes:constants.as_ptr() length:constants.len() atIndex:buffers.len()];
            let _: () = msg_send![enc, dispatchThreadgroups:groups threadsPerThreadgroup:threads];
            let _: () = msg_send![enc, endEncoding];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::{Context, Result, ensure};

    #[test]
    fn retained_buffer_survives_autorelease_pool() -> Result<()> {
        objc::rc::autoreleasepool(|| {
            let device = Device::system_default().context("Metal GPU unavailable")?;
            let buffer = objc::rc::autoreleasepool(|| -> Result<Buffer> {
                let original = device.new_shared_buffer(64).context("allocation failed")?;
                // The buffer has not been submitted and is exclusively accessed.
                unsafe {
                    original.contents().cast::<u32>().write(0x12345678);
                }
                Ok(original.clone())
            })?;
            ensure!(buffer.length() == 64, "incorrect buffer length");
            ensure!(
                unsafe { buffer.contents().cast::<u32>().read() } == 0x12345678,
                "retained buffer changed"
            );
            Ok(())
        })
    }

    #[test]
    fn compiler_error_and_missing_function_are_reported() -> Result<()> {
        objc::rc::autoreleasepool(|| {
            let device = Device::system_default().context("Metal GPU unavailable")?;
            let opts = CompileOptions::new();
            opts.set_language_version(MTLLanguageVersion::V3_1);
            opts.set_fast_math_enabled(false);
            let message = device
                .new_library_with_source("#error intentional_test_failure\n", &opts)
                .err()
                .context("invalid shader accepted")?;
            ensure!(
                message.contains("intentional_test_failure"),
                "missing compiler diagnostic: {message}"
            );
            let lib = device.new_library_with_source("#include <metal_stdlib>\nusing namespace metal;\nkernel void known_function(device uint* out [[buffer(0)]], uint i [[thread_position_in_grid]]) { out[i] = i; }", &opts).map_err(anyhow::Error::msg)?;
            let error = lib
                .get_function("missing_function")
                .err()
                .context("missing function accepted")?;
            ensure!(error.contains("missing_function"));
            let function = lib
                .get_function("known_function")
                .map_err(anyhow::Error::msg)?;
            let pipeline = device
                .new_compute_pipeline_state_with_function(&function)
                .map_err(anyhow::Error::msg)?;
            ensure!(pipeline.thread_execution_width() == 32);
            Ok(())
        })
    }
}
