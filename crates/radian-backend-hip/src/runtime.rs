use std::ffi::{c_char, c_int, c_uint, c_void, CStr, CString};
use std::ptr;
use std::sync::Arc;

use radian_core::{RadianError, Result};
use radian_formats::GgmlType;
use radian_hal::probe::probe_system;

use crate::compiler::compile_or_load_hsaco;
use crate::ffi::{
    HipApi, HipFunction, HipGraph, HipGraphExec, HipModule, HipStream, HIP_MEMCPY_DEVICE_TO_DEVICE,
    HIP_MEMCPY_DEVICE_TO_HOST, HIP_MEMCPY_HOST_TO_DEVICE, HIP_STREAM_CAPTURE_MODE_GLOBAL,
};

/// Byte size of one GPU `BlockQ8_1` activation block (`float d + float s + int8_t qs[32]`).
pub const BLOCK_Q8_1_BYTES: usize = 40;

/// RAII GPU VRAM allocation owned by a HIP device context.
pub struct HipBuffer {
    api: Arc<HipApi>,
    ptr: *mut c_void,
    len_bytes: usize,
}

unsafe impl Send for HipBuffer {}
unsafe impl Sync for HipBuffer {}

impl HipBuffer {
    pub fn len_bytes(&self) -> usize {
        self.len_bytes
    }

    pub fn is_empty(&self) -> bool {
        self.len_bytes == 0
    }

    pub fn device_ptr(&self) -> *mut c_void {
        self.ptr
    }

    /// Bounds-checked byte offset into this buffer (used for zero-copy MoE expert slab indexing).
    pub fn device_ptr_at(&self, byte_offset: usize) -> Result<*mut c_void> {
        if byte_offset > self.len_bytes {
            return Err(RadianError::InvalidShape(format!(
                "HIP buffer offset {byte_offset} exceeds capacity {}",
                self.len_bytes
            )));
        }
        unsafe { Ok(self.ptr.cast::<u8>().add(byte_offset).cast()) }
    }

    pub fn upload_bytes(&mut self, src: &[u8]) -> Result<()> {
        if src.len() > self.len_bytes {
            return Err(RadianError::InvalidShape(format!(
                "HIP upload {} bytes exceeds buffer capacity {} bytes",
                src.len(),
                self.len_bytes
            )));
        }
        if src.is_empty() {
            return Ok(());
        }
        unsafe {
            self.api.check(
                (self.api.hip_memcpy)(
                    self.ptr,
                    src.as_ptr().cast(),
                    src.len(),
                    HIP_MEMCPY_HOST_TO_DEVICE,
                ),
                "hipMemcpy(H2D)",
            )
        }
    }

    pub fn upload_f32(&mut self, src: &[f32]) -> Result<()> {
        let bytes = unsafe { std::slice::from_raw_parts(src.as_ptr().cast::<u8>(), src.len() * 4) };
        self.upload_bytes(bytes)
    }

    pub fn upload_i32(&mut self, src: &[i32]) -> Result<()> {
        let bytes = unsafe { std::slice::from_raw_parts(src.as_ptr().cast::<u8>(), src.len() * 4) };
        self.upload_bytes(bytes)
    }

    pub fn download_bytes(&self, dst: &mut [u8]) -> Result<()> {
        if dst.len() > self.len_bytes {
            return Err(RadianError::InvalidShape(format!(
                "HIP download {} bytes exceeds buffer capacity {} bytes",
                dst.len(),
                self.len_bytes
            )));
        }
        if dst.is_empty() {
            return Ok(());
        }
        unsafe {
            self.api.check(
                (self.api.hip_memcpy)(
                    dst.as_mut_ptr().cast(),
                    self.ptr,
                    dst.len(),
                    HIP_MEMCPY_DEVICE_TO_HOST,
                ),
                "hipMemcpy(D2H)",
            )
        }
    }

    pub fn download_f32(&self, dst: &mut [f32]) -> Result<()> {
        let byte_len = dst.len() * 4;
        if byte_len > self.len_bytes {
            return Err(RadianError::InvalidShape(format!(
                "HIP download {} bytes exceeds buffer capacity {} bytes",
                byte_len, self.len_bytes
            )));
        }
        if dst.is_empty() {
            return Ok(());
        }
        unsafe {
            self.api.check(
                (self.api.hip_memcpy)(
                    dst.as_mut_ptr().cast(),
                    self.ptr,
                    byte_len,
                    HIP_MEMCPY_DEVICE_TO_HOST,
                ),
                "hipMemcpy(D2H)",
            )
        }
    }

    pub fn download_i32(&self, dst: &mut [i32]) -> Result<()> {
        let byte_len = dst.len() * 4;
        if byte_len > self.len_bytes {
            return Err(RadianError::InvalidShape(format!(
                "HIP download {} bytes exceeds buffer capacity {} bytes",
                byte_len, self.len_bytes
            )));
        }
        if dst.is_empty() {
            return Ok(());
        }
        unsafe {
            self.api.check(
                (self.api.hip_memcpy)(
                    dst.as_mut_ptr().cast(),
                    self.ptr,
                    byte_len,
                    HIP_MEMCPY_DEVICE_TO_HOST,
                ),
                "hipMemcpy(D2H)",
            )
        }
    }

    /// Device-to-device copy (used for VRAM checkpointing & rollback of DeltaNet states).
    pub fn copy_from_device(&mut self, src: &HipBuffer) -> Result<()> {
        if src.len_bytes > self.len_bytes {
            return Err(RadianError::InvalidShape(format!(
                "HIP D2D copy {} bytes exceeds destination capacity {} bytes",
                src.len_bytes, self.len_bytes
            )));
        }
        if src.len_bytes == 0 {
            return Ok(());
        }
        unsafe {
            self.api.check(
                (self.api.hip_memcpy)(
                    self.ptr,
                    src.ptr,
                    src.len_bytes,
                    HIP_MEMCPY_DEVICE_TO_DEVICE,
                ),
                "hipMemcpy(D2D)",
            )
        }
    }

    pub fn zero_fill(&mut self) -> Result<()> {
        if self.len_bytes == 0 {
            return Ok(());
        }
        unsafe {
            self.api.check(
                (self.api.hip_memset)(self.ptr, 0, self.len_bytes),
                "hipMemset",
            )
        }
    }
}

impl Drop for HipBuffer {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                let _ = (self.api.hip_free)(self.ptr);
            }
        }
    }
}

/// RAII handle for an instantiated executable HIP Graph (zero-overhead decode replay).
pub struct HipGraphHandle {
    api: Arc<HipApi>,
    exec: HipGraphExec,
}

unsafe impl Send for HipGraphHandle {}
unsafe impl Sync for HipGraphHandle {}

impl Drop for HipGraphHandle {
    fn drop(&mut self) {
        if !self.exec.is_null() {
            if let Some(graph_api) = &self.api.graph {
                unsafe {
                    let _ = (graph_api.graph_exec_destroy)(self.exec);
                }
            }
        }
    }
}

struct KernelTable {
    rmsnorm_f32: HipFunction,
    head_rmsnorm_f32: HipFunction,
    add_f32: HipFunction,
    axpy_f32: HipFunction,
    silu_mul_f32: HipFunction,
    rope_f32: HipFunction,
    rope_dyn_f32: HipFunction,
    kv_store_f32: HipFunction,
    kv_store_dyn_f32: HipFunction,
    gqa_decode_f32: HipFunction,
    gqa_decode_dyn_f32: HipFunction,
    gemv_f32: HipFunction,
    gemv_f16: HipFunction,
    gemv_bf16: HipFunction,
    gemv_q4_0: HipFunction,
    gemv_q5_0: HipFunction,
    gemv_q8_0: HipFunction,
    gemv_q4_k: HipFunction,
    gemv_q5_k: HipFunction,
    gemv_q6_k: HipFunction,
    quantize_q8_1_f32: HipFunction,
    gemv_q4_0_dot4: HipFunction,
    gemv_q4_k_dot4: HipFunction,
    deltanet_step_f32: HipFunction,
    causal_conv1d_step_f32: HipFunction,
    l2_norm_heads_f32: HipFunction,
    deltanet_multihead_step_f32: HipFunction,
    gated_rmsnorm_f32: HipFunction,
    moe_topk_f32: HipFunction,
    deltanet_prep_gates_f32: HipFunction,
    split_qkv_f32: HipFunction,
    sigmoid_gate_axpy_f32: HipFunction,
    rmsnorm_rows_f32: HipFunction,
    gemm_f32: HipFunction,
    gemm_f16: HipFunction,
    gemm_q4_0: HipFunction,
    gemm_q8_0: HipFunction,
    gemm_q4_k: HipFunction,
    transpose_thd_to_htd_f32: HipFunction,
    transpose_htd_to_thd_f32: HipFunction,
    deltanet_chunk_wy_f32: HipFunction,
    rope_strided_dyn_f32: HipFunction,
    mla_split_kv_a_f32: HipFunction,
    mla_kv_store_dyn_f32: HipFunction,
    mla_q_absorb_f32: HipFunction,
    mla_decode_dyn_f32: HipFunction,
}

/// Active HIP device context holding dynamically loaded kernels and compute stream for one AMD GPU.
pub struct HipContext {
    api: Arc<HipApi>,
    device_id: c_int,
    device_name: String,
    gfx_target: String,
    stream: HipStream,
    module: HipModule,
    kernels: KernelTable,
}

unsafe impl Send for HipContext {}
unsafe impl Sync for HipContext {}

impl HipContext {
    /// Initialize HIP on `device_id`, auto-compile its exact `gfx` `.hsaco`, and load all kernels.
    pub fn new(device_id: usize) -> Result<Self> {
        let api = Arc::new(HipApi::load()?);
        let mut count: c_int = 0;
        unsafe {
            api.check((api.hip_get_device_count)(&mut count), "hipGetDeviceCount")?;
        }
        if count <= 0 || device_id >= count as usize {
            return Err(RadianError::BackendUnavailable(format!(
                "HIP device {device_id} out of range (discovered {count} HIP devices)"
            )));
        }

        let dev_i32 = device_id as c_int;
        unsafe {
            api.check((api.hip_set_device)(dev_i32), "hipSetDevice")?;
        }

        let mut stream: HipStream = ptr::null_mut();
        if let Some(create_stream) = api.hip_stream_create {
            unsafe {
                api.check(create_stream(&mut stream), "hipStreamCreate")?;
            }
        }

        let device_name = query_device_string(dev_i32, api.hip_device_get_name)
            .unwrap_or_else(|| format!("HIP Device {device_id}"));
        let pci_bus_id = query_device_string(dev_i32, api.hip_device_get_pci_bus_id);

        let gfx_target = resolve_gfx_target(device_id, pci_bus_id.as_deref())?;
        let hsaco_path = compile_or_load_hsaco(&gfx_target)?;
        let c_path = CString::new(hsaco_path.to_string_lossy().as_bytes()).map_err(|_| {
            RadianError::BackendUnavailable("invalid .hsaco path for hipModuleLoad".into())
        })?;

        let mut module: HipModule = ptr::null_mut();
        unsafe {
            api.check(
                (api.hip_module_load)(&mut module, c_path.as_ptr()),
                "hipModuleLoad",
            )?;
        }

        let kernels = KernelTable {
            rmsnorm_f32: get_kernel(&api, module, "radian_rmsnorm_f32")?,
            head_rmsnorm_f32: get_kernel(&api, module, "radian_head_rmsnorm_f32")?,
            add_f32: get_kernel(&api, module, "radian_add_f32")?,
            axpy_f32: get_kernel(&api, module, "radian_axpy_f32")?,
            silu_mul_f32: get_kernel(&api, module, "radian_silu_mul_f32")?,
            rope_f32: get_kernel(&api, module, "radian_rope_f32")?,
            rope_dyn_f32: get_kernel(&api, module, "radian_rope_dyn_f32")?,
            kv_store_f32: get_kernel(&api, module, "radian_kv_store_f32")?,
            kv_store_dyn_f32: get_kernel(&api, module, "radian_kv_store_dyn_f32")?,
            gqa_decode_f32: get_kernel(&api, module, "radian_gqa_decode_f32")?,
            gqa_decode_dyn_f32: get_kernel(&api, module, "radian_gqa_decode_dyn_f32")?,
            gemv_f32: get_kernel(&api, module, "radian_gemv_f32")?,
            gemv_f16: get_kernel(&api, module, "radian_gemv_f16")?,
            gemv_bf16: get_kernel(&api, module, "radian_gemv_bf16")?,
            gemv_q4_0: get_kernel(&api, module, "radian_gemv_q4_0")?,
            gemv_q5_0: get_kernel(&api, module, "radian_gemv_q5_0")?,
            gemv_q8_0: get_kernel(&api, module, "radian_gemv_q8_0")?,
            gemv_q4_k: get_kernel(&api, module, "radian_gemv_q4_k")?,
            gemv_q5_k: get_kernel(&api, module, "radian_gemv_q5_k")?,
            gemv_q6_k: get_kernel(&api, module, "radian_gemv_q6_k")?,
            quantize_q8_1_f32: get_kernel(&api, module, "radian_quantize_q8_1_f32")?,
            gemv_q4_0_dot4: get_kernel(&api, module, "radian_gemv_q4_0_dot4")?,
            gemv_q4_k_dot4: get_kernel(&api, module, "radian_gemv_q4_k_dot4")?,
            deltanet_step_f32: get_kernel(&api, module, "radian_deltanet_step_f32")?,
            causal_conv1d_step_f32: get_kernel(&api, module, "radian_causal_conv1d_step_f32")?,
            l2_norm_heads_f32: get_kernel(&api, module, "radian_l2_norm_heads_f32")?,
            deltanet_multihead_step_f32: get_kernel(
                &api,
                module,
                "radian_deltanet_multihead_step_f32",
            )?,
            gated_rmsnorm_f32: get_kernel(&api, module, "radian_gated_rmsnorm_f32")?,
            moe_topk_f32: get_kernel(&api, module, "radian_moe_topk_f32")?,
            deltanet_prep_gates_f32: get_kernel(&api, module, "radian_deltanet_prep_gates_f32")?,
            split_qkv_f32: get_kernel(&api, module, "radian_split_qkv_f32")?,
            sigmoid_gate_axpy_f32: get_kernel(&api, module, "radian_sigmoid_gate_axpy_f32")?,
            rmsnorm_rows_f32: get_kernel(&api, module, "radian_rmsnorm_rows_f32")?,
            gemm_f32: get_kernel(&api, module, "radian_gemm_f32")?,
            gemm_f16: get_kernel(&api, module, "radian_gemm_f16")?,
            gemm_q4_0: get_kernel(&api, module, "radian_gemm_q4_0")?,
            gemm_q8_0: get_kernel(&api, module, "radian_gemm_q8_0")?,
            gemm_q4_k: get_kernel(&api, module, "radian_gemm_q4_k")?,
            transpose_thd_to_htd_f32: get_kernel(&api, module, "radian_transpose_thd_to_htd_f32")?,
            transpose_htd_to_thd_f32: get_kernel(&api, module, "radian_transpose_htd_to_thd_f32")?,
            deltanet_chunk_wy_f32: get_kernel(&api, module, "radian_deltanet_chunk_wy_f32")?,
            rope_strided_dyn_f32: get_kernel(&api, module, "radian_rope_strided_dyn_f32")?,
            mla_split_kv_a_f32: get_kernel(&api, module, "radian_mla_split_kv_a_f32")?,
            mla_kv_store_dyn_f32: get_kernel(&api, module, "radian_mla_kv_store_dyn_f32")?,
            mla_q_absorb_f32: get_kernel(&api, module, "radian_mla_q_absorb_f32")?,
            mla_decode_dyn_f32: get_kernel(&api, module, "radian_mla_decode_dyn_f32")?,
        };

        Ok(Self {
            api,
            device_id: dev_i32,
            device_name,
            gfx_target,
            stream,
            module,
            kernels,
        })
    }

    pub fn device_id(&self) -> usize {
        self.device_id as usize
    }

    pub fn device_name(&self) -> &str {
        &self.device_name
    }

    pub fn gfx_target(&self) -> &str {
        &self.gfx_target
    }

    /// True if HIP Graph capture/replay is supported on this ROCm runtime and compute stream.
    pub fn supports_graph_capture(&self) -> bool {
        self.api.graph.is_some() && !self.stream.is_null()
    }

    pub fn alloc_bytes(&self, len_bytes: usize) -> Result<HipBuffer> {
        self.make_current()?;
        let alloc_size = len_bytes.max(4);
        let mut ptr: *mut c_void = ptr::null_mut();
        unsafe {
            self.api
                .check((self.api.hip_malloc)(&mut ptr, alloc_size), "hipMalloc")?;
        }
        Ok(HipBuffer {
            api: Arc::clone(&self.api),
            ptr,
            len_bytes,
        })
    }

    pub fn alloc_f32(&self, len_elems: usize) -> Result<HipBuffer> {
        self.alloc_bytes(len_elems * 4)
    }

    pub fn alloc_i32(&self, len_elems: usize) -> Result<HipBuffer> {
        self.alloc_bytes(len_elems * 4)
    }

    pub fn alloc_q8_1(&self, cols: usize) -> Result<HipBuffer> {
        let blocks = cols.div_ceil(32).max(1);
        self.alloc_bytes(blocks * BLOCK_Q8_1_BYTES)
    }

    pub fn upload_bytes(&self, data: &[u8]) -> Result<HipBuffer> {
        let mut buf = self.alloc_bytes(data.len())?;
        buf.upload_bytes(data)?;
        Ok(buf)
    }

    pub fn upload_f32(&self, data: &[f32]) -> Result<HipBuffer> {
        let mut buf = self.alloc_f32(data.len())?;
        buf.upload_f32(data)?;
        Ok(buf)
    }

    pub fn upload_i32(&self, data: &[i32]) -> Result<HipBuffer> {
        let mut buf = self.alloc_i32(data.len())?;
        buf.upload_i32(data)?;
        Ok(buf)
    }

    pub fn upload_f32_async(&self, dst: &HipBuffer, src: &[f32]) -> Result<()> {
        let byte_len = src.len() * 4;
        if byte_len > dst.len_bytes() {
            return Err(RadianError::InvalidShape(format!(
                "HIP async upload {} bytes exceeds capacity {}",
                byte_len,
                dst.len_bytes()
            )));
        }
        if src.is_empty() {
            return Ok(());
        }
        self.make_current()?;
        unsafe {
            if let Some(memcpy_async) = self.api.hip_memcpy_async {
                self.api.check(
                    memcpy_async(
                        dst.device_ptr(),
                        src.as_ptr().cast(),
                        byte_len,
                        HIP_MEMCPY_HOST_TO_DEVICE,
                        self.stream,
                    ),
                    "hipMemcpyAsync(H2D)",
                )
            } else {
                self.api.check(
                    (self.api.hip_memcpy)(
                        dst.device_ptr(),
                        src.as_ptr().cast(),
                        byte_len,
                        HIP_MEMCPY_HOST_TO_DEVICE,
                    ),
                    "hipMemcpy(H2D)",
                )
            }
        }
    }

    pub fn upload_i32_async(&self, dst: &HipBuffer, src: &[i32]) -> Result<()> {
        let byte_len = src.len() * 4;
        if byte_len > dst.len_bytes() {
            return Err(RadianError::InvalidShape(format!(
                "HIP async i32 upload {} bytes exceeds capacity {}",
                byte_len,
                dst.len_bytes()
            )));
        }
        if src.is_empty() {
            return Ok(());
        }
        self.make_current()?;
        unsafe {
            if let Some(memcpy_async) = self.api.hip_memcpy_async {
                self.api.check(
                    memcpy_async(
                        dst.device_ptr(),
                        src.as_ptr().cast(),
                        byte_len,
                        HIP_MEMCPY_HOST_TO_DEVICE,
                        self.stream,
                    ),
                    "hipMemcpyAsync(H2D)",
                )
            } else {
                self.api.check(
                    (self.api.hip_memcpy)(
                        dst.device_ptr(),
                        src.as_ptr().cast(),
                        byte_len,
                        HIP_MEMCPY_HOST_TO_DEVICE,
                    ),
                    "hipMemcpy(H2D)",
                )
            }
        }
    }

    pub fn zero_fill_async(&self, dst: &HipBuffer) -> Result<()> {
        if dst.is_empty() {
            return Ok(());
        }
        self.make_current()?;
        unsafe {
            if let Some(memset_async) = self.api.hip_memset_async {
                self.api.check(
                    memset_async(dst.device_ptr(), 0, dst.len_bytes(), self.stream),
                    "hipMemsetAsync",
                )
            } else {
                self.api.check(
                    (self.api.hip_memset)(dst.device_ptr(), 0, dst.len_bytes()),
                    "hipMemset",
                )
            }
        }
    }

    pub fn sync(&self) -> Result<()> {
        self.make_current()?;
        unsafe {
            if !self.stream.is_null() {
                if let Some(stream_sync) = self.api.hip_stream_synchronize {
                    return self
                        .api
                        .check(stream_sync(self.stream), "hipStreamSynchronize");
                }
            }
            self.api
                .check((self.api.hip_device_synchronize)(), "hipDeviceSynchronize")
        }
    }

    /// Capture all kernel launches executed inside `record` on this context's compute stream
    /// into an executable [`HipGraphHandle`].
    pub fn capture_graph<F>(&self, record: F) -> Result<HipGraphHandle>
    where
        F: FnOnce() -> Result<()>,
    {
        let graph_api = self.api.graph.as_ref().ok_or_else(|| {
            RadianError::BackendUnavailable("HIP Graph API unavailable in libamdhip64.so".into())
        })?;
        if self.stream.is_null() {
            return Err(RadianError::BackendUnavailable(
                "HIP Graph capture requires a non-null compute stream".into(),
            ));
        }

        self.sync()?;
        self.make_current()?;
        unsafe {
            self.api.check(
                (graph_api.stream_begin_capture)(self.stream, HIP_STREAM_CAPTURE_MODE_GLOBAL),
                "hipStreamBeginCapture",
            )?;
        }

        let record_result = record();

        let mut raw_graph: HipGraph = ptr::null_mut();
        let end_res = unsafe {
            self.api.check(
                (graph_api.stream_end_capture)(self.stream, &mut raw_graph),
                "hipStreamEndCapture",
            )
        };

        if let Err(err) = record_result {
            if !raw_graph.is_null() {
                unsafe {
                    let _ = (graph_api.graph_destroy)(raw_graph);
                }
            }
            return Err(err);
        }
        end_res?;

        let mut exec: HipGraphExec = ptr::null_mut();
        let inst_res = unsafe {
            self.api.check(
                (graph_api.graph_instantiate)(
                    &mut exec,
                    raw_graph,
                    ptr::null_mut(),
                    ptr::null_mut(),
                    0,
                ),
                "hipGraphInstantiate",
            )
        };
        unsafe {
            let _ = (graph_api.graph_destroy)(raw_graph);
        }
        inst_res?;

        Ok(HipGraphHandle {
            api: Arc::clone(&self.api),
            exec,
        })
    }

    /// Replay a previously captured [`HipGraphHandle`] on this context's compute stream.
    pub fn launch_graph(&self, graph: &HipGraphHandle) -> Result<()> {
        let graph_api = self.api.graph.as_ref().ok_or_else(|| {
            RadianError::BackendUnavailable("HIP Graph API unavailable in libamdhip64.so".into())
        })?;
        self.make_current()?;
        unsafe {
            self.api.check(
                (graph_api.graph_launch)(graph.exec, self.stream),
                "hipGraphLaunch",
            )
        }
    }

    pub fn rmsnorm(
        &self,
        out: &HipBuffer,
        x: &HipBuffer,
        weight: &HipBuffer,
        n: usize,
        eps: f32,
    ) -> Result<()> {
        let mut p_out = out.device_ptr();
        let mut p_x = x.device_ptr();
        let mut p_w = weight.device_ptr();
        let mut n_i32 = n as c_int;
        let mut eps_f = eps;
        let mut params: [*mut c_void; 5] = [
            ptr::addr_of_mut!(p_out).cast(),
            ptr::addr_of_mut!(p_x).cast(),
            ptr::addr_of_mut!(p_w).cast(),
            ptr::addr_of_mut!(n_i32).cast(),
            ptr::addr_of_mut!(eps_f).cast(),
        ];
        self.launch(self.kernels.rmsnorm_f32, 1, 256, &mut params)
    }

    pub fn head_rmsnorm(
        &self,
        vec: &HipBuffer,
        weight: &HipBuffer,
        num_heads: usize,
        head_dim: usize,
        eps: f32,
    ) -> Result<()> {
        self.head_rmsnorm_offset(vec, 0, weight, 0, num_heads, head_dim, eps)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn head_rmsnorm_offset(
        &self,
        vec: &HipBuffer,
        vec_byte_offset: usize,
        weight: &HipBuffer,
        weight_byte_offset: usize,
        num_heads: usize,
        head_dim: usize,
        eps: f32,
    ) -> Result<()> {
        let mut p_vec = vec.device_ptr_at(vec_byte_offset)?;
        let mut p_w = weight.device_ptr_at(weight_byte_offset)?;
        let mut hd = head_dim as c_int;
        let mut eps_f = eps;
        let mut params: [*mut c_void; 4] = [
            ptr::addr_of_mut!(p_vec).cast(),
            ptr::addr_of_mut!(p_w).cast(),
            ptr::addr_of_mut!(hd).cast(),
            ptr::addr_of_mut!(eps_f).cast(),
        ];
        self.launch(
            self.kernels.head_rmsnorm_f32,
            num_heads as c_uint,
            64,
            &mut params,
        )
    }

    pub fn add_inplace(&self, dst: &HipBuffer, rhs: &HipBuffer, n: usize) -> Result<()> {
        let mut p_dst = dst.device_ptr();
        let mut p_rhs = rhs.device_ptr();
        let mut n_i32 = n as c_int;
        let mut params: [*mut c_void; 3] = [
            ptr::addr_of_mut!(p_dst).cast(),
            ptr::addr_of_mut!(p_rhs).cast(),
            ptr::addr_of_mut!(n_i32).cast(),
        ];
        let grid = (n as c_uint).div_ceil(256);
        self.launch(self.kernels.add_f32, grid, 256, &mut params)
    }

    pub fn axpy_inplace(
        &self,
        dst: &HipBuffer,
        src: &HipBuffer,
        alpha: f32,
        n: usize,
    ) -> Result<()> {
        let mut p_dst = dst.device_ptr();
        let mut p_src = src.device_ptr();
        let mut alpha_f = alpha;
        let mut n_i32 = n as c_int;
        let mut params: [*mut c_void; 4] = [
            ptr::addr_of_mut!(p_dst).cast(),
            ptr::addr_of_mut!(p_src).cast(),
            ptr::addr_of_mut!(alpha_f).cast(),
            ptr::addr_of_mut!(n_i32).cast(),
        ];
        let grid = (n as c_uint).div_ceil(256);
        self.launch(self.kernels.axpy_f32, grid, 256, &mut params)
    }

    pub fn silu_mul_inplace(&self, gate: &HipBuffer, up: &HipBuffer, n: usize) -> Result<()> {
        let mut p_gate = gate.device_ptr();
        let mut p_up = up.device_ptr();
        let mut n_i32 = n as c_int;
        let mut params: [*mut c_void; 3] = [
            ptr::addr_of_mut!(p_gate).cast(),
            ptr::addr_of_mut!(p_up).cast(),
            ptr::addr_of_mut!(n_i32).cast(),
        ];
        let grid = (n as c_uint).div_ceil(256);
        self.launch(self.kernels.silu_mul_f32, grid, 256, &mut params)
    }

    pub fn rope_inplace(
        &self,
        vec: &HipBuffer,
        num_heads: usize,
        head_dim: usize,
        pos: usize,
        rope_theta: f32,
        neox_style: bool,
    ) -> Result<()> {
        let mut p_vec = vec.device_ptr();
        let mut hd = head_dim as c_int;
        let mut pos_i = pos as c_int;
        let mut theta = rope_theta;
        let mut neox = c_int::from(neox_style);
        let mut params: [*mut c_void; 5] = [
            ptr::addr_of_mut!(p_vec).cast(),
            ptr::addr_of_mut!(hd).cast(),
            ptr::addr_of_mut!(pos_i).cast(),
            ptr::addr_of_mut!(theta).cast(),
            ptr::addr_of_mut!(neox).cast(),
        ];
        let block = ((head_dim / 2) as c_uint).clamp(32, 256);
        self.launch(
            self.kernels.rope_f32,
            num_heads as c_uint,
            block,
            &mut params,
        )
    }

    pub fn rope_inplace_dyn(
        &self,
        vec: &HipBuffer,
        num_heads: usize,
        head_dim: usize,
        step_params: &HipBuffer,
        rope_theta: f32,
        neox_style: bool,
    ) -> Result<()> {
        let mut p_vec = vec.device_ptr();
        let mut hd = head_dim as c_int;
        let mut p_step = step_params.device_ptr();
        let mut theta = rope_theta;
        let mut neox = c_int::from(neox_style);
        let mut params: [*mut c_void; 5] = [
            ptr::addr_of_mut!(p_vec).cast(),
            ptr::addr_of_mut!(hd).cast(),
            ptr::addr_of_mut!(p_step).cast(),
            ptr::addr_of_mut!(theta).cast(),
            ptr::addr_of_mut!(neox).cast(),
        ];
        let block = ((head_dim / 2) as c_uint).clamp(32, 256);
        self.launch(
            self.kernels.rope_dyn_f32,
            num_heads as c_uint,
            block,
            &mut params,
        )
    }

    pub fn kv_store(
        &self,
        k_cache: &HipBuffer,
        v_cache: &HipBuffer,
        k: &HipBuffer,
        v: &HipBuffer,
        pos: usize,
        kv_dim: usize,
    ) -> Result<()> {
        let mut p_kc = k_cache.device_ptr();
        let mut p_vc = v_cache.device_ptr();
        let mut p_k = k.device_ptr();
        let mut p_v = v.device_ptr();
        let mut pos_i = pos as c_int;
        let mut dim_i = kv_dim as c_int;
        let mut params: [*mut c_void; 6] = [
            ptr::addr_of_mut!(p_kc).cast(),
            ptr::addr_of_mut!(p_vc).cast(),
            ptr::addr_of_mut!(p_k).cast(),
            ptr::addr_of_mut!(p_v).cast(),
            ptr::addr_of_mut!(pos_i).cast(),
            ptr::addr_of_mut!(dim_i).cast(),
        ];
        let grid = (kv_dim as c_uint).div_ceil(256);
        self.launch(self.kernels.kv_store_f32, grid, 256, &mut params)
    }

    pub fn kv_store_dyn(
        &self,
        k_cache: &HipBuffer,
        v_cache: &HipBuffer,
        k: &HipBuffer,
        v: &HipBuffer,
        step_params: &HipBuffer,
        kv_dim: usize,
    ) -> Result<()> {
        let mut p_kc = k_cache.device_ptr();
        let mut p_vc = v_cache.device_ptr();
        let mut p_k = k.device_ptr();
        let mut p_v = v.device_ptr();
        let mut p_step = step_params.device_ptr();
        let mut dim_i = kv_dim as c_int;
        let mut params: [*mut c_void; 6] = [
            ptr::addr_of_mut!(p_kc).cast(),
            ptr::addr_of_mut!(p_vc).cast(),
            ptr::addr_of_mut!(p_k).cast(),
            ptr::addr_of_mut!(p_v).cast(),
            ptr::addr_of_mut!(p_step).cast(),
            ptr::addr_of_mut!(dim_i).cast(),
        ];
        let grid = (kv_dim as c_uint).div_ceil(256);
        self.launch(self.kernels.kv_store_dyn_f32, grid, 256, &mut params)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gqa_decode(
        &self,
        out: &HipBuffer,
        q: &HipBuffer,
        k_cache: &HipBuffer,
        v_cache: &HipBuffer,
        seq_len: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
    ) -> Result<()> {
        let mut p_out = out.device_ptr();
        let mut p_q = q.device_ptr();
        let mut p_kc = k_cache.device_ptr();
        let mut p_vc = v_cache.device_ptr();
        let mut seq_i = seq_len as c_int;
        let mut qh_i = num_q_heads as c_int;
        let mut kvh_i = num_kv_heads as c_int;
        let mut hd_i = head_dim as c_int;
        let mut params: [*mut c_void; 8] = [
            ptr::addr_of_mut!(p_out).cast(),
            ptr::addr_of_mut!(p_q).cast(),
            ptr::addr_of_mut!(p_kc).cast(),
            ptr::addr_of_mut!(p_vc).cast(),
            ptr::addr_of_mut!(seq_i).cast(),
            ptr::addr_of_mut!(qh_i).cast(),
            ptr::addr_of_mut!(kvh_i).cast(),
            ptr::addr_of_mut!(hd_i).cast(),
        ];
        self.launch(
            self.kernels.gqa_decode_f32,
            num_q_heads as c_uint,
            128,
            &mut params,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gqa_decode_dyn(
        &self,
        out: &HipBuffer,
        q: &HipBuffer,
        k_cache: &HipBuffer,
        v_cache: &HipBuffer,
        step_params: &HipBuffer,
        num_q_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
    ) -> Result<()> {
        let mut p_out = out.device_ptr();
        let mut p_q = q.device_ptr();
        let mut p_kc = k_cache.device_ptr();
        let mut p_vc = v_cache.device_ptr();
        let mut p_step = step_params.device_ptr();
        let mut qh_i = num_q_heads as c_int;
        let mut kvh_i = num_kv_heads as c_int;
        let mut hd_i = head_dim as c_int;
        let mut params: [*mut c_void; 8] = [
            ptr::addr_of_mut!(p_out).cast(),
            ptr::addr_of_mut!(p_q).cast(),
            ptr::addr_of_mut!(p_kc).cast(),
            ptr::addr_of_mut!(p_vc).cast(),
            ptr::addr_of_mut!(p_step).cast(),
            ptr::addr_of_mut!(qh_i).cast(),
            ptr::addr_of_mut!(kvh_i).cast(),
            ptr::addr_of_mut!(hd_i).cast(),
        ];
        self.launch(
            self.kernels.gqa_decode_dyn_f32,
            num_q_heads as c_uint,
            128,
            &mut params,
        )
    }

    pub fn gemv_quant(
        &self,
        out: &HipBuffer,
        weights: &HipBuffer,
        ggml_type: GgmlType,
        rows: usize,
        cols: usize,
        x: &HipBuffer,
    ) -> Result<()> {
        self.gemv_quant_offset(out, weights, 0, ggml_type, rows, cols, x)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemv_quant_offset(
        &self,
        out: &HipBuffer,
        weights: &HipBuffer,
        weight_byte_offset: usize,
        ggml_type: GgmlType,
        rows: usize,
        cols: usize,
        x: &HipBuffer,
    ) -> Result<()> {
        self.gemv_quant_io_offset(
            out,
            0,
            weights,
            weight_byte_offset,
            ggml_type,
            rows,
            cols,
            x,
            0,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gemv_quant_io_offset(
        &self,
        out: &HipBuffer,
        out_byte_offset: usize,
        weights: &HipBuffer,
        weight_byte_offset: usize,
        ggml_type: GgmlType,
        rows: usize,
        cols: usize,
        x: &HipBuffer,
        x_byte_offset: usize,
    ) -> Result<()> {
        let func = match ggml_type {
            GgmlType::F32 => self.kernels.gemv_f32,
            GgmlType::F16 => self.kernels.gemv_f16,
            GgmlType::BF16 => self.kernels.gemv_bf16,
            GgmlType::Q4_0 => self.kernels.gemv_q4_0,
            GgmlType::Q5_0 => self.kernels.gemv_q5_0,
            GgmlType::Q8_0 => self.kernels.gemv_q8_0,
            GgmlType::Q4K => self.kernels.gemv_q4_k,
            GgmlType::Q5K => self.kernels.gemv_q5_k,
            GgmlType::Q6K => self.kernels.gemv_q6_k,
            other => {
                return Err(RadianError::UnsupportedArch(format!(
                    "HIP GEMV kernel not yet implemented for {other}"
                )));
            }
        };

        let mut p_out = out.device_ptr_at(out_byte_offset)?;
        let mut p_w = weights.device_ptr_at(weight_byte_offset)?;
        let mut p_x = x.device_ptr_at(x_byte_offset)?;
        let mut rows_i = rows as c_int;
        let mut cols_i = cols as c_int;
        let mut params: [*mut c_void; 5] = [
            ptr::addr_of_mut!(p_out).cast(),
            ptr::addr_of_mut!(p_w).cast(),
            ptr::addr_of_mut!(p_x).cast(),
            ptr::addr_of_mut!(rows_i).cast(),
            ptr::addr_of_mut!(cols_i).cast(),
        ];
        let grid = (rows as c_uint).div_ceil(4);
        self.launch(func, grid, 128, &mut params)
    }

    /// Quantize FP32 activation vector `x[cols]` into `BlockQ8_1[cols / 32]` for `dot4` GEMV.
    pub fn quantize_q8_1(&self, out_q8: &HipBuffer, x: &HipBuffer, cols: usize) -> Result<()> {
        if cols % 32 != 0 {
            return Err(RadianError::InvalidShape(format!(
                "quantize_q8_1 requires cols ({cols}) divisible by 32"
            )));
        }
        let mut p_out = out_q8.device_ptr();
        let mut p_x = x.device_ptr();
        let mut cols_i = cols as c_int;
        let mut params: [*mut c_void; 3] = [
            ptr::addr_of_mut!(p_out).cast(),
            ptr::addr_of_mut!(p_x).cast(),
            ptr::addr_of_mut!(cols_i).cast(),
        ];
        self.launch(
            self.kernels.quantize_q8_1_f32,
            (cols / 32) as c_uint,
            32,
            &mut params,
        )
    }

    /// RDNA 2/3/4 `dot4` GEMV using pre-quantized `BlockQ8_1` activations (`Q4_0` and `Q4_K`).
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_dot4_offset(
        &self,
        out: &HipBuffer,
        weights: &HipBuffer,
        weight_byte_offset: usize,
        ggml_type: GgmlType,
        rows: usize,
        cols: usize,
        x_q8: &HipBuffer,
    ) -> Result<()> {
        let func = match ggml_type {
            GgmlType::Q4_0 => self.kernels.gemv_q4_0_dot4,
            GgmlType::Q4K => self.kernels.gemv_q4_k_dot4,
            other => {
                return Err(RadianError::UnsupportedArch(format!(
                    "HIP dot4 GEMV not supported for {other} (use gemv_quant_offset)"
                )));
            }
        };
        let mut p_out = out.device_ptr();
        let mut p_w = weights.device_ptr_at(weight_byte_offset)?;
        let mut p_x = x_q8.device_ptr();
        let mut rows_i = rows as c_int;
        let mut cols_i = cols as c_int;
        let mut params: [*mut c_void; 5] = [
            ptr::addr_of_mut!(p_out).cast(),
            ptr::addr_of_mut!(p_w).cast(),
            ptr::addr_of_mut!(p_x).cast(),
            ptr::addr_of_mut!(rows_i).cast(),
            ptr::addr_of_mut!(cols_i).cast(),
        ];
        let grid = (rows as c_uint).div_ceil(4);
        self.launch(func, grid, 128, &mut params)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn deltanet_step(
        &self,
        state: &HipBuffer,
        out: &HipBuffer,
        q: &HipBuffer,
        k: &HipBuffer,
        v: &HipBuffer,
        dk: usize,
        dv: usize,
        decay: f32,
        beta: f32,
    ) -> Result<()> {
        let mut p_state = state.device_ptr();
        let mut p_out = out.device_ptr();
        let mut p_q = q.device_ptr();
        let mut p_k = k.device_ptr();
        let mut p_v = v.device_ptr();
        let mut dk_i = dk as c_int;
        let mut dv_i = dv as c_int;
        let mut decay_f = decay;
        let mut beta_f = beta;
        let mut params: [*mut c_void; 9] = [
            ptr::addr_of_mut!(p_state).cast(),
            ptr::addr_of_mut!(p_out).cast(),
            ptr::addr_of_mut!(p_q).cast(),
            ptr::addr_of_mut!(p_k).cast(),
            ptr::addr_of_mut!(p_v).cast(),
            ptr::addr_of_mut!(dk_i).cast(),
            ptr::addr_of_mut!(dv_i).cast(),
            ptr::addr_of_mut!(decay_f).cast(),
            ptr::addr_of_mut!(beta_f).cast(),
        ];
        let grid = (dv as c_uint).div_ceil(128);
        self.launch(self.kernels.deltanet_step_f32, grid, 128, &mut params)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn causal_conv1d_step(
        &self,
        out: &HipBuffer,
        conv_state: &HipBuffer,
        x: &HipBuffer,
        weight: &HipBuffer,
        bias: Option<&HipBuffer>,
        channels: usize,
        kernel_size: usize,
        apply_silu: bool,
    ) -> Result<()> {
        let mut p_out = out.device_ptr();
        let mut p_state = conv_state.device_ptr();
        let mut p_x = x.device_ptr();
        let mut p_w = weight.device_ptr();
        let mut p_bias = bias.map_or(ptr::null_mut(), HipBuffer::device_ptr);
        let mut ch_i = channels as c_int;
        let mut k_i = kernel_size as c_int;
        let mut silu_i = c_int::from(apply_silu);
        let mut params: [*mut c_void; 8] = [
            ptr::addr_of_mut!(p_out).cast(),
            ptr::addr_of_mut!(p_state).cast(),
            ptr::addr_of_mut!(p_x).cast(),
            ptr::addr_of_mut!(p_w).cast(),
            ptr::addr_of_mut!(p_bias).cast(),
            ptr::addr_of_mut!(ch_i).cast(),
            ptr::addr_of_mut!(k_i).cast(),
            ptr::addr_of_mut!(silu_i).cast(),
        ];
        let grid = (channels as c_uint).div_ceil(256);
        self.launch(self.kernels.causal_conv1d_step_f32, grid, 256, &mut params)
    }

    pub fn l2_norm_heads(
        &self,
        vec: &HipBuffer,
        num_heads: usize,
        head_dim: usize,
        eps: f32,
        scale: f32,
    ) -> Result<()> {
        let mut p_vec = vec.device_ptr();
        let mut hd_i = head_dim as c_int;
        let mut eps_f = eps;
        let mut scale_f = scale;
        let mut params: [*mut c_void; 4] = [
            ptr::addr_of_mut!(p_vec).cast(),
            ptr::addr_of_mut!(hd_i).cast(),
            ptr::addr_of_mut!(eps_f).cast(),
            ptr::addr_of_mut!(scale_f).cast(),
        ];
        self.launch(
            self.kernels.l2_norm_heads_f32,
            num_heads as c_uint,
            64,
            &mut params,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn deltanet_multihead_step(
        &self,
        states: &HipBuffer,
        out: &HipBuffer,
        q: &HipBuffer,
        k: &HipBuffer,
        v: &HipBuffer,
        decays: &HipBuffer,
        betas: &HipBuffer,
        num_heads: usize,
        dk: usize,
        dv: usize,
    ) -> Result<()> {
        let mut p_states = states.device_ptr();
        let mut p_out = out.device_ptr();
        let mut p_q = q.device_ptr();
        let mut p_k = k.device_ptr();
        let mut p_v = v.device_ptr();
        let mut p_dec = decays.device_ptr();
        let mut p_beta = betas.device_ptr();
        let mut dk_i = dk as c_int;
        let mut dv_i = dv as c_int;
        let mut params: [*mut c_void; 9] = [
            ptr::addr_of_mut!(p_states).cast(),
            ptr::addr_of_mut!(p_out).cast(),
            ptr::addr_of_mut!(p_q).cast(),
            ptr::addr_of_mut!(p_k).cast(),
            ptr::addr_of_mut!(p_v).cast(),
            ptr::addr_of_mut!(p_dec).cast(),
            ptr::addr_of_mut!(p_beta).cast(),
            ptr::addr_of_mut!(dk_i).cast(),
            ptr::addr_of_mut!(dv_i).cast(),
        ];
        self.launch(
            self.kernels.deltanet_multihead_step_f32,
            num_heads as c_uint,
            128,
            &mut params,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gated_rmsnorm(
        &self,
        out: &HipBuffer,
        x: &HipBuffer,
        gate: &HipBuffer,
        weight: &HipBuffer,
        num_heads: usize,
        head_dim: usize,
        eps: f32,
        shared_head_weight: bool,
    ) -> Result<()> {
        let mut p_out = out.device_ptr();
        let mut p_x = x.device_ptr();
        let mut p_gate = gate.device_ptr();
        let mut p_w = weight.device_ptr();
        let mut hd_i = head_dim as c_int;
        let mut eps_f = eps;
        let mut shared_i = c_int::from(shared_head_weight);
        let mut params: [*mut c_void; 7] = [
            ptr::addr_of_mut!(p_out).cast(),
            ptr::addr_of_mut!(p_x).cast(),
            ptr::addr_of_mut!(p_gate).cast(),
            ptr::addr_of_mut!(p_w).cast(),
            ptr::addr_of_mut!(hd_i).cast(),
            ptr::addr_of_mut!(eps_f).cast(),
            ptr::addr_of_mut!(shared_i).cast(),
        ];
        self.launch(
            self.kernels.gated_rmsnorm_f32,
            num_heads as c_uint,
            64,
            &mut params,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_topk(
        &self,
        out_indices: &HipBuffer,
        out_weights: &HipBuffer,
        logits: &HipBuffer,
        num_experts: usize,
        top_k: usize,
        sigmoid_mode: bool,
        renormalize: bool,
    ) -> Result<()> {
        let mut p_idx = out_indices.device_ptr();
        let mut p_w = out_weights.device_ptr();
        let mut p_logits = logits.device_ptr();
        let mut n_exp = num_experts as c_int;
        let mut k_i = top_k as c_int;
        let mut sig_i = c_int::from(sigmoid_mode);
        let mut renorm_i = c_int::from(renormalize);
        let mut params: [*mut c_void; 7] = [
            ptr::addr_of_mut!(p_idx).cast(),
            ptr::addr_of_mut!(p_w).cast(),
            ptr::addr_of_mut!(p_logits).cast(),
            ptr::addr_of_mut!(n_exp).cast(),
            ptr::addr_of_mut!(k_i).cast(),
            ptr::addr_of_mut!(sig_i).cast(),
            ptr::addr_of_mut!(renorm_i).cast(),
        ];
        self.launch(self.kernels.moe_topk_f32, 1, 256, &mut params)
    }

    /// Compute per-head Gated DeltaNet decay and beta scalars on GPU.
    #[allow(clippy::too_many_arguments)]
    pub fn deltanet_prep_gates(
        &self,
        out_decays: &HipBuffer,
        out_betas: &HipBuffer,
        alpha_raw: &HipBuffer,
        beta_raw: &HipBuffer,
        a_log: &HipBuffer,
        dt_bias: &HipBuffer,
        num_heads: usize,
    ) -> Result<()> {
        let mut p_dec = out_decays.device_ptr();
        let mut p_beta = out_betas.device_ptr();
        let mut p_a = alpha_raw.device_ptr();
        let mut p_b = beta_raw.device_ptr();
        let mut p_alog = a_log.device_ptr();
        let mut p_dt = dt_bias.device_ptr();
        let mut nh = num_heads as c_int;
        let mut params: [*mut c_void; 7] = [
            ptr::addr_of_mut!(p_dec).cast(),
            ptr::addr_of_mut!(p_beta).cast(),
            ptr::addr_of_mut!(p_a).cast(),
            ptr::addr_of_mut!(p_b).cast(),
            ptr::addr_of_mut!(p_alog).cast(),
            ptr::addr_of_mut!(p_dt).cast(),
            ptr::addr_of_mut!(nh).cast(),
        ];
        let grid = (num_heads as c_uint).div_ceil(256);
        self.launch(self.kernels.deltanet_prep_gates_f32, grid, 256, &mut params)
    }

    pub fn split_qkv(
        &self,
        q: &HipBuffer,
        k: &HipBuffer,
        v: &HipBuffer,
        qkv: &HipBuffer,
        qk_dim: usize,
        v_dim: usize,
    ) -> Result<()> {
        let mut p_q = q.device_ptr();
        let mut p_k = k.device_ptr();
        let mut p_v = v.device_ptr();
        let mut p_qkv = qkv.device_ptr();
        let mut qk_i = qk_dim as c_int;
        let mut v_i = v_dim as c_int;
        let mut params: [*mut c_void; 6] = [
            ptr::addr_of_mut!(p_q).cast(),
            ptr::addr_of_mut!(p_k).cast(),
            ptr::addr_of_mut!(p_v).cast(),
            ptr::addr_of_mut!(p_qkv).cast(),
            ptr::addr_of_mut!(qk_i).cast(),
            ptr::addr_of_mut!(v_i).cast(),
        ];
        let total = (2 * qk_dim + v_dim) as c_uint;
        self.launch(
            self.kernels.split_qkv_f32,
            total.div_ceil(256),
            256,
            &mut params,
        )
    }

    /// Fused shared-expert sigmoid gate: `dst[i] += sigmoid(dot(x, gate_w)) * src[i]`.
    pub fn sigmoid_gate_axpy(
        &self,
        dst: &HipBuffer,
        src: &HipBuffer,
        x: &HipBuffer,
        gate_w: &HipBuffer,
        n: usize,
    ) -> Result<()> {
        let mut p_dst = dst.device_ptr();
        let mut p_src = src.device_ptr();
        let mut p_x = x.device_ptr();
        let mut p_gw = gate_w.device_ptr();
        let mut n_i = n as c_int;
        let mut params: [*mut c_void; 5] = [
            ptr::addr_of_mut!(p_dst).cast(),
            ptr::addr_of_mut!(p_src).cast(),
            ptr::addr_of_mut!(p_x).cast(),
            ptr::addr_of_mut!(p_gw).cast(),
            ptr::addr_of_mut!(n_i).cast(),
        ];
        self.launch(self.kernels.sigmoid_gate_axpy_f32, 1, 256, &mut params)
    }

    /// Batched row-wise RMSNorm for `n_tokens` contiguous vectors of length `n`.
    pub fn rmsnorm_rows(
        &self,
        out: &HipBuffer,
        x: &HipBuffer,
        weight: &HipBuffer,
        n_tokens: usize,
        n: usize,
        eps: f32,
    ) -> Result<()> {
        if n_tokens == 0 {
            return Ok(());
        }
        let mut p_out = out.device_ptr();
        let mut p_x = x.device_ptr();
        let mut p_w = weight.device_ptr();
        let mut n_i = n as c_int;
        let mut eps_f = eps;
        let mut params: [*mut c_void; 5] = [
            ptr::addr_of_mut!(p_out).cast(),
            ptr::addr_of_mut!(p_x).cast(),
            ptr::addr_of_mut!(p_w).cast(),
            ptr::addr_of_mut!(n_i).cast(),
            ptr::addr_of_mut!(eps_f).cast(),
        ];
        self.launch(
            self.kernels.rmsnorm_rows_f32,
            n_tokens as c_uint,
            256,
            &mut params,
        )
    }

    /// Batched prefill GEMM: `out[t, r] = sum_k w[r, k] * x[t, k]`.
    ///
    /// Uses 32x32 LDS-tiled GEMM for `F32`/`F16`, 8-token register-blocked Wave32 GEMM for
    /// `Q4_0`/`Q8_0`/`Q4K`, and falls back to per-token `gemv_quant_io_offset` for other dtypes.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_quant(
        &self,
        out: &HipBuffer,
        weights: &HipBuffer,
        ggml_type: GgmlType,
        m_rows: usize,
        n_tokens: usize,
        k_cols: usize,
        x: &HipBuffer,
    ) -> Result<()> {
        if n_tokens == 0 || m_rows == 0 {
            return Ok(());
        }
        if n_tokens == 1 {
            return self.gemv_quant(out, weights, ggml_type, m_rows, k_cols, x);
        }

        match ggml_type {
            GgmlType::F32 | GgmlType::F16 => {
                let func = if ggml_type == GgmlType::F32 {
                    self.kernels.gemm_f32
                } else {
                    self.kernels.gemm_f16
                };
                let mut p_out = out.device_ptr();
                let mut p_w = weights.device_ptr();
                let mut p_x = x.device_ptr();
                let mut m_i = m_rows as c_int;
                let mut n_i = n_tokens as c_int;
                let mut k_i = k_cols as c_int;
                let mut params: [*mut c_void; 6] = [
                    ptr::addr_of_mut!(p_out).cast(),
                    ptr::addr_of_mut!(p_w).cast(),
                    ptr::addr_of_mut!(p_x).cast(),
                    ptr::addr_of_mut!(m_i).cast(),
                    ptr::addr_of_mut!(n_i).cast(),
                    ptr::addr_of_mut!(k_i).cast(),
                ];
                self.launch_2d(
                    func,
                    (m_rows as c_uint).div_ceil(32),
                    (n_tokens as c_uint).div_ceil(32),
                    16,
                    16,
                    &mut params,
                )
            }
            GgmlType::Q4_0 | GgmlType::Q8_0 | GgmlType::Q4K => {
                let func = match ggml_type {
                    GgmlType::Q4_0 => self.kernels.gemm_q4_0,
                    GgmlType::Q8_0 => self.kernels.gemm_q8_0,
                    GgmlType::Q4K => self.kernels.gemm_q4_k,
                    _ => unreachable!(),
                };
                let mut p_out = out.device_ptr();
                let mut p_w = weights.device_ptr();
                let mut p_x = x.device_ptr();
                let mut m_i = m_rows as c_int;
                let mut n_i = n_tokens as c_int;
                let mut k_i = k_cols as c_int;
                let mut params: [*mut c_void; 6] = [
                    ptr::addr_of_mut!(p_out).cast(),
                    ptr::addr_of_mut!(p_w).cast(),
                    ptr::addr_of_mut!(p_x).cast(),
                    ptr::addr_of_mut!(m_i).cast(),
                    ptr::addr_of_mut!(n_i).cast(),
                    ptr::addr_of_mut!(k_i).cast(),
                ];
                self.launch_2d(
                    func,
                    (m_rows as c_uint).div_ceil(4),
                    (n_tokens as c_uint).div_ceil(8),
                    128,
                    1,
                    &mut params,
                )
            }
            _ => {
                for t in 0..n_tokens {
                    self.gemv_quant_io_offset(
                        out,
                        t * m_rows * 4,
                        weights,
                        0,
                        ggml_type,
                        m_rows,
                        k_cols,
                        x,
                        t * k_cols * 4,
                    )?;
                }
                Ok(())
            }
        }
    }

    pub fn transpose_thd_to_htd(
        &self,
        dst: &HipBuffer,
        src: &HipBuffer,
        seq_len: usize,
        num_heads: usize,
        head_dim: usize,
    ) -> Result<()> {
        let mut p_dst = dst.device_ptr();
        let mut p_src = src.device_ptr();
        let mut t_i = seq_len as c_int;
        let mut h_i = num_heads as c_int;
        let mut d_i = head_dim as c_int;
        let mut params: [*mut c_void; 5] = [
            ptr::addr_of_mut!(p_dst).cast(),
            ptr::addr_of_mut!(p_src).cast(),
            ptr::addr_of_mut!(t_i).cast(),
            ptr::addr_of_mut!(h_i).cast(),
            ptr::addr_of_mut!(d_i).cast(),
        ];
        let total = (seq_len * num_heads * head_dim) as c_uint;
        self.launch(
            self.kernels.transpose_thd_to_htd_f32,
            total.div_ceil(256),
            256,
            &mut params,
        )
    }

    pub fn transpose_htd_to_thd(
        &self,
        dst: &HipBuffer,
        src: &HipBuffer,
        seq_len: usize,
        num_heads: usize,
        head_dim: usize,
    ) -> Result<()> {
        let mut p_dst = dst.device_ptr();
        let mut p_src = src.device_ptr();
        let mut t_i = seq_len as c_int;
        let mut h_i = num_heads as c_int;
        let mut d_i = head_dim as c_int;
        let mut params: [*mut c_void; 5] = [
            ptr::addr_of_mut!(p_dst).cast(),
            ptr::addr_of_mut!(p_src).cast(),
            ptr::addr_of_mut!(t_i).cast(),
            ptr::addr_of_mut!(h_i).cast(),
            ptr::addr_of_mut!(d_i).cast(),
        ];
        let total = (seq_len * num_heads * head_dim) as c_uint;
        self.launch(
            self.kernels.transpose_htd_to_thd_f32,
            total.div_ceil(256),
            256,
            &mut params,
        )
    }

    /// Multi-head chunkwise WY Gated DeltaNet prefill (`chunk_size <= 64`, head-major layout).
    #[allow(clippy::too_many_arguments)]
    pub fn deltanet_chunk_prefill(
        &self,
        states: &HipBuffer,
        out: &HipBuffer,
        q: &HipBuffer,
        k: &HipBuffer,
        v: &HipBuffer,
        decays: &HipBuffer,
        betas: &HipBuffer,
        workspace: &HipBuffer,
        num_heads: usize,
        seq_len: usize,
        dk: usize,
        dv: usize,
        chunk_size: usize,
    ) -> Result<()> {
        let eff_chunk = chunk_size.clamp(1, 64);
        let needed = deltanet_chunk_prefill_workspace_elems(num_heads, dk, dv, eff_chunk) * 4;
        if workspace.len_bytes() < needed {
            return Err(RadianError::InvalidShape(format!(
                "deltanet_chunk_prefill workspace {} bytes < required {needed} bytes",
                workspace.len_bytes()
            )));
        }
        let mut p_s = states.device_ptr();
        let mut p_out = out.device_ptr();
        let mut p_q = q.device_ptr();
        let mut p_k = k.device_ptr();
        let mut p_v = v.device_ptr();
        let mut p_dec = decays.device_ptr();
        let mut p_beta = betas.device_ptr();
        let mut p_ws = workspace.device_ptr();
        let mut seq_i = seq_len as c_int;
        let mut dk_i = dk as c_int;
        let mut dv_i = dv as c_int;
        let mut c_i = eff_chunk as c_int;
        let mut params: [*mut c_void; 12] = [
            ptr::addr_of_mut!(p_s).cast(),
            ptr::addr_of_mut!(p_out).cast(),
            ptr::addr_of_mut!(p_q).cast(),
            ptr::addr_of_mut!(p_k).cast(),
            ptr::addr_of_mut!(p_v).cast(),
            ptr::addr_of_mut!(p_dec).cast(),
            ptr::addr_of_mut!(p_beta).cast(),
            ptr::addr_of_mut!(p_ws).cast(),
            ptr::addr_of_mut!(seq_i).cast(),
            ptr::addr_of_mut!(dk_i).cast(),
            ptr::addr_of_mut!(dv_i).cast(),
            ptr::addr_of_mut!(c_i).cast(),
        ];
        self.launch(
            self.kernels.deltanet_chunk_wy_f32,
            num_heads as c_uint,
            128,
            &mut params,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rope_strided_inplace_dyn(
        &self,
        vec: &HipBuffer,
        num_heads: usize,
        head_stride: usize,
        offset: usize,
        rope_dim: usize,
        step_params: &HipBuffer,
        rope_theta: f32,
        neox_style: bool,
    ) -> Result<()> {
        if rope_dim == 0 {
            return Ok(());
        }
        let mut p_vec = vec.device_ptr();
        let mut stride_i = head_stride as c_int;
        let mut off_i = offset as c_int;
        let mut rdim_i = rope_dim as c_int;
        let mut p_step = step_params.device_ptr();
        let mut theta = rope_theta;
        let mut neox = c_int::from(neox_style);
        let mut params: [*mut c_void; 7] = [
            ptr::addr_of_mut!(p_vec).cast(),
            ptr::addr_of_mut!(stride_i).cast(),
            ptr::addr_of_mut!(off_i).cast(),
            ptr::addr_of_mut!(rdim_i).cast(),
            ptr::addr_of_mut!(p_step).cast(),
            ptr::addr_of_mut!(theta).cast(),
            ptr::addr_of_mut!(neox).cast(),
        ];
        let block = ((rope_dim / 2) as c_uint).clamp(32, 256);
        self.launch(
            self.kernels.rope_strided_dyn_f32,
            num_heads as c_uint,
            block,
            &mut params,
        )
    }

    pub fn mla_split_kv_a(
        &self,
        c_kv: &HipBuffer,
        k_pe: &HipBuffer,
        kv_a: &HipBuffer,
        kv_lora_rank: usize,
        d_rope: usize,
    ) -> Result<()> {
        let mut p_c = c_kv.device_ptr();
        let mut p_k = k_pe.device_ptr();
        let mut p_in = kv_a.device_ptr();
        let mut rank_i = kv_lora_rank as c_int;
        let mut rope_i = d_rope as c_int;
        let mut params: [*mut c_void; 5] = [
            ptr::addr_of_mut!(p_c).cast(),
            ptr::addr_of_mut!(p_k).cast(),
            ptr::addr_of_mut!(p_in).cast(),
            ptr::addr_of_mut!(rank_i).cast(),
            ptr::addr_of_mut!(rope_i).cast(),
        ];
        let total = (kv_lora_rank + d_rope) as c_uint;
        self.launch(
            self.kernels.mla_split_kv_a_f32,
            total.div_ceil(256),
            256,
            &mut params,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mla_kv_store_dyn(
        &self,
        ckv_cache: &HipBuffer,
        kpe_cache: &HipBuffer,
        c_kv: &HipBuffer,
        k_pe: &HipBuffer,
        step_params: &HipBuffer,
        kv_lora_rank: usize,
        d_rope: usize,
    ) -> Result<()> {
        let mut p_cc = ckv_cache.device_ptr();
        let mut p_kc = kpe_cache.device_ptr();
        let mut p_c = c_kv.device_ptr();
        let mut p_k = k_pe.device_ptr();
        let mut p_step = step_params.device_ptr();
        let mut rank_i = kv_lora_rank as c_int;
        let mut rope_i = d_rope as c_int;
        let mut params: [*mut c_void; 7] = [
            ptr::addr_of_mut!(p_cc).cast(),
            ptr::addr_of_mut!(p_kc).cast(),
            ptr::addr_of_mut!(p_c).cast(),
            ptr::addr_of_mut!(p_k).cast(),
            ptr::addr_of_mut!(p_step).cast(),
            ptr::addr_of_mut!(rank_i).cast(),
            ptr::addr_of_mut!(rope_i).cast(),
        ];
        let total = (kv_lora_rank + d_rope) as c_uint;
        self.launch(
            self.kernels.mla_kv_store_dyn_f32,
            total.div_ceil(256),
            256,
            &mut params,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mla_q_absorb(
        &self,
        out_q_abs: &HipBuffer,
        q: &HipBuffer,
        w_uk_t: &HipBuffer,
        num_heads: usize,
        d_nope: usize,
        d_rope: usize,
        kv_lora_rank: usize,
    ) -> Result<()> {
        let mut p_out = out_q_abs.device_ptr();
        let mut p_q = q.device_ptr();
        let mut p_w = w_uk_t.device_ptr();
        let mut dn_i = d_nope as c_int;
        let mut dr_i = d_rope as c_int;
        let mut rank_i = kv_lora_rank as c_int;
        let mut params: [*mut c_void; 6] = [
            ptr::addr_of_mut!(p_out).cast(),
            ptr::addr_of_mut!(p_q).cast(),
            ptr::addr_of_mut!(p_w).cast(),
            ptr::addr_of_mut!(dn_i).cast(),
            ptr::addr_of_mut!(dr_i).cast(),
            ptr::addr_of_mut!(rank_i).cast(),
        ];
        self.launch_2d(
            self.kernels.mla_q_absorb_f32,
            (kv_lora_rank as c_uint).div_ceil(4),
            num_heads as c_uint,
            128,
            1,
            &mut params,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn mla_decode_dyn(
        &self,
        out_latent: &HipBuffer,
        q_abs: &HipBuffer,
        q: &HipBuffer,
        ckv_cache: &HipBuffer,
        kpe_cache: &HipBuffer,
        step_params: &HipBuffer,
        num_heads: usize,
        d_nope: usize,
        d_rope: usize,
        kv_lora_rank: usize,
        scale: f32,
    ) -> Result<()> {
        let mut p_out = out_latent.device_ptr();
        let mut p_qa = q_abs.device_ptr();
        let mut p_q = q.device_ptr();
        let mut p_cc = ckv_cache.device_ptr();
        let mut p_kc = kpe_cache.device_ptr();
        let mut p_step = step_params.device_ptr();
        let mut dn_i = d_nope as c_int;
        let mut dr_i = d_rope as c_int;
        let mut rank_i = kv_lora_rank as c_int;
        let mut scale_f = scale;
        let mut params: [*mut c_void; 10] = [
            ptr::addr_of_mut!(p_out).cast(),
            ptr::addr_of_mut!(p_qa).cast(),
            ptr::addr_of_mut!(p_q).cast(),
            ptr::addr_of_mut!(p_cc).cast(),
            ptr::addr_of_mut!(p_kc).cast(),
            ptr::addr_of_mut!(p_step).cast(),
            ptr::addr_of_mut!(dn_i).cast(),
            ptr::addr_of_mut!(dr_i).cast(),
            ptr::addr_of_mut!(rank_i).cast(),
            ptr::addr_of_mut!(scale_f).cast(),
        ];
        self.launch(
            self.kernels.mla_decode_dyn_f32,
            num_heads as c_uint,
            128,
            &mut params,
        )
    }

    pub fn add_inplace_offset(
        &self,
        dst: &HipBuffer,
        dst_byte_offset: usize,
        rhs: &HipBuffer,
        n: usize,
    ) -> Result<()> {
        let mut p_dst = dst.device_ptr_at(dst_byte_offset)?;
        let mut p_rhs = rhs.device_ptr();
        let mut n_i = n as c_int;
        let mut params: [*mut c_void; 3] = [
            ptr::addr_of_mut!(p_dst).cast(),
            ptr::addr_of_mut!(p_rhs).cast(),
            ptr::addr_of_mut!(n_i).cast(),
        ];
        self.launch(
            self.kernels.add_f32,
            (n as c_uint).div_ceil(256),
            256,
            &mut params,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rope_inplace_offset(
        &self,
        vec: &HipBuffer,
        vec_byte_offset: usize,
        num_heads: usize,
        head_dim: usize,
        pos: usize,
        rope_theta: f32,
        neox_style: bool,
    ) -> Result<()> {
        let mut p_vec = vec.device_ptr_at(vec_byte_offset)?;
        let mut hd = head_dim as c_int;
        let mut pos_i = pos as c_int;
        let mut theta = rope_theta;
        let mut neox = c_int::from(neox_style);
        let mut params: [*mut c_void; 5] = [
            ptr::addr_of_mut!(p_vec).cast(),
            ptr::addr_of_mut!(hd).cast(),
            ptr::addr_of_mut!(pos_i).cast(),
            ptr::addr_of_mut!(theta).cast(),
            ptr::addr_of_mut!(neox).cast(),
        ];
        let block = ((head_dim / 2) as c_uint).clamp(32, 256);
        self.launch(
            self.kernels.rope_f32,
            num_heads as c_uint,
            block,
            &mut params,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn kv_store_offset(
        &self,
        k_cache: &HipBuffer,
        v_cache: &HipBuffer,
        k: &HipBuffer,
        k_byte_offset: usize,
        v: &HipBuffer,
        v_byte_offset: usize,
        pos: usize,
        kv_dim: usize,
    ) -> Result<()> {
        let mut p_kc = k_cache.device_ptr();
        let mut p_vc = v_cache.device_ptr();
        let mut p_k = k.device_ptr_at(k_byte_offset)?;
        let mut p_v = v.device_ptr_at(v_byte_offset)?;
        let mut pos_i = pos as c_int;
        let mut dim_i = kv_dim as c_int;
        let mut params: [*mut c_void; 6] = [
            ptr::addr_of_mut!(p_kc).cast(),
            ptr::addr_of_mut!(p_vc).cast(),
            ptr::addr_of_mut!(p_k).cast(),
            ptr::addr_of_mut!(p_v).cast(),
            ptr::addr_of_mut!(pos_i).cast(),
            ptr::addr_of_mut!(dim_i).cast(),
        ];
        self.launch(
            self.kernels.kv_store_f32,
            (kv_dim as c_uint).div_ceil(256),
            256,
            &mut params,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gqa_decode_offset(
        &self,
        out: &HipBuffer,
        out_byte_offset: usize,
        q: &HipBuffer,
        q_byte_offset: usize,
        k_cache: &HipBuffer,
        v_cache: &HipBuffer,
        seq_len: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
    ) -> Result<()> {
        let mut p_out = out.device_ptr_at(out_byte_offset)?;
        let mut p_q = q.device_ptr_at(q_byte_offset)?;
        let mut p_kc = k_cache.device_ptr();
        let mut p_vc = v_cache.device_ptr();
        let mut seq_i = seq_len as c_int;
        let mut qh_i = num_q_heads as c_int;
        let mut kvh_i = num_kv_heads as c_int;
        let mut hd_i = head_dim as c_int;
        let mut params: [*mut c_void; 8] = [
            ptr::addr_of_mut!(p_out).cast(),
            ptr::addr_of_mut!(p_q).cast(),
            ptr::addr_of_mut!(p_kc).cast(),
            ptr::addr_of_mut!(p_vc).cast(),
            ptr::addr_of_mut!(seq_i).cast(),
            ptr::addr_of_mut!(qh_i).cast(),
            ptr::addr_of_mut!(kvh_i).cast(),
            ptr::addr_of_mut!(hd_i).cast(),
        ];
        self.launch(
            self.kernels.gqa_decode_f32,
            num_q_heads as c_uint,
            128,
            &mut params,
        )
    }

    pub fn copy_d2d_async(
        &self,
        dst: &HipBuffer,
        dst_byte_offset: usize,
        src: &HipBuffer,
        src_byte_offset: usize,
        len_bytes: usize,
    ) -> Result<()> {
        if len_bytes == 0 {
            return Ok(());
        }
        if dst_byte_offset + len_bytes > dst.len_bytes()
            || src_byte_offset + len_bytes > src.len_bytes()
        {
            return Err(RadianError::InvalidShape(
                "HIP D2D async copy out of bounds".into(),
            ));
        }
        let p_dst = dst.device_ptr_at(dst_byte_offset)?;
        let p_src = src.device_ptr_at(src_byte_offset)?;
        self.make_current()?;
        unsafe {
            if let Some(memcpy_async) = self.api.hip_memcpy_async {
                self.api.check(
                    memcpy_async(
                        p_dst,
                        p_src,
                        len_bytes,
                        HIP_MEMCPY_DEVICE_TO_DEVICE,
                        self.stream,
                    ),
                    "hipMemcpyAsync(D2D)",
                )
            } else {
                self.api.check(
                    (self.api.hip_memcpy)(p_dst, p_src, len_bytes, HIP_MEMCPY_DEVICE_TO_DEVICE),
                    "hipMemcpy(D2D)",
                )
            }
        }
    }

    fn make_current(&self) -> Result<()> {
        unsafe {
            self.api
                .check((self.api.hip_set_device)(self.device_id), "hipSetDevice")
        }
    }

    fn launch(
        &self,
        func: HipFunction,
        grid_x: c_uint,
        block_x: c_uint,
        params: &mut [*mut c_void],
    ) -> Result<()> {
        self.launch_2d(func, grid_x, 1, block_x, 1, params)
    }

    fn launch_2d(
        &self,
        func: HipFunction,
        grid_x: c_uint,
        grid_y: c_uint,
        block_x: c_uint,
        block_y: c_uint,
        params: &mut [*mut c_void],
    ) -> Result<()> {
        self.make_current()?;
        unsafe {
            self.api.check(
                (self.api.hip_module_launch_kernel)(
                    func,
                    grid_x.max(1),
                    grid_y.max(1),
                    1,
                    block_x.max(1),
                    block_y.max(1),
                    1,
                    0,
                    self.stream,
                    params.as_mut_ptr(),
                    ptr::null_mut(),
                ),
                "hipModuleLaunchKernel",
            )
        }
    }
}

/// Required FP32 workspace element count for [`HipContext::deltanet_chunk_prefill`].
pub fn deltanet_chunk_prefill_workspace_elems(
    num_heads: usize,
    dk: usize,
    dv: usize,
    chunk_size: usize,
) -> usize {
    num_heads * chunk_size.clamp(1, 64) * (dk + dv)
}

impl Drop for HipContext {
    fn drop(&mut self) {
        if !self.stream.is_null() {
            if let Some(destroy_stream) = self.api.hip_stream_destroy {
                unsafe {
                    let _ = destroy_stream(self.stream);
                }
            }
        }
        if !self.module.is_null() {
            unsafe {
                let _ = (self.api.hip_module_unload)(self.module);
            }
        }
    }
}

fn get_kernel(api: &HipApi, module: HipModule, name: &str) -> Result<HipFunction> {
    let cname = CString::new(name)
        .map_err(|_| RadianError::BackendUnavailable(format!("invalid kernel name '{name}'")))?;
    let mut func: HipFunction = ptr::null_mut();
    unsafe {
        api.check(
            (api.hip_module_get_function)(&mut func, module, cname.as_ptr()),
            name,
        )?;
    }
    Ok(func)
}

fn query_device_string(
    device_id: c_int,
    func: unsafe extern "C" fn(*mut c_char, c_int, c_int) -> c_int,
) -> Option<String> {
    let mut buf = [0_u8; 256];
    let err = unsafe { func(buf.as_mut_ptr().cast(), buf.len() as c_int, device_id) };
    if err != 0 {
        return None;
    }
    let nul_pos = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    let cstr = CStr::from_bytes_with_nul(&buf[..=nul_pos.min(buf.len() - 1)]).ok()?;
    Some(cstr.to_string_lossy().trim().to_string())
}

fn resolve_gfx_target(device_id: usize, pci_bus_id: Option<&str>) -> Result<String> {
    if let Ok(override_gfx) = std::env::var("RADIAN_HIP_ARCH") {
        let trimmed = override_gfx.trim();
        if !trimmed.is_empty() {
            return Ok(trimmed.to_ascii_lowercase());
        }
    }

    let probe = probe_system();
    if let Some(bus_id) = pci_bus_id {
        if let Some(dev) = probe.devices.iter().find(|d| {
            d.pci_bus_id
                .as_deref()
                .map(|b| b.eq_ignore_ascii_case(bus_id))
                .unwrap_or(false)
        }) {
            let gfx = dev.arch.gfx_name();
            if gfx != "unknown" {
                return Ok(gfx.to_string());
            }
        }
    }

    if let Some(dev) = probe.devices.get(device_id) {
        let gfx = dev.arch.gfx_name();
        if gfx != "unknown" {
            return Ok(gfx.to_string());
        }
    }

    Err(RadianError::UnsupportedArch(format!(
        "could not determine AMD gfx target for HIP device {device_id} (set RADIAN_HIP_ARCH=gfxXXXX to override)"
    )))
}
