use std::ffi::{c_void, CString};
use std::ptr;
use std::sync::{Arc, Mutex};

use radian_core::{AmdArch, RadianError, Result, WavefrontSize};
use radian_formats::GgmlType;
use radian_hal::probe::probe_system;

use crate::ffi::{
    c_char_array_to_string, vk_check, VkApplicationInfo, VkBuffer, VkBufferCreateInfo,
    VkCommandBuffer, VkCommandBufferAllocateInfo, VkCommandBufferBeginInfo, VkCommandPool,
    VkCommandPoolCreateInfo, VkComputePipelineCreateInfo, VkDescriptorBufferInfo, VkDescriptorPool,
    VkDescriptorPoolCreateInfo, VkDescriptorPoolSize, VkDescriptorSet, VkDescriptorSetAllocateInfo,
    VkDescriptorSetLayout, VkDescriptorSetLayoutBinding, VkDescriptorSetLayoutCreateInfo, VkDevice,
    VkDeviceCreateInfo, VkDeviceFns, VkDeviceMemory, VkDeviceQueueCreateInfo, VkDeviceSize,
    VkEntry, VkFence, VkFenceCreateInfo, VkInstance, VkInstanceCreateInfo, VkInstanceFns,
    VkMemoryAllocateInfo, VkMemoryBarrier, VkMemoryRequirements, VkPhysicalDevice,
    VkPhysicalDeviceMemoryProperties, VkPhysicalDeviceProperties, VkPipeline, VkPipelineLayout,
    VkPipelineLayoutCreateInfo, VkPipelineShaderStageCreateInfo, VkPushConstantRange, VkQueue,
    VkQueueFamilyProperties, VkShaderModule, VkShaderModuleCreateInfo, VkSpecializationInfo,
    VkSpecializationMapEntry, VkSubmitInfo, VkWriteDescriptorSet, VK_ACCESS_SHADER_READ_BIT,
    VK_ACCESS_SHADER_WRITE_BIT, VK_API_VERSION_1_1, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
    VK_COMMAND_BUFFER_LEVEL_PRIMARY, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_FALSE,
    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
    VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, VK_PHYSICAL_DEVICE_TYPE_CPU,
    VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU, VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU,
    VK_PIPELINE_BIND_POINT_COMPUTE, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_QUEUE_COMPUTE_BIT,
    VK_SHADER_STAGE_COMPUTE_BIT, VK_SHARING_MODE_EXCLUSIVE, VK_STRUCTURE_TYPE_APPLICATION_INFO,
    VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
    VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
    VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
    VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
    VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
    VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
    VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
    VK_STRUCTURE_TYPE_MEMORY_BARRIER, VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
    VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
    VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, VK_STRUCTURE_TYPE_SUBMIT_INFO,
    VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, VK_TRUE, VK_WHOLE_SIZE,
};
use crate::load_or_compile_shader_words;

const POOL_CHUNK_SETS: u32 = 256;
const POOL_CHUNK_DESCS: u32 = 1024;
const AMD_VENDOR_ID: u32 = 0x1002;

/// SPIR-V specialization constants passed when creating every compute pipeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct VulkanSpecialization {
    /// `constant_id = 0` (`local_size_x_id = 0`): 32 (RDNA 1-4) or 64 (Vega / Polaris).
    pub subgroup_size: u32,
    /// `constant_id = 1`: 1 when native FP16 arithmetic is enabled, 0 on Tier 3 (`gfx803`).
    pub use_fp16: u32,
    /// `constant_id = 2`: 1 when integer `dot4` is enabled.
    pub use_dot4: u32,
    /// `constant_id = 3`: 1 when cooperative matrix is enabled.
    pub use_coopmat: u32,
}

impl VulkanSpecialization {
    /// Strict Tier 3 (`gfx803`) FP32-only profile using Wave64 workgroups.
    pub const fn tier3_strict() -> Self {
        Self {
            subgroup_size: 64,
            use_fp16: 0,
            use_dot4: 0,
            use_coopmat: 0,
        }
    }

    /// Derive Vulkan specialization flags from an [`AmdArch`] classification.
    pub const fn from_arch(arch: AmdArch) -> Self {
        let caps = arch.matrix_caps();
        let subgroup_size = match arch.wavefront_size() {
            WavefrontSize::Wave32 => 32,
            WavefrontSize::Wave64 => 64,
        };
        Self {
            subgroup_size,
            use_fp16: if caps.native_fp16 { 1 } else { 0 },
            use_dot4: if caps.int_dot4 { 1 } else { 0 },
            use_coopmat: if caps.wmma_fp16_bf16 { 1 } else { 0 },
        }
    }

    fn normalized(self) -> Self {
        let sg = self
            .subgroup_size
            .clamp(1, 256)
            .next_power_of_two()
            .min(256);
        Self {
            subgroup_size: sg,
            use_fp16: u32::from(self.use_fp16 != 0),
            use_dot4: u32::from(self.use_dot4 != 0),
            use_coopmat: u32::from(self.use_coopmat != 0),
        }
    }
}

impl Default for VulkanSpecialization {
    fn default() -> Self {
        Self {
            subgroup_size: 32,
            use_fp16: 0,
            use_dot4: 0,
            use_coopmat: 0,
        }
    }
}

/// Discovered Vulkan physical device capable of compute execution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VulkanDeviceInfo {
    pub index: usize,
    pub name: String,
    pub vendor_id: u32,
    pub device_id: u32,
    pub device_type: u32,
    pub api_version: u32,
    pub compute_queue_family: u32,
}

impl VulkanDeviceInfo {
    pub fn device_type_label(&self) -> &'static str {
        match self.device_type {
            VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU => "discrete GPU",
            VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU => "integrated GPU",
            VK_PHYSICAL_DEVICE_TYPE_CPU => "CPU/software ICD",
            _ => "other",
        }
    }
}

/// Enumerate all Vulkan physical devices exposing at least one compute queue family.
pub fn enumerate_devices() -> Result<Vec<VulkanDeviceInfo>> {
    let entry = VkEntry::load()?;
    let instance = create_instance(&entry)?;
    let inst = unsafe { VkInstanceFns::load(&entry, instance)? };
    let res = unsafe { enumerate_devices_with(&inst, instance) };
    unsafe {
        (inst.destroy_instance)(instance, ptr::null());
    }
    res
}

struct VkDeviceInner {
    device: VkDevice,
    dev: VkDeviceFns,
    queue: VkQueue,
    command_pool: VkCommandPool,
    pool_lock: Mutex<()>,
    queue_lock: Mutex<()>,
    mem_props: VkPhysicalDeviceMemoryProperties,
    instance: VkInstance,
    inst: VkInstanceFns,
    // Keep loader library alive until after vkDestroyInstance runs in Drop.
    _entry: VkEntry,
}

unsafe impl Send for VkDeviceInner {}
unsafe impl Sync for VkDeviceInner {}

impl Drop for VkDeviceInner {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.dev.device_wait_idle)(self.device);
            if self.command_pool != 0 {
                (self.dev.destroy_command_pool)(self.device, self.command_pool, ptr::null());
            }
            if !self.device.is_null() {
                (self.dev.destroy_device)(self.device, ptr::null());
            }
            if !self.instance.is_null() {
                (self.inst.destroy_instance)(self.instance, ptr::null());
            }
        }
    }
}

/// RAII Vulkan storage buffer backed by host-visible coherent memory (prefers `DEVICE_LOCAL`
/// when ReBAR/SAM or unified memory is exposed).
pub struct VulkanBuffer {
    inner: Arc<VkDeviceInner>,
    buffer: VkBuffer,
    memory: VkDeviceMemory,
    len_bytes: usize,
    alloc_bytes: usize,
}

unsafe impl Send for VulkanBuffer {}
unsafe impl Sync for VulkanBuffer {}

impl VulkanBuffer {
    pub fn len_bytes(&self) -> usize {
        self.len_bytes
    }

    pub fn is_empty(&self) -> bool {
        self.len_bytes == 0
    }

    pub fn upload_bytes(&mut self, src: &[u8]) -> Result<()> {
        if src.len() > self.len_bytes {
            return Err(RadianError::InvalidShape(format!(
                "Vulkan upload {} bytes exceeds buffer capacity {} bytes",
                src.len(),
                self.len_bytes
            )));
        }
        if src.is_empty() {
            return Ok(());
        }
        unsafe {
            let mut mapped: *mut c_void = ptr::null_mut();
            vk_check(
                (self.inner.dev.map_memory)(
                    self.inner.device,
                    self.memory,
                    0,
                    src.len() as VkDeviceSize,
                    0,
                    &mut mapped,
                ),
                "vkMapMemory",
            )?;
            ptr::copy_nonoverlapping(src.as_ptr(), mapped.cast::<u8>(), src.len());
            (self.inner.dev.unmap_memory)(self.inner.device, self.memory);
        }
        Ok(())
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
                "Vulkan download {} bytes exceeds buffer capacity {} bytes",
                dst.len(),
                self.len_bytes
            )));
        }
        if dst.is_empty() {
            return Ok(());
        }
        unsafe {
            let mut mapped: *mut c_void = ptr::null_mut();
            vk_check(
                (self.inner.dev.map_memory)(
                    self.inner.device,
                    self.memory,
                    0,
                    dst.len() as VkDeviceSize,
                    0,
                    &mut mapped,
                ),
                "vkMapMemory",
            )?;
            ptr::copy_nonoverlapping(mapped.cast::<u8>(), dst.as_mut_ptr(), dst.len());
            (self.inner.dev.unmap_memory)(self.inner.device, self.memory);
        }
        Ok(())
    }

    pub fn download_f32(&self, dst: &mut [f32]) -> Result<()> {
        let byte_len = dst.len() * 4;
        if byte_len > self.len_bytes {
            return Err(RadianError::InvalidShape(format!(
                "Vulkan download {} bytes exceeds buffer capacity {} bytes",
                byte_len, self.len_bytes
            )));
        }
        if dst.is_empty() {
            return Ok(());
        }
        unsafe {
            let mut mapped: *mut c_void = ptr::null_mut();
            vk_check(
                (self.inner.dev.map_memory)(
                    self.inner.device,
                    self.memory,
                    0,
                    byte_len as VkDeviceSize,
                    0,
                    &mut mapped,
                ),
                "vkMapMemory",
            )?;
            ptr::copy_nonoverlapping(mapped.cast::<u8>(), dst.as_mut_ptr().cast::<u8>(), byte_len);
            (self.inner.dev.unmap_memory)(self.inner.device, self.memory);
        }
        Ok(())
    }

    pub fn zero_fill(&mut self) -> Result<()> {
        unsafe {
            let mut mapped: *mut c_void = ptr::null_mut();
            vk_check(
                (self.inner.dev.map_memory)(
                    self.inner.device,
                    self.memory,
                    0,
                    self.alloc_bytes as VkDeviceSize,
                    0,
                    &mut mapped,
                ),
                "vkMapMemory",
            )?;
            ptr::write_bytes(mapped.cast::<u8>(), 0, self.alloc_bytes);
            (self.inner.dev.unmap_memory)(self.inner.device, self.memory);
        }
        Ok(())
    }
}

impl Drop for VulkanBuffer {
    fn drop(&mut self) {
        unsafe {
            if self.buffer != 0 {
                (self.inner.dev.destroy_buffer)(self.inner.device, self.buffer, ptr::null());
            }
            if self.memory != 0 {
                (self.inner.dev.free_memory)(self.inner.device, self.memory, ptr::null());
            }
        }
    }
}

struct ComputePipeline {
    set_layout: VkDescriptorSetLayout,
    layout: VkPipelineLayout,
    pipeline: VkPipeline,
    num_bindings: u32,
    push_constant_size: u32,
}

impl ComputePipeline {
    unsafe fn destroy(&self, inner: &VkDeviceInner) {
        if self.pipeline != 0 {
            (inner.dev.destroy_pipeline)(inner.device, self.pipeline, ptr::null());
        }
        if self.layout != 0 {
            (inner.dev.destroy_pipeline_layout)(inner.device, self.layout, ptr::null());
        }
        if self.set_layout != 0 {
            (inner.dev.destroy_descriptor_set_layout)(inner.device, self.set_layout, ptr::null());
        }
    }
}

struct PipelineTable {
    gemv_f32: ComputePipeline,
    gemv_q4_0: ComputePipeline,
    gemv_q8_0: ComputePipeline,
    gemv_q4_k: ComputePipeline,
    silu_mul: ComputePipeline,
    add: ComputePipeline,
    rmsnorm: ComputePipeline,
    rope: ComputePipeline,
    kv_store: ComputePipeline,
    gqa_decode: ComputePipeline,
    deltanet_step: ComputePipeline,
    moe_axpy: ComputePipeline,
}

/// Pre-recorded reusable Vulkan compute command buffer (decode graph replay).
///
/// Replays all recorded dispatches and compute memory barriers without re-recording or
/// reallocating descriptor sets; update dynamic inputs (e.g., `step_params = [pos, seq_len]`)
/// via `VulkanBuffer::upload_*` before calling [`VulkanContext::submit_graph`].
pub struct VulkanCommandGraph {
    inner: Arc<VkDeviceInner>,
    cmd: VkCommandBuffer,
    desc_pools: Vec<VkDescriptorPool>,
}

unsafe impl Send for VulkanCommandGraph {}
unsafe impl Sync for VulkanCommandGraph {}

impl Drop for VulkanCommandGraph {
    fn drop(&mut self) {
        unsafe {
            let _q = self.inner.queue_lock.lock().ok();
            let _ = (self.inner.dev.device_wait_idle)(self.inner.device);
            drop(_q);
            if !self.cmd.is_null() {
                if let Ok(_p) = self.inner.pool_lock.lock() {
                    (self.inner.dev.free_command_buffers)(
                        self.inner.device,
                        self.inner.command_pool,
                        1,
                        &self.cmd,
                    );
                }
            }
            for &pool in &self.desc_pools {
                if pool != 0 {
                    (self.inner.dev.destroy_descriptor_pool)(self.inner.device, pool, ptr::null());
                }
            }
        }
    }
}

struct TransientState {
    cmd: VkCommandBuffer,
    desc_pool: VkDescriptorPool,
    fence: VkFence,
}

unsafe impl Send for TransientState {}

/// Active Vulkan 1.1 compute device context with dynamically loaded `libvulkan.so.1`,
/// specialized Tier 1-3 pipelines, and reusable command-buffer replay.
pub struct VulkanContext {
    inner: Arc<VkDeviceInner>,
    info: VulkanDeviceInfo,
    spec: VulkanSpecialization,
    pipelines: PipelineTable,
    transient: Mutex<TransientState>,
    device_local_host_visible: bool,
}

unsafe impl Send for VulkanContext {}
unsafe impl Sync for VulkanContext {}

impl VulkanContext {
    /// Open Vulkan compute device `device_id` using automatically inferred specialization constants.
    pub fn new(device_id: usize) -> Result<Self> {
        let devices = enumerate_devices()?;
        let info = devices.get(device_id).ok_or_else(|| {
            RadianError::BackendUnavailable(format!(
                "Vulkan device {device_id} out of range (discovered {} compute devices)",
                devices.len()
            ))
        })?;
        let spec = infer_specialization(info);
        Self::new_with_spec(device_id, spec)
    }

    /// Open Vulkan compute device `device_id` with explicit SPIR-V specialization constants.
    pub fn new_with_spec(device_id: usize, spec: VulkanSpecialization) -> Result<Self> {
        let spec = spec.normalized();
        let entry = VkEntry::load()?;
        let instance = create_instance(&entry)?;
        let inst = match unsafe { VkInstanceFns::load(&entry, instance) } {
            Ok(f) => f,
            Err(e) => {
                return Err(e);
            }
        };

        let mut phys_count = 0_u32;
        unsafe {
            vk_check(
                (inst.enumerate_physical_devices)(instance, &mut phys_count, ptr::null_mut()),
                "vkEnumeratePhysicalDevices(count)",
            )?;
        }
        if phys_count == 0 {
            unsafe { (inst.destroy_instance)(instance, ptr::null()) };
            return Err(RadianError::BackendUnavailable(
                "no Vulkan physical devices found".into(),
            ));
        }
        let mut phys_list = vec![ptr::null_mut(); phys_count as usize];
        unsafe {
            vk_check(
                (inst.enumerate_physical_devices)(
                    instance,
                    &mut phys_count,
                    phys_list.as_mut_ptr(),
                ),
                "vkEnumeratePhysicalDevices",
            )?;
        }

        let mut compute_devs: Vec<(VkPhysicalDevice, VulkanDeviceInfo)> = Vec::new();
        for pdev in phys_list {
            if let Some(mut info) = unsafe { inspect_physical_device(&inst, pdev) } {
                info.index = compute_devs.len();
                compute_devs.push((pdev, info));
            }
        }
        let (phys, info) = match compute_devs.into_iter().nth(device_id) {
            Some(pair) => pair,
            None => {
                unsafe { (inst.destroy_instance)(instance, ptr::null()) };
                return Err(RadianError::BackendUnavailable(format!(
                    "Vulkan compute device {device_id} out of range"
                )));
            }
        };

        let mut mem_props: VkPhysicalDeviceMemoryProperties = unsafe { std::mem::zeroed() };
        unsafe {
            (inst.get_physical_device_memory_properties)(phys, &mut mem_props);
        }
        let device_local_host_visible = (0..mem_props.memory_type_count as usize).any(|i| {
            let flags = mem_props.memory_types[i].property_flags;
            let want = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
                | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
                | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            (flags & want) == want
        });

        let queue_prio = 1.0_f32;
        let q_ci = VkDeviceQueueCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            queue_family_index: info.compute_queue_family,
            queue_count: 1,
            p_queue_priorities: &queue_prio,
        };
        let dev_ci = VkDeviceCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            queue_create_info_count: 1,
            p_queue_create_infos: &q_ci,
            enabled_layer_count: 0,
            pp_enabled_layer_names: ptr::null(),
            enabled_extension_count: 0,
            pp_enabled_extension_names: ptr::null(),
            p_enabled_features: ptr::null(),
        };
        let mut device: VkDevice = ptr::null_mut();
        let dev_res = unsafe { (inst.create_device)(phys, &dev_ci, ptr::null(), &mut device) };
        if let Err(e) = vk_check(dev_res, "vkCreateDevice") {
            unsafe { (inst.destroy_instance)(instance, ptr::null()) };
            return Err(e);
        }
        let dev = unsafe { VkDeviceFns::load(&inst, device)? };
        let mut queue: VkQueue = ptr::null_mut();
        unsafe {
            (dev.get_device_queue)(device, info.compute_queue_family, 0, &mut queue);
        }

        let cp_ci = VkCommandPoolCreateInfo {
            s_type: VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            p_next: ptr::null(),
            flags: VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
            queue_family_index: info.compute_queue_family,
        };
        let mut command_pool: VkCommandPool = 0;
        unsafe {
            vk_check(
                (dev.create_command_pool)(device, &cp_ci, ptr::null(), &mut command_pool),
                "vkCreateCommandPool",
            )?;
        }

        let inner = Arc::new(VkDeviceInner {
            device,
            dev,
            queue,
            command_pool,
            pool_lock: Mutex::new(()),
            queue_lock: Mutex::new(()),
            mem_props,
            instance,
            inst,
            _entry: entry,
        });

        let pipelines = PipelineTable {
            gemv_f32: build_pipeline(&inner, "gemv_f32", 3, 8, &spec)?,
            gemv_q4_0: build_pipeline(&inner, "gemv_q4_0", 3, 8, &spec)?,
            gemv_q8_0: build_pipeline(&inner, "gemv_q8_0", 3, 8, &spec)?,
            gemv_q4_k: build_pipeline(&inner, "gemv_q4_k", 3, 8, &spec)?,
            silu_mul: build_pipeline(&inner, "silu_mul", 2, 4, &spec)?,
            add: build_pipeline(&inner, "add", 2, 4, &spec)?,
            rmsnorm: build_pipeline(&inner, "rmsnorm", 3, 12, &spec)?,
            rope: build_pipeline(&inner, "rope", 2, 12, &spec)?,
            kv_store: build_pipeline(&inner, "kv_store", 5, 4, &spec)?,
            gqa_decode: build_pipeline(&inner, "gqa_decode", 5, 12, &spec)?,
            deltanet_step: build_pipeline(&inner, "deltanet_step", 7, 12, &spec)?,
            moe_axpy: build_pipeline(&inner, "moe_axpy", 2, 8, &spec)?,
        };

        let transient_cmd = alloc_command_buffer(&inner)?;
        let transient_pool = create_descriptor_pool(&inner, 16, 128)?;
        let fence_ci = VkFenceCreateInfo {
            s_type: VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
        };
        let mut fence: VkFence = 0;
        unsafe {
            vk_check(
                (inner.dev.create_fence)(inner.device, &fence_ci, ptr::null(), &mut fence),
                "vkCreateFence",
            )?;
        }

        Ok(Self {
            inner,
            info,
            spec,
            pipelines,
            transient: Mutex::new(TransientState {
                cmd: transient_cmd,
                desc_pool: transient_pool,
                fence,
            }),
            device_local_host_visible,
        })
    }

    pub fn device_info(&self) -> &VulkanDeviceInfo {
        &self.info
    }

    pub fn specialization(&self) -> VulkanSpecialization {
        self.spec
    }

    pub fn has_device_local_host_visible(&self) -> bool {
        self.device_local_host_visible
    }

    pub fn alloc_bytes(&self, len_bytes: usize) -> Result<VulkanBuffer> {
        // Round up to a multiple of 4 so 32-bit storage-buffer unpack shaders stay in-bounds.
        let alloc_bytes = len_bytes.max(4).next_multiple_of(4);
        let buf_ci = VkBufferCreateInfo {
            s_type: VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            size: alloc_bytes as VkDeviceSize,
            usage: VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            sharing_mode: VK_SHARING_MODE_EXCLUSIVE,
            queue_family_index_count: 0,
            p_queue_family_indices: ptr::null(),
        };
        let mut buffer: VkBuffer = 0;
        let mut reqs = VkMemoryRequirements::default();
        unsafe {
            vk_check(
                (self.inner.dev.create_buffer)(
                    self.inner.device,
                    &buf_ci,
                    ptr::null(),
                    &mut buffer,
                ),
                "vkCreateBuffer",
            )?;
            (self.inner.dev.get_buffer_memory_requirements)(self.inner.device, buffer, &mut reqs);
        }

        let preferred = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
            | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
            | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        let fallback = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        let mem_type = find_memory_type(&self.inner.mem_props, reqs.memory_type_bits, preferred)
            .or_else(|| find_memory_type(&self.inner.mem_props, reqs.memory_type_bits, fallback))
            .ok_or_else(|| {
                unsafe {
                    (self.inner.dev.destroy_buffer)(self.inner.device, buffer, ptr::null());
                }
                RadianError::BackendUnavailable(
                    "no HOST_VISIBLE | HOST_COHERENT Vulkan memory type available".into(),
                )
            })?;

        let alloc_info = VkMemoryAllocateInfo {
            s_type: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            p_next: ptr::null(),
            allocation_size: reqs.size,
            memory_type_index: mem_type,
        };
        let mut memory: VkDeviceMemory = 0;
        let res = unsafe {
            (self.inner.dev.allocate_memory)(
                self.inner.device,
                &alloc_info,
                ptr::null(),
                &mut memory,
            )
        };
        if let Err(e) = vk_check(res, "vkAllocateMemory") {
            unsafe {
                (self.inner.dev.destroy_buffer)(self.inner.device, buffer, ptr::null());
            }
            return Err(e);
        }
        let bind_res =
            unsafe { (self.inner.dev.bind_buffer_memory)(self.inner.device, buffer, memory, 0) };
        if let Err(e) = vk_check(bind_res, "vkBindBufferMemory") {
            unsafe {
                (self.inner.dev.destroy_buffer)(self.inner.device, buffer, ptr::null());
                (self.inner.dev.free_memory)(self.inner.device, memory, ptr::null());
            }
            return Err(e);
        }

        Ok(VulkanBuffer {
            inner: Arc::clone(&self.inner),
            buffer,
            memory,
            len_bytes,
            alloc_bytes,
        })
    }

    pub fn alloc_f32(&self, len_elems: usize) -> Result<VulkanBuffer> {
        self.alloc_bytes(len_elems * 4)
    }

    pub fn alloc_i32(&self, len_elems: usize) -> Result<VulkanBuffer> {
        self.alloc_bytes(len_elems * 4)
    }

    pub fn upload_bytes(&self, data: &[u8]) -> Result<VulkanBuffer> {
        let mut buf = self.alloc_bytes(data.len())?;
        if buf.alloc_bytes != buf.len_bytes {
            buf.zero_fill()?;
        }
        buf.upload_bytes(data)?;
        Ok(buf)
    }

    pub fn upload_f32(&self, data: &[f32]) -> Result<VulkanBuffer> {
        let mut buf = self.alloc_f32(data.len())?;
        buf.upload_f32(data)?;
        Ok(buf)
    }

    pub fn upload_i32(&self, data: &[i32]) -> Result<VulkanBuffer> {
        let mut buf = self.alloc_i32(data.len())?;
        buf.upload_i32(data)?;
        Ok(buf)
    }

    /// Record a sequence of compute dispatches into a reusable [`VulkanCommandGraph`].
    ///
    /// Automatic compute-to-compute memory barriers are inserted between dispatches.
    pub fn record_graph<F>(&self, record: F) -> Result<VulkanCommandGraph>
    where
        F: FnOnce(&mut VulkanRecorder<'_>) -> Result<()>,
    {
        let cmd = alloc_command_buffer(&self.inner)?;
        let begin = VkCommandBufferBeginInfo {
            s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            p_next: ptr::null(),
            flags: 0,
            p_inheritance_info: ptr::null(),
        };
        unsafe {
            vk_check(
                (self.inner.dev.begin_command_buffer)(cmd, &begin),
                "vkBeginCommandBuffer",
            )?;
        }

        let first_pool = create_descriptor_pool(&self.inner, POOL_CHUNK_SETS, POOL_CHUNK_DESCS)?;
        let mut recorder = VulkanRecorder {
            ctx: self,
            cmd,
            desc_pools: vec![first_pool],
            sets_used: 0,
            descs_used: 0,
            pool_cap_sets: POOL_CHUNK_SETS,
            pool_cap_descs: POOL_CHUNK_DESCS,
            allow_grow: true,
            has_dispatched: false,
        };

        let rec_res = record(&mut recorder);
        let end_res = unsafe {
            vk_check(
                (self.inner.dev.end_command_buffer)(cmd),
                "vkEndCommandBuffer",
            )
        };
        let graph = VulkanCommandGraph {
            inner: Arc::clone(&self.inner),
            cmd,
            desc_pools: recorder.desc_pools,
        };
        rec_res?;
        end_res?;
        Ok(graph)
    }

    /// Submit a pre-recorded [`VulkanCommandGraph`] and wait for completion on the compute queue.
    pub fn submit_graph(&self, graph: &VulkanCommandGraph) -> Result<()> {
        let transient = self
            .transient
            .lock()
            .map_err(|_| RadianError::BackendUnavailable("Vulkan context mutex poisoned".into()))?;
        self.submit_cmd_and_wait(graph.cmd, transient.fence)
    }

    fn run_one<F>(&self, record: F) -> Result<()>
    where
        F: FnOnce(&mut VulkanRecorder<'_>) -> Result<()>,
    {
        let transient = self
            .transient
            .lock()
            .map_err(|_| RadianError::BackendUnavailable("Vulkan context mutex poisoned".into()))?;
        unsafe {
            vk_check(
                (self.inner.dev.reset_descriptor_pool)(self.inner.device, transient.desc_pool, 0),
                "vkResetDescriptorPool",
            )?;
            vk_check(
                (self.inner.dev.reset_command_buffer)(transient.cmd, 0),
                "vkResetCommandBuffer",
            )?;
            let begin = VkCommandBufferBeginInfo {
                s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                p_next: ptr::null(),
                flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
                p_inheritance_info: ptr::null(),
            };
            vk_check(
                (self.inner.dev.begin_command_buffer)(transient.cmd, &begin),
                "vkBeginCommandBuffer",
            )?;
        }

        let mut recorder = VulkanRecorder {
            ctx: self,
            cmd: transient.cmd,
            desc_pools: vec![transient.desc_pool],
            sets_used: 0,
            descs_used: 0,
            pool_cap_sets: 16,
            pool_cap_descs: 128,
            allow_grow: false,
            has_dispatched: false,
        };
        let rec_res = record(&mut recorder);
        let end_res = unsafe {
            vk_check(
                (self.inner.dev.end_command_buffer)(transient.cmd),
                "vkEndCommandBuffer",
            )
        };
        rec_res?;
        end_res?;
        self.submit_cmd_and_wait(transient.cmd, transient.fence)
    }

    fn submit_cmd_and_wait(&self, cmd: VkCommandBuffer, fence: VkFence) -> Result<()> {
        let _q =
            self.inner.queue_lock.lock().map_err(|_| {
                RadianError::BackendUnavailable("Vulkan queue mutex poisoned".into())
            })?;
        let submit = VkSubmitInfo {
            s_type: VK_STRUCTURE_TYPE_SUBMIT_INFO,
            p_next: ptr::null(),
            wait_semaphore_count: 0,
            p_wait_semaphores: ptr::null(),
            p_wait_dst_stage_mask: ptr::null(),
            command_buffer_count: 1,
            p_command_buffers: &cmd,
            signal_semaphore_count: 0,
            p_signal_semaphores: ptr::null(),
        };
        unsafe {
            vk_check(
                (self.inner.dev.reset_fences)(self.inner.device, 1, &fence),
                "vkResetFences",
            )?;
            vk_check(
                (self.inner.dev.queue_submit)(self.inner.queue, 1, &submit, fence),
                "vkQueueSubmit",
            )?;
            vk_check(
                (self.inner.dev.wait_for_fences)(self.inner.device, 1, &fence, VK_TRUE, u64::MAX),
                "vkWaitForFences",
            )
        }
    }

    // Immediate single-dispatch wrappers (delegate to VulkanRecorder)

    pub fn gemv_quant(
        &self,
        out: &VulkanBuffer,
        weights: &VulkanBuffer,
        ggml_type: GgmlType,
        rows: usize,
        cols: usize,
        x: &VulkanBuffer,
    ) -> Result<()> {
        self.run_one(|r| r.gemv_quant(out, weights, ggml_type, rows, cols, x))
    }

    pub fn silu_mul_inplace(&self, gate: &VulkanBuffer, up: &VulkanBuffer, n: usize) -> Result<()> {
        self.run_one(|r| r.silu_mul_inplace(gate, up, n))
    }

    pub fn add_inplace(&self, dst: &VulkanBuffer, rhs: &VulkanBuffer, n: usize) -> Result<()> {
        self.run_one(|r| r.add_inplace(dst, rhs, n))
    }

    pub fn moe_axpy_inplace(
        &self,
        dst: &VulkanBuffer,
        src: &VulkanBuffer,
        alpha: f32,
        n: usize,
    ) -> Result<()> {
        self.run_one(|r| r.moe_axpy_inplace(dst, src, alpha, n))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_heads(
        &self,
        out: &VulkanBuffer,
        x: &VulkanBuffer,
        weight: &VulkanBuffer,
        num_heads: usize,
        dim: usize,
        eps: f32,
        shared_weight: bool,
    ) -> Result<()> {
        self.run_one(|r| r.rmsnorm_heads(out, x, weight, num_heads, dim, eps, shared_weight))
    }

    pub fn rope_inplace_dyn(
        &self,
        vec: &VulkanBuffer,
        step_params: &VulkanBuffer,
        num_heads: usize,
        head_dim: usize,
        rope_theta: f32,
        neox_style: bool,
    ) -> Result<()> {
        self.run_one(|r| {
            r.rope_inplace_dyn(
                vec,
                step_params,
                num_heads,
                head_dim,
                rope_theta,
                neox_style,
            )
        })
    }

    pub fn kv_store_dyn(
        &self,
        k_cache: &VulkanBuffer,
        v_cache: &VulkanBuffer,
        k: &VulkanBuffer,
        v: &VulkanBuffer,
        step_params: &VulkanBuffer,
        kv_dim: usize,
    ) -> Result<()> {
        self.run_one(|r| r.kv_store_dyn(k_cache, v_cache, k, v, step_params, kv_dim))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gqa_decode_dyn(
        &self,
        out: &VulkanBuffer,
        q: &VulkanBuffer,
        k_cache: &VulkanBuffer,
        v_cache: &VulkanBuffer,
        step_params: &VulkanBuffer,
        num_q_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
    ) -> Result<()> {
        self.run_one(|r| {
            r.gqa_decode_dyn(
                out,
                q,
                k_cache,
                v_cache,
                step_params,
                num_q_heads,
                num_kv_heads,
                head_dim,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn deltanet_step(
        &self,
        states: &VulkanBuffer,
        out: &VulkanBuffer,
        q: &VulkanBuffer,
        k: &VulkanBuffer,
        v: &VulkanBuffer,
        decays: &VulkanBuffer,
        betas: &VulkanBuffer,
        num_heads: usize,
        dk: usize,
        dv: usize,
    ) -> Result<()> {
        self.run_one(|r| r.deltanet_step(states, out, q, k, v, decays, betas, num_heads, dk, dv))
    }
}

impl Drop for VulkanContext {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.inner.dev.device_wait_idle)(self.inner.device);
            self.pipelines.gemv_f32.destroy(&self.inner);
            self.pipelines.gemv_q4_0.destroy(&self.inner);
            self.pipelines.gemv_q8_0.destroy(&self.inner);
            self.pipelines.gemv_q4_k.destroy(&self.inner);
            self.pipelines.silu_mul.destroy(&self.inner);
            self.pipelines.add.destroy(&self.inner);
            self.pipelines.rmsnorm.destroy(&self.inner);
            self.pipelines.rope.destroy(&self.inner);
            self.pipelines.kv_store.destroy(&self.inner);
            self.pipelines.gqa_decode.destroy(&self.inner);
            self.pipelines.deltanet_step.destroy(&self.inner);
            self.pipelines.moe_axpy.destroy(&self.inner);
            if let Ok(t) = self.transient.get_mut() {
                if t.fence != 0 {
                    (self.inner.dev.destroy_fence)(self.inner.device, t.fence, ptr::null());
                }
                if t.desc_pool != 0 {
                    (self.inner.dev.destroy_descriptor_pool)(
                        self.inner.device,
                        t.desc_pool,
                        ptr::null(),
                    );
                }
                if !t.cmd.is_null() {
                    if let Ok(_p) = self.inner.pool_lock.lock() {
                        (self.inner.dev.free_command_buffers)(
                            self.inner.device,
                            self.inner.command_pool,
                            1,
                            &t.cmd,
                        );
                    }
                }
            }
        }
    }
}

/// Command-buffer recorder for batching dispatches into a [`VulkanCommandGraph`].
pub struct VulkanRecorder<'a> {
    ctx: &'a VulkanContext,
    cmd: VkCommandBuffer,
    desc_pools: Vec<VkDescriptorPool>,
    sets_used: u32,
    descs_used: u32,
    pool_cap_sets: u32,
    pool_cap_descs: u32,
    allow_grow: bool,
    has_dispatched: bool,
}

impl VulkanRecorder<'_> {
    fn wg_x(&self) -> u32 {
        self.ctx.spec.subgroup_size
    }

    pub fn gemv_quant(
        &mut self,
        out: &VulkanBuffer,
        weights: &VulkanBuffer,
        ggml_type: GgmlType,
        rows: usize,
        cols: usize,
        x: &VulkanBuffer,
    ) -> Result<()> {
        let pipe = match ggml_type {
            GgmlType::F32 => &self.ctx.pipelines.gemv_f32,
            GgmlType::Q4_0 => &self.ctx.pipelines.gemv_q4_0,
            GgmlType::Q8_0 => &self.ctx.pipelines.gemv_q8_0,
            GgmlType::Q4K => &self.ctx.pipelines.gemv_q4_k,
            other => {
                return Err(RadianError::UnsupportedArch(format!(
                    "Vulkan GEMV shader not yet implemented for {other}"
                )));
            }
        };
        #[repr(C)]
        struct Pc {
            rows: u32,
            cols: u32,
        }
        let pc = Pc {
            rows: rows as u32,
            cols: cols as u32,
        };
        let gx = (rows as u32).div_ceil(self.wg_x()).max(1);
        self.dispatch(pipe, &[weights, x, out], as_bytes(&pc), gx, 1, 1)
    }

    pub fn silu_mul_inplace(
        &mut self,
        gate: &VulkanBuffer,
        up: &VulkanBuffer,
        n: usize,
    ) -> Result<()> {
        let pc = n as u32;
        let gx = (n as u32).div_ceil(self.wg_x()).max(1);
        self.dispatch(
            &self.ctx.pipelines.silu_mul,
            &[gate, up],
            as_bytes(&pc),
            gx,
            1,
            1,
        )
    }

    pub fn add_inplace(&mut self, dst: &VulkanBuffer, rhs: &VulkanBuffer, n: usize) -> Result<()> {
        let pc = n as u32;
        let gx = (n as u32).div_ceil(self.wg_x()).max(1);
        self.dispatch(
            &self.ctx.pipelines.add,
            &[dst, rhs],
            as_bytes(&pc),
            gx,
            1,
            1,
        )
    }

    pub fn moe_axpy_inplace(
        &mut self,
        dst: &VulkanBuffer,
        src: &VulkanBuffer,
        alpha: f32,
        n: usize,
    ) -> Result<()> {
        #[repr(C)]
        struct Pc {
            n: u32,
            alpha: f32,
        }
        let pc = Pc { n: n as u32, alpha };
        let gx = (n as u32).div_ceil(self.wg_x()).max(1);
        self.dispatch(
            &self.ctx.pipelines.moe_axpy,
            &[dst, src],
            as_bytes(&pc),
            gx,
            1,
            1,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_heads(
        &mut self,
        out: &VulkanBuffer,
        x: &VulkanBuffer,
        weight: &VulkanBuffer,
        num_heads: usize,
        dim: usize,
        eps: f32,
        shared_weight: bool,
    ) -> Result<()> {
        #[repr(C)]
        struct Pc {
            dim: u32,
            eps: f32,
            shared_weight: u32,
        }
        let pc = Pc {
            dim: dim as u32,
            eps,
            shared_weight: u32::from(shared_weight),
        };
        self.dispatch(
            &self.ctx.pipelines.rmsnorm,
            &[out, x, weight],
            as_bytes(&pc),
            (num_heads as u32).max(1),
            1,
            1,
        )
    }

    pub fn rope_inplace_dyn(
        &mut self,
        vec: &VulkanBuffer,
        step_params: &VulkanBuffer,
        num_heads: usize,
        head_dim: usize,
        rope_theta: f32,
        neox_style: bool,
    ) -> Result<()> {
        #[repr(C)]
        struct Pc {
            head_dim: u32,
            rope_theta: f32,
            neox_style: u32,
        }
        let pc = Pc {
            head_dim: head_dim as u32,
            rope_theta,
            neox_style: u32::from(neox_style),
        };
        self.dispatch(
            &self.ctx.pipelines.rope,
            &[vec, step_params],
            as_bytes(&pc),
            (num_heads as u32).max(1),
            1,
            1,
        )
    }

    pub fn kv_store_dyn(
        &mut self,
        k_cache: &VulkanBuffer,
        v_cache: &VulkanBuffer,
        k: &VulkanBuffer,
        v: &VulkanBuffer,
        step_params: &VulkanBuffer,
        kv_dim: usize,
    ) -> Result<()> {
        let pc = kv_dim as u32;
        let gx = (kv_dim as u32).div_ceil(self.wg_x()).max(1);
        self.dispatch(
            &self.ctx.pipelines.kv_store,
            &[k_cache, v_cache, k, v, step_params],
            as_bytes(&pc),
            gx,
            1,
            1,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gqa_decode_dyn(
        &mut self,
        out: &VulkanBuffer,
        q: &VulkanBuffer,
        k_cache: &VulkanBuffer,
        v_cache: &VulkanBuffer,
        step_params: &VulkanBuffer,
        num_q_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
    ) -> Result<()> {
        if head_dim > 256 {
            return Err(RadianError::InvalidShape(format!(
                "Vulkan gqa_decode supports head_dim <= 256, got {head_dim}"
            )));
        }
        #[repr(C)]
        struct Pc {
            num_q_heads: u32,
            num_kv_heads: u32,
            head_dim: u32,
        }
        let pc = Pc {
            num_q_heads: num_q_heads as u32,
            num_kv_heads: num_kv_heads as u32,
            head_dim: head_dim as u32,
        };
        self.dispatch(
            &self.ctx.pipelines.gqa_decode,
            &[out, q, k_cache, v_cache, step_params],
            as_bytes(&pc),
            (num_q_heads as u32).max(1),
            1,
            1,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn deltanet_step(
        &mut self,
        states: &VulkanBuffer,
        out: &VulkanBuffer,
        q: &VulkanBuffer,
        k: &VulkanBuffer,
        v: &VulkanBuffer,
        decays: &VulkanBuffer,
        betas: &VulkanBuffer,
        num_heads: usize,
        dk: usize,
        dv: usize,
    ) -> Result<()> {
        #[repr(C)]
        struct Pc {
            num_heads: u32,
            dk: u32,
            dv: u32,
        }
        let pc = Pc {
            num_heads: num_heads as u32,
            dk: dk as u32,
            dv: dv as u32,
        };
        let gx = (dv as u32).div_ceil(self.wg_x()).max(1);
        let gy = (num_heads as u32).max(1);
        self.dispatch(
            &self.ctx.pipelines.deltanet_step,
            &[states, out, q, k, v, decays, betas],
            as_bytes(&pc),
            gx,
            gy,
            1,
        )
    }

    fn dispatch(
        &mut self,
        pipe: &ComputePipeline,
        buffers: &[&VulkanBuffer],
        push_constants: &[u8],
        gx: u32,
        gy: u32,
        gz: u32,
    ) -> Result<()> {
        if buffers.len() as u32 != pipe.num_bindings {
            return Err(RadianError::InvalidShape(format!(
                "Vulkan dispatch binding count {} != expected {}",
                buffers.len(),
                pipe.num_bindings
            )));
        }
        if push_constants.len() as u32 != pipe.push_constant_size {
            return Err(RadianError::InvalidShape(format!(
                "Vulkan push constant size {} != expected {}",
                push_constants.len(),
                pipe.push_constant_size
            )));
        }

        let need_descs = pipe.num_bindings;
        if self.sets_used + 1 > self.pool_cap_sets
            || self.descs_used + need_descs > self.pool_cap_descs
        {
            if !self.allow_grow {
                return Err(RadianError::BackendUnavailable(
                    "transient Vulkan descriptor pool exhausted".into(),
                ));
            }
            let new_pool =
                create_descriptor_pool(&self.ctx.inner, POOL_CHUNK_SETS, POOL_CHUNK_DESCS)?;
            self.desc_pools.push(new_pool);
            self.sets_used = 0;
            self.descs_used = 0;
        }
        let pool = *self.desc_pools.last().unwrap();

        let alloc_info = VkDescriptorSetAllocateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            p_next: ptr::null(),
            descriptor_pool: pool,
            descriptor_set_count: 1,
            p_set_layouts: &pipe.set_layout,
        };
        let mut set: VkDescriptorSet = 0;
        unsafe {
            vk_check(
                (self.ctx.inner.dev.allocate_descriptor_sets)(
                    self.ctx.inner.device,
                    &alloc_info,
                    &mut set,
                ),
                "vkAllocateDescriptorSets",
            )?;
        }
        self.sets_used += 1;
        self.descs_used += need_descs;

        let buf_infos: Vec<VkDescriptorBufferInfo> = buffers
            .iter()
            .map(|b| VkDescriptorBufferInfo {
                buffer: b.buffer,
                offset: 0,
                range: VK_WHOLE_SIZE,
            })
            .collect();
        let writes: Vec<VkWriteDescriptorSet> = buf_infos
            .iter()
            .enumerate()
            .map(|(i, bi)| VkWriteDescriptorSet {
                s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                p_next: ptr::null(),
                dst_set: set,
                dst_binding: i as u32,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                p_image_info: ptr::null(),
                p_buffer_info: bi,
                p_texel_buffer_view: ptr::null(),
            })
            .collect();

        unsafe {
            (self.ctx.inner.dev.update_descriptor_sets)(
                self.ctx.inner.device,
                writes.len() as u32,
                writes.as_ptr(),
                0,
                ptr::null(),
            );
            if self.has_dispatched {
                let barrier = VkMemoryBarrier {
                    s_type: VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                    p_next: ptr::null(),
                    src_access_mask: VK_ACCESS_SHADER_WRITE_BIT,
                    dst_access_mask: VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                };
                (self.ctx.inner.dev.cmd_pipeline_barrier)(
                    self.cmd,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    0,
                    1,
                    &barrier,
                    0,
                    ptr::null(),
                    0,
                    ptr::null(),
                );
            }
            (self.ctx.inner.dev.cmd_bind_pipeline)(
                self.cmd,
                VK_PIPELINE_BIND_POINT_COMPUTE,
                pipe.pipeline,
            );
            (self.ctx.inner.dev.cmd_bind_descriptor_sets)(
                self.cmd,
                VK_PIPELINE_BIND_POINT_COMPUTE,
                pipe.layout,
                0,
                1,
                &set,
                0,
                ptr::null(),
            );
            if !push_constants.is_empty() {
                (self.ctx.inner.dev.cmd_push_constants)(
                    self.cmd,
                    pipe.layout,
                    VK_SHADER_STAGE_COMPUTE_BIT,
                    0,
                    push_constants.len() as u32,
                    push_constants.as_ptr().cast(),
                );
            }
            (self.ctx.inner.dev.cmd_dispatch)(self.cmd, gx, gy, gz);
        }
        self.has_dispatched = true;
        Ok(())
    }
}

fn as_bytes<T>(val: &T) -> &[u8] {
    unsafe { std::slice::from_raw_parts((val as *const T).cast::<u8>(), std::mem::size_of::<T>()) }
}

fn create_instance(entry: &VkEntry) -> Result<VkInstance> {
    let app_name = CString::new("radian").unwrap();
    let app_info = VkApplicationInfo {
        s_type: VK_STRUCTURE_TYPE_APPLICATION_INFO,
        p_next: ptr::null(),
        p_application_name: app_name.as_ptr(),
        application_version: 1,
        p_engine_name: app_name.as_ptr(),
        engine_version: 1,
        api_version: VK_API_VERSION_1_1,
    };
    let ci = VkInstanceCreateInfo {
        s_type: VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        p_next: ptr::null(),
        flags: 0,
        p_application_info: &app_info,
        enabled_layer_count: 0,
        pp_enabled_layer_names: ptr::null(),
        enabled_extension_count: 0,
        pp_enabled_extension_names: ptr::null(),
    };
    let mut instance: VkInstance = ptr::null_mut();
    unsafe {
        vk_check(
            (entry.create_instance)(&ci, ptr::null(), &mut instance),
            "vkCreateInstance",
        )?;
    }
    Ok(instance)
}

unsafe fn enumerate_devices_with(
    inst: &VkInstanceFns,
    instance: VkInstance,
) -> Result<Vec<VulkanDeviceInfo>> {
    let mut count = 0_u32;
    vk_check(
        (inst.enumerate_physical_devices)(instance, &mut count, ptr::null_mut()),
        "vkEnumeratePhysicalDevices(count)",
    )?;
    if count == 0 {
        return Ok(Vec::new());
    }
    let mut phys = vec![ptr::null_mut(); count as usize];
    vk_check(
        (inst.enumerate_physical_devices)(instance, &mut count, phys.as_mut_ptr()),
        "vkEnumeratePhysicalDevices",
    )?;
    let mut out = Vec::new();
    for pdev in phys {
        if let Some(mut info) = inspect_physical_device(inst, pdev) {
            info.index = out.len();
            out.push(info);
        }
    }
    Ok(out)
}

unsafe fn inspect_physical_device(
    inst: &VkInstanceFns,
    phys: VkPhysicalDevice,
) -> Option<VulkanDeviceInfo> {
    let mut props: VkPhysicalDeviceProperties = std::mem::zeroed();
    (inst.get_physical_device_properties)(phys, &mut props);

    let mut q_count = 0_u32;
    (inst.get_physical_device_queue_family_properties)(phys, &mut q_count, ptr::null_mut());
    if q_count == 0 {
        return None;
    }
    let mut q_props = vec![VkQueueFamilyProperties::default(); q_count as usize];
    (inst.get_physical_device_queue_family_properties)(phys, &mut q_count, q_props.as_mut_ptr());
    let compute_q = q_props
        .iter()
        .position(|q| q.queue_count > 0 && (q.queue_flags & VK_QUEUE_COMPUTE_BIT) != 0)?;

    Some(VulkanDeviceInfo {
        index: 0,
        name: c_char_array_to_string(&props.device_name),
        vendor_id: props.vendor_id,
        device_id: props.device_id,
        device_type: props.device_type,
        api_version: props.api_version,
        compute_queue_family: compute_q as u32,
    })
}

fn infer_specialization(info: &VulkanDeviceInfo) -> VulkanSpecialization {
    if info.vendor_id == AMD_VENDOR_ID {
        let lower = info.name.to_ascii_lowercase();
        let hex_id = format!("0x{:04x}", info.device_id);
        let probe = probe_system();
        if let Some(dev) = probe
            .devices
            .iter()
            .find(|d| {
                let gfx = d.arch.gfx_name();
                (gfx != "unknown" && lower.contains(gfx))
                    || d.name.to_ascii_lowercase().contains(&hex_id)
            })
            .or_else(|| {
                (probe.devices.len() == 1 || info.device_type != VK_PHYSICAL_DEVICE_TYPE_CPU)
                    .then(|| probe.devices.get(info.index))
                    .flatten()
            })
        {
            if dev.arch != AmdArch::Unknown {
                return VulkanSpecialization::from_arch(dev.arch);
            }
        }
        if matches!(info.device_id, 0x67c0..=0x67ff | 0x6980..=0x699f)
            || lower.contains("polaris")
            || lower.contains("ellesmere")
            || lower.contains("baffin")
        {
            return VulkanSpecialization::tier3_strict();
        }
        if matches!(info.device_id, 0x66a0..=0x66af) {
            return VulkanSpecialization::from_arch(AmdArch::Gfx906);
        }
        if matches!(info.device_id, 0x6860..=0x687f | 0x15d8 | 0x15dd) || lower.contains("vega") {
            return VulkanSpecialization::from_arch(AmdArch::Gfx900);
        }
        return VulkanSpecialization::from_arch(AmdArch::Gfx1010);
    }
    VulkanSpecialization::default()
}

fn find_memory_type(
    props: &VkPhysicalDeviceMemoryProperties,
    type_bits: u32,
    required_flags: u32,
) -> Option<u32> {
    (0..props.memory_type_count).find(|&i| {
        (type_bits & (1_u32 << i)) != 0
            && (props.memory_types[i as usize].property_flags & required_flags) == required_flags
    })
}

fn create_descriptor_pool(
    inner: &VkDeviceInner,
    max_sets: u32,
    max_descs: u32,
) -> Result<VkDescriptorPool> {
    let size = VkDescriptorPoolSize {
        ty: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        descriptor_count: max_descs,
    };
    let ci = VkDescriptorPoolCreateInfo {
        s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        p_next: ptr::null(),
        flags: 0,
        max_sets,
        pool_size_count: 1,
        p_pool_sizes: &size,
    };
    let mut pool: VkDescriptorPool = 0;
    unsafe {
        vk_check(
            (inner.dev.create_descriptor_pool)(inner.device, &ci, ptr::null(), &mut pool),
            "vkCreateDescriptorPool",
        )?;
    }
    Ok(pool)
}

fn alloc_command_buffer(inner: &VkDeviceInner) -> Result<VkCommandBuffer> {
    let _p = inner
        .pool_lock
        .lock()
        .map_err(|_| RadianError::BackendUnavailable("Vulkan pool mutex poisoned".into()))?;
    let ai = VkCommandBufferAllocateInfo {
        s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        p_next: ptr::null(),
        command_pool: inner.command_pool,
        level: VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        command_buffer_count: 1,
    };
    let mut cmd: VkCommandBuffer = ptr::null_mut();
    unsafe {
        vk_check(
            (inner.dev.allocate_command_buffers)(inner.device, &ai, &mut cmd),
            "vkAllocateCommandBuffers",
        )?;
    }
    Ok(cmd)
}

fn build_pipeline(
    inner: &VkDeviceInner,
    shader_name: &str,
    num_bindings: u32,
    push_constant_size: u32,
    spec: &VulkanSpecialization,
) -> Result<ComputePipeline> {
    let words = load_or_compile_shader_words(shader_name)?;
    let sm_ci = VkShaderModuleCreateInfo {
        s_type: VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        p_next: ptr::null(),
        flags: 0,
        code_size: words.len() * 4,
        p_code: words.as_ptr(),
    };
    let mut module: VkShaderModule = 0;
    unsafe {
        vk_check(
            (inner.dev.create_shader_module)(inner.device, &sm_ci, ptr::null(), &mut module),
            shader_name,
        )?;
    }

    let bindings: Vec<VkDescriptorSetLayoutBinding> = (0..num_bindings)
        .map(|b| VkDescriptorSetLayoutBinding {
            binding: b,
            descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            descriptor_count: 1,
            stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
            p_immutable_samplers: ptr::null(),
        })
        .collect();
    let dsl_ci = VkDescriptorSetLayoutCreateInfo {
        s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        p_next: ptr::null(),
        flags: 0,
        binding_count: num_bindings,
        p_bindings: bindings.as_ptr(),
    };
    let mut set_layout: VkDescriptorSetLayout = 0;
    unsafe {
        vk_check(
            (inner.dev.create_descriptor_set_layout)(
                inner.device,
                &dsl_ci,
                ptr::null(),
                &mut set_layout,
            ),
            "vkCreateDescriptorSetLayout",
        )?;
    }

    let pc_range = VkPushConstantRange {
        stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
        offset: 0,
        size: push_constant_size,
    };
    let pl_ci = VkPipelineLayoutCreateInfo {
        s_type: VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        p_next: ptr::null(),
        flags: 0,
        set_layout_count: 1,
        p_set_layouts: &set_layout,
        push_constant_range_count: u32::from(push_constant_size > 0),
        p_push_constant_ranges: if push_constant_size > 0 {
            &pc_range
        } else {
            ptr::null()
        },
    };
    let mut layout: VkPipelineLayout = 0;
    unsafe {
        vk_check(
            (inner.dev.create_pipeline_layout)(inner.device, &pl_ci, ptr::null(), &mut layout),
            "vkCreatePipelineLayout",
        )?;
    }

    let entries = [
        VkSpecializationMapEntry {
            constant_id: 0,
            offset: 0,
            size: 4,
        },
        VkSpecializationMapEntry {
            constant_id: 1,
            offset: 4,
            size: 4,
        },
        VkSpecializationMapEntry {
            constant_id: 2,
            offset: 8,
            size: 4,
        },
        VkSpecializationMapEntry {
            constant_id: 3,
            offset: 12,
            size: 4,
        },
    ];
    let spec_info = VkSpecializationInfo {
        map_entry_count: entries.len() as u32,
        p_map_entries: entries.as_ptr(),
        data_size: std::mem::size_of::<VulkanSpecialization>(),
        p_data: (spec as *const VulkanSpecialization).cast(),
    };
    let entry_name = CString::new("main").unwrap();
    let cp_ci = VkComputePipelineCreateInfo {
        s_type: VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        p_next: ptr::null(),
        flags: 0,
        stage: VkPipelineShaderStageCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            stage: VK_SHADER_STAGE_COMPUTE_BIT,
            module,
            p_name: entry_name.as_ptr(),
            p_specialization_info: &spec_info,
        },
        layout,
        base_pipeline_handle: 0,
        base_pipeline_index: -1,
    };
    let mut pipeline: VkPipeline = 0;
    let res = unsafe {
        (inner.dev.create_compute_pipelines)(inner.device, 0, 1, &cp_ci, ptr::null(), &mut pipeline)
    };
    unsafe {
        (inner.dev.destroy_shader_module)(inner.device, module, ptr::null());
    }
    if let Err(e) = vk_check(res, shader_name) {
        unsafe {
            (inner.dev.destroy_pipeline_layout)(inner.device, layout, ptr::null());
            (inner.dev.destroy_descriptor_set_layout)(inner.device, set_layout, ptr::null());
        }
        return Err(e);
    }

    let _ = VK_FALSE;
    Ok(ComputePipeline {
        set_layout,
        layout,
        pipeline,
        num_bindings,
        push_constant_size,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vulkan_specialization_matches_amd_tiers() {
        let polaris = VulkanSpecialization::from_arch(AmdArch::Gfx803);
        assert_eq!(polaris.subgroup_size, 64);
        assert_eq!(polaris.use_fp16, 0);
        assert_eq!(polaris.use_dot4, 0);
        assert_eq!(polaris.use_coopmat, 0);

        let vega = VulkanSpecialization::from_arch(AmdArch::Gfx906);
        assert_eq!(vega.subgroup_size, 64);
        assert_eq!(vega.use_fp16, 1);
        assert_eq!(vega.use_dot4, 1);

        let rdna1 = VulkanSpecialization::from_arch(AmdArch::Gfx1010);
        assert_eq!(rdna1.subgroup_size, 32);
        assert_eq!(rdna1.use_fp16, 1);
        assert_eq!(rdna1.use_dot4, 1);
        assert_eq!(rdna1.use_coopmat, 0);

        let rdna3 = VulkanSpecialization::from_arch(AmdArch::Gfx1100);
        assert_eq!(rdna3.subgroup_size, 32);
        assert_eq!(rdna3.use_coopmat, 1);
    }

    #[test]
    fn vulkan_compute_smoke_and_graph_replay_if_available() {
        let Ok(ctx) = VulkanContext::new_with_spec(0, VulkanSpecialization::tier3_strict()) else {
            // Gracefully skip on headless hosts lacking Vulkan ICD or glslc (e.g. GitHub CPU CI).
            return;
        };

        // Test add + silu_mul inside a single reusable VulkanCommandGraph.
        let mut d_a = ctx.upload_f32(&[1.0, 2.0, -1.0, 0.5]).unwrap();
        let d_b = ctx.upload_f32(&[0.5, -1.0, 2.0, 1.5]).unwrap();
        let graph = ctx
            .record_graph(|rec| rec.add_inplace(&d_a, &d_b, 4))
            .unwrap();
        ctx.submit_graph(&graph).unwrap();
        let mut out = [0.0_f32; 4];
        d_a.download_f32(&mut out).unwrap();
        assert!((out[0] - 1.5).abs() < 1e-5);
        assert!((out[1] - 1.0).abs() < 1e-5);

        // Replay the exact same pre-recorded graph a second time (in-place accumulation).
        ctx.submit_graph(&graph).unwrap();
        d_a.download_f32(&mut out).unwrap();
        assert!((out[0] - 2.0).abs() < 1e-5);
        assert!((out[1] - 0.0).abs() < 1e-5);

        // Test F32 GEMV (2x3)
        let d_w = ctx.upload_f32(&[1.0, 2.0, 3.0, -1.0, 0.5, 2.0]).unwrap();
        let d_x = ctx.upload_f32(&[2.0, -1.0, 4.0]).unwrap();
        let d_y = ctx.alloc_f32(2).unwrap();
        ctx.gemv_quant(&d_y, &d_w, GgmlType::F32, 2, 3, &d_x)
            .unwrap();
        let mut y = [0.0_f32; 2];
        d_y.download_f32(&mut y).unwrap();
        assert!((y[0] - 12.0).abs() < 1e-4);
        assert!((y[1] - 5.5).abs() < 1e-4);
        let _ = d_a.zero_fill();
    }
}
