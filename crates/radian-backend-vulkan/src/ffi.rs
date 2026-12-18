use std::ffi::{c_char, c_void, CStr, CString};

use radian_core::{RadianError, Result};

pub type VkResult = i32;
pub type VkBool32 = u32;
pub type VkFlags = u32;
pub type VkDeviceSize = u64;

// Dispatchable handles (pointer-sized)
pub type VkInstance = *mut c_void;
pub type VkPhysicalDevice = *mut c_void;
pub type VkDevice = *mut c_void;
pub type VkQueue = *mut c_void;
pub type VkCommandBuffer = *mut c_void;

// Non-dispatchable handles (always 64-bit per Vulkan spec)
pub type VkBuffer = u64;
pub type VkDeviceMemory = u64;
pub type VkShaderModule = u64;
pub type VkDescriptorSetLayout = u64;
pub type VkPipelineLayout = u64;
pub type VkPipelineCache = u64;
pub type VkPipeline = u64;
pub type VkDescriptorPool = u64;
pub type VkDescriptorSet = u64;
pub type VkCommandPool = u64;
pub type VkFence = u64;
pub type VkSemaphore = u64;

pub const VK_SUCCESS: VkResult = 0;
pub const VK_FALSE: VkBool32 = 0;
pub const VK_TRUE: VkBool32 = 1;
pub const VK_WHOLE_SIZE: VkDeviceSize = u64::MAX;
pub const VK_API_VERSION_1_1: u32 = 4_198_400;

pub const VK_STRUCTURE_TYPE_APPLICATION_INFO: u32 = 0;
pub const VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO: u32 = 1;
pub const VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO: u32 = 2;
pub const VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO: u32 = 3;
pub const VK_STRUCTURE_TYPE_SUBMIT_INFO: u32 = 4;
pub const VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO: u32 = 5;
pub const VK_STRUCTURE_TYPE_FENCE_CREATE_INFO: u32 = 8;
pub const VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO: u32 = 12;
pub const VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO: u32 = 16;
pub const VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO: u32 = 18;
pub const VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO: u32 = 29;
pub const VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO: u32 = 30;
pub const VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO: u32 = 32;
pub const VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO: u32 = 33;
pub const VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO: u32 = 34;
pub const VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET: u32 = 35;
pub const VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO: u32 = 39;
pub const VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO: u32 = 40;
pub const VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO: u32 = 42;
pub const VK_STRUCTURE_TYPE_MEMORY_BARRIER: u32 = 46;

pub const VK_QUEUE_COMPUTE_BIT: VkFlags = 2;
pub const VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT: VkFlags = 1;
pub const VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT: VkFlags = 2;
pub const VK_MEMORY_PROPERTY_HOST_COHERENT_BIT: VkFlags = 4;
pub const VK_BUFFER_USAGE_STORAGE_BUFFER_BIT: VkFlags = 32;
pub const VK_SHARING_MODE_EXCLUSIVE: u32 = 0;
pub const VK_DESCRIPTOR_TYPE_STORAGE_BUFFER: u32 = 7;
pub const VK_SHADER_STAGE_COMPUTE_BIT: VkFlags = 32;
pub const VK_PIPELINE_BIND_POINT_COMPUTE: u32 = 1;
pub const VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT: VkFlags = 2;
pub const VK_COMMAND_BUFFER_LEVEL_PRIMARY: u32 = 0;
pub const VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT: VkFlags = 1;
pub const VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT: VkFlags = 2048;
pub const VK_ACCESS_SHADER_READ_BIT: VkFlags = 32;
pub const VK_ACCESS_SHADER_WRITE_BIT: VkFlags = 64;
pub const VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: u32 = 1;
pub const VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: u32 = 2;
pub const VK_PHYSICAL_DEVICE_TYPE_CPU: u32 = 4;

#[repr(C)]
pub struct VkApplicationInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub p_application_name: *const c_char,
    pub application_version: u32,
    pub p_engine_name: *const c_char,
    pub engine_version: u32,
    pub api_version: u32,
}

#[repr(C)]
pub struct VkInstanceCreateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub flags: VkFlags,
    pub p_application_info: *const VkApplicationInfo,
    pub enabled_layer_count: u32,
    pub pp_enabled_layer_names: *const *const c_char,
    pub enabled_extension_count: u32,
    pub pp_enabled_extension_names: *const *const c_char,
}

#[repr(C, align(8))]
pub struct VkPhysicalDeviceProperties {
    pub api_version: u32,
    pub driver_version: u32,
    pub vendor_id: u32,
    pub device_id: u32,
    pub device_type: u32,
    pub device_name: [c_char; 256],
    pub _rest: [u8; 824 - 276],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkMemoryType {
    pub property_flags: VkFlags,
    pub heap_index: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkMemoryHeap {
    pub size: VkDeviceSize,
    pub flags: VkFlags,
}

#[repr(C)]
pub struct VkPhysicalDeviceMemoryProperties {
    pub memory_type_count: u32,
    pub memory_types: [VkMemoryType; 32],
    pub memory_heap_count: u32,
    pub memory_heaps: [VkMemoryHeap; 16],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct VkExtent3D {
    pub width: u32,
    pub height: u32,
    pub depth: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct VkQueueFamilyProperties {
    pub queue_flags: VkFlags,
    pub queue_count: u32,
    pub timestamp_valid_bits: u32,
    pub min_image_transfer_granularity: VkExtent3D,
}

#[repr(C)]
pub struct VkDeviceQueueCreateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub flags: VkFlags,
    pub queue_family_index: u32,
    pub queue_count: u32,
    pub p_queue_priorities: *const f32,
}

#[repr(C)]
pub struct VkDeviceCreateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub flags: VkFlags,
    pub queue_create_info_count: u32,
    pub p_queue_create_infos: *const VkDeviceQueueCreateInfo,
    pub enabled_layer_count: u32,
    pub pp_enabled_layer_names: *const *const c_char,
    pub enabled_extension_count: u32,
    pub pp_enabled_extension_names: *const *const c_char,
    pub p_enabled_features: *const c_void,
}

#[repr(C)]
pub struct VkBufferCreateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub flags: VkFlags,
    pub size: VkDeviceSize,
    pub usage: VkFlags,
    pub sharing_mode: u32,
    pub queue_family_index_count: u32,
    pub p_queue_family_indices: *const u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct VkMemoryRequirements {
    pub size: VkDeviceSize,
    pub alignment: VkDeviceSize,
    pub memory_type_bits: u32,
}

#[repr(C)]
pub struct VkMemoryAllocateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub allocation_size: VkDeviceSize,
    pub memory_type_index: u32,
}

#[repr(C)]
pub struct VkShaderModuleCreateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub flags: VkFlags,
    pub code_size: usize,
    pub p_code: *const u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkDescriptorSetLayoutBinding {
    pub binding: u32,
    pub descriptor_type: u32,
    pub descriptor_count: u32,
    pub stage_flags: VkFlags,
    pub p_immutable_samplers: *const c_void,
}

#[repr(C)]
pub struct VkDescriptorSetLayoutCreateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub flags: VkFlags,
    pub binding_count: u32,
    pub p_bindings: *const VkDescriptorSetLayoutBinding,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkPushConstantRange {
    pub stage_flags: VkFlags,
    pub offset: u32,
    pub size: u32,
}

#[repr(C)]
pub struct VkPipelineLayoutCreateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub flags: VkFlags,
    pub set_layout_count: u32,
    pub p_set_layouts: *const VkDescriptorSetLayout,
    pub push_constant_range_count: u32,
    pub p_push_constant_ranges: *const VkPushConstantRange,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkSpecializationMapEntry {
    pub constant_id: u32,
    pub offset: u32,
    pub size: usize,
}

#[repr(C)]
pub struct VkSpecializationInfo {
    pub map_entry_count: u32,
    pub p_map_entries: *const VkSpecializationMapEntry,
    pub data_size: usize,
    pub p_data: *const c_void,
}

#[repr(C)]
pub struct VkPipelineShaderStageCreateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub flags: VkFlags,
    pub stage: VkFlags,
    pub module: VkShaderModule,
    pub p_name: *const c_char,
    pub p_specialization_info: *const VkSpecializationInfo,
}

#[repr(C)]
pub struct VkComputePipelineCreateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub flags: VkFlags,
    pub stage: VkPipelineShaderStageCreateInfo,
    pub layout: VkPipelineLayout,
    pub base_pipeline_handle: VkPipeline,
    pub base_pipeline_index: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkDescriptorPoolSize {
    pub ty: u32,
    pub descriptor_count: u32,
}

#[repr(C)]
pub struct VkDescriptorPoolCreateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub flags: VkFlags,
    pub max_sets: u32,
    pub pool_size_count: u32,
    pub p_pool_sizes: *const VkDescriptorPoolSize,
}

#[repr(C)]
pub struct VkDescriptorSetAllocateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub descriptor_pool: VkDescriptorPool,
    pub descriptor_set_count: u32,
    pub p_set_layouts: *const VkDescriptorSetLayout,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkDescriptorBufferInfo {
    pub buffer: VkBuffer,
    pub offset: VkDeviceSize,
    pub range: VkDeviceSize,
}

#[repr(C)]
pub struct VkWriteDescriptorSet {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub dst_set: VkDescriptorSet,
    pub dst_binding: u32,
    pub dst_array_element: u32,
    pub descriptor_count: u32,
    pub descriptor_type: u32,
    pub p_image_info: *const c_void,
    pub p_buffer_info: *const VkDescriptorBufferInfo,
    pub p_texel_buffer_view: *const c_void,
}

#[repr(C)]
pub struct VkCommandPoolCreateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub flags: VkFlags,
    pub queue_family_index: u32,
}

#[repr(C)]
pub struct VkCommandBufferAllocateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub command_pool: VkCommandPool,
    pub level: u32,
    pub command_buffer_count: u32,
}

#[repr(C)]
pub struct VkCommandBufferBeginInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub flags: VkFlags,
    pub p_inheritance_info: *const c_void,
}

#[repr(C)]
pub struct VkMemoryBarrier {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub src_access_mask: VkFlags,
    pub dst_access_mask: VkFlags,
}

#[repr(C)]
pub struct VkSubmitInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub wait_semaphore_count: u32,
    pub p_wait_semaphores: *const VkSemaphore,
    pub p_wait_dst_stage_mask: *const VkFlags,
    pub command_buffer_count: u32,
    pub p_command_buffers: *const VkCommandBuffer,
    pub signal_semaphore_count: u32,
    pub p_signal_semaphores: *const VkSemaphore,
}

#[repr(C)]
pub struct VkFenceCreateInfo {
    pub s_type: u32,
    pub p_next: *const c_void,
    pub flags: VkFlags,
}

pub type FnVkGetInstanceProcAddr = unsafe extern "C" fn(VkInstance, *const c_char) -> *const c_void;
pub type FnVkGetDeviceProcAddr = unsafe extern "C" fn(VkDevice, *const c_char) -> *const c_void;
pub type FnVkCreateInstance =
    unsafe extern "C" fn(*const VkInstanceCreateInfo, *const c_void, *mut VkInstance) -> VkResult;
pub type FnVkDestroyInstance = unsafe extern "C" fn(VkInstance, *const c_void);
pub type FnVkEnumeratePhysicalDevices =
    unsafe extern "C" fn(VkInstance, *mut u32, *mut VkPhysicalDevice) -> VkResult;
pub type FnVkGetPhysicalDeviceProperties =
    unsafe extern "C" fn(VkPhysicalDevice, *mut VkPhysicalDeviceProperties);
pub type FnVkGetPhysicalDeviceMemoryProperties =
    unsafe extern "C" fn(VkPhysicalDevice, *mut VkPhysicalDeviceMemoryProperties);
pub type FnVkGetPhysicalDeviceQueueFamilyProperties =
    unsafe extern "C" fn(VkPhysicalDevice, *mut u32, *mut VkQueueFamilyProperties);
pub type FnVkCreateDevice = unsafe extern "C" fn(
    VkPhysicalDevice,
    *const VkDeviceCreateInfo,
    *const c_void,
    *mut VkDevice,
) -> VkResult;
pub type FnVkDestroyDevice = unsafe extern "C" fn(VkDevice, *const c_void);
pub type FnVkGetDeviceQueue = unsafe extern "C" fn(VkDevice, u32, u32, *mut VkQueue);
pub type FnVkQueueSubmit =
    unsafe extern "C" fn(VkQueue, u32, *const VkSubmitInfo, VkFence) -> VkResult;
pub type FnVkDeviceWaitIdle = unsafe extern "C" fn(VkDevice) -> VkResult;
pub type FnVkCreateBuffer = unsafe extern "C" fn(
    VkDevice,
    *const VkBufferCreateInfo,
    *const c_void,
    *mut VkBuffer,
) -> VkResult;
pub type FnVkDestroyBuffer = unsafe extern "C" fn(VkDevice, VkBuffer, *const c_void);
pub type FnVkGetBufferMemoryRequirements =
    unsafe extern "C" fn(VkDevice, VkBuffer, *mut VkMemoryRequirements);
pub type FnVkAllocateMemory = unsafe extern "C" fn(
    VkDevice,
    *const VkMemoryAllocateInfo,
    *const c_void,
    *mut VkDeviceMemory,
) -> VkResult;
pub type FnVkFreeMemory = unsafe extern "C" fn(VkDevice, VkDeviceMemory, *const c_void);
pub type FnVkBindBufferMemory =
    unsafe extern "C" fn(VkDevice, VkBuffer, VkDeviceMemory, VkDeviceSize) -> VkResult;
pub type FnVkMapMemory = unsafe extern "C" fn(
    VkDevice,
    VkDeviceMemory,
    VkDeviceSize,
    VkDeviceSize,
    VkFlags,
    *mut *mut c_void,
) -> VkResult;
pub type FnVkUnmapMemory = unsafe extern "C" fn(VkDevice, VkDeviceMemory);
pub type FnVkCreateShaderModule = unsafe extern "C" fn(
    VkDevice,
    *const VkShaderModuleCreateInfo,
    *const c_void,
    *mut VkShaderModule,
) -> VkResult;
pub type FnVkDestroyShaderModule = unsafe extern "C" fn(VkDevice, VkShaderModule, *const c_void);
pub type FnVkCreateDescriptorSetLayout = unsafe extern "C" fn(
    VkDevice,
    *const VkDescriptorSetLayoutCreateInfo,
    *const c_void,
    *mut VkDescriptorSetLayout,
) -> VkResult;
pub type FnVkDestroyDescriptorSetLayout =
    unsafe extern "C" fn(VkDevice, VkDescriptorSetLayout, *const c_void);
pub type FnVkCreatePipelineLayout = unsafe extern "C" fn(
    VkDevice,
    *const VkPipelineLayoutCreateInfo,
    *const c_void,
    *mut VkPipelineLayout,
) -> VkResult;
pub type FnVkDestroyPipelineLayout =
    unsafe extern "C" fn(VkDevice, VkPipelineLayout, *const c_void);
pub type FnVkCreateComputePipelines = unsafe extern "C" fn(
    VkDevice,
    VkPipelineCache,
    u32,
    *const VkComputePipelineCreateInfo,
    *const c_void,
    *mut VkPipeline,
) -> VkResult;
pub type FnVkDestroyPipeline = unsafe extern "C" fn(VkDevice, VkPipeline, *const c_void);
pub type FnVkCreateDescriptorPool = unsafe extern "C" fn(
    VkDevice,
    *const VkDescriptorPoolCreateInfo,
    *const c_void,
    *mut VkDescriptorPool,
) -> VkResult;
pub type FnVkDestroyDescriptorPool =
    unsafe extern "C" fn(VkDevice, VkDescriptorPool, *const c_void);
pub type FnVkResetDescriptorPool =
    unsafe extern "C" fn(VkDevice, VkDescriptorPool, VkFlags) -> VkResult;
pub type FnVkAllocateDescriptorSets = unsafe extern "C" fn(
    VkDevice,
    *const VkDescriptorSetAllocateInfo,
    *mut VkDescriptorSet,
) -> VkResult;
pub type FnVkUpdateDescriptorSets =
    unsafe extern "C" fn(VkDevice, u32, *const VkWriteDescriptorSet, u32, *const c_void);
pub type FnVkCreateCommandPool = unsafe extern "C" fn(
    VkDevice,
    *const VkCommandPoolCreateInfo,
    *const c_void,
    *mut VkCommandPool,
) -> VkResult;
pub type FnVkDestroyCommandPool = unsafe extern "C" fn(VkDevice, VkCommandPool, *const c_void);
pub type FnVkAllocateCommandBuffers = unsafe extern "C" fn(
    VkDevice,
    *const VkCommandBufferAllocateInfo,
    *mut VkCommandBuffer,
) -> VkResult;
pub type FnVkFreeCommandBuffers =
    unsafe extern "C" fn(VkDevice, VkCommandPool, u32, *const VkCommandBuffer);
pub type FnVkBeginCommandBuffer =
    unsafe extern "C" fn(VkCommandBuffer, *const VkCommandBufferBeginInfo) -> VkResult;
pub type FnVkEndCommandBuffer = unsafe extern "C" fn(VkCommandBuffer) -> VkResult;
pub type FnVkResetCommandBuffer = unsafe extern "C" fn(VkCommandBuffer, VkFlags) -> VkResult;
pub type FnVkCmdBindPipeline = unsafe extern "C" fn(VkCommandBuffer, u32, VkPipeline);
pub type FnVkCmdBindDescriptorSets = unsafe extern "C" fn(
    VkCommandBuffer,
    u32,
    VkPipelineLayout,
    u32,
    u32,
    *const VkDescriptorSet,
    u32,
    *const u32,
);
pub type FnVkCmdPushConstants =
    unsafe extern "C" fn(VkCommandBuffer, VkPipelineLayout, VkFlags, u32, u32, *const c_void);
pub type FnVkCmdDispatch = unsafe extern "C" fn(VkCommandBuffer, u32, u32, u32);
pub type FnVkCmdPipelineBarrier = unsafe extern "C" fn(
    VkCommandBuffer,
    VkFlags,
    VkFlags,
    VkFlags,
    u32,
    *const VkMemoryBarrier,
    u32,
    *const c_void,
    u32,
    *const c_void,
);
pub type FnVkCreateFence = unsafe extern "C" fn(
    VkDevice,
    *const VkFenceCreateInfo,
    *const c_void,
    *mut VkFence,
) -> VkResult;
pub type FnVkDestroyFence = unsafe extern "C" fn(VkDevice, VkFence, *const c_void);
pub type FnVkWaitForFences =
    unsafe extern "C" fn(VkDevice, u32, *const VkFence, VkBool32, u64) -> VkResult;
pub type FnVkResetFences = unsafe extern "C" fn(VkDevice, u32, *const VkFence) -> VkResult;

/// Dynamically loaded Vulkan loader entry table (`libvulkan.so.1`, zero compile-time link dep).
pub struct VkEntry {
    #[cfg(target_os = "linux")]
    lib_handle: *mut c_void,
    pub get_instance_proc_addr: FnVkGetInstanceProcAddr,
    pub create_instance: FnVkCreateInstance,
}

unsafe impl Send for VkEntry {}
unsafe impl Sync for VkEntry {}

/// Resolved Vulkan instance function table.
pub struct VkInstanceFns {
    pub destroy_instance: FnVkDestroyInstance,
    pub enumerate_physical_devices: FnVkEnumeratePhysicalDevices,
    pub get_physical_device_properties: FnVkGetPhysicalDeviceProperties,
    pub get_physical_device_memory_properties: FnVkGetPhysicalDeviceMemoryProperties,
    pub get_physical_device_queue_family_properties: FnVkGetPhysicalDeviceQueueFamilyProperties,
    pub create_device: FnVkCreateDevice,
    pub get_device_proc_addr: FnVkGetDeviceProcAddr,
}

/// Resolved Vulkan logical device function table.
pub struct VkDeviceFns {
    pub destroy_device: FnVkDestroyDevice,
    pub get_device_queue: FnVkGetDeviceQueue,
    pub queue_submit: FnVkQueueSubmit,
    pub device_wait_idle: FnVkDeviceWaitIdle,
    pub create_buffer: FnVkCreateBuffer,
    pub destroy_buffer: FnVkDestroyBuffer,
    pub get_buffer_memory_requirements: FnVkGetBufferMemoryRequirements,
    pub allocate_memory: FnVkAllocateMemory,
    pub free_memory: FnVkFreeMemory,
    pub bind_buffer_memory: FnVkBindBufferMemory,
    pub map_memory: FnVkMapMemory,
    pub unmap_memory: FnVkUnmapMemory,
    pub create_shader_module: FnVkCreateShaderModule,
    pub destroy_shader_module: FnVkDestroyShaderModule,
    pub create_descriptor_set_layout: FnVkCreateDescriptorSetLayout,
    pub destroy_descriptor_set_layout: FnVkDestroyDescriptorSetLayout,
    pub create_pipeline_layout: FnVkCreatePipelineLayout,
    pub destroy_pipeline_layout: FnVkDestroyPipelineLayout,
    pub create_compute_pipelines: FnVkCreateComputePipelines,
    pub destroy_pipeline: FnVkDestroyPipeline,
    pub create_descriptor_pool: FnVkCreateDescriptorPool,
    pub destroy_descriptor_pool: FnVkDestroyDescriptorPool,
    pub reset_descriptor_pool: FnVkResetDescriptorPool,
    pub allocate_descriptor_sets: FnVkAllocateDescriptorSets,
    pub update_descriptor_sets: FnVkUpdateDescriptorSets,
    pub create_command_pool: FnVkCreateCommandPool,
    pub destroy_command_pool: FnVkDestroyCommandPool,
    pub allocate_command_buffers: FnVkAllocateCommandBuffers,
    pub free_command_buffers: FnVkFreeCommandBuffers,
    pub begin_command_buffer: FnVkBeginCommandBuffer,
    pub end_command_buffer: FnVkEndCommandBuffer,
    pub reset_command_buffer: FnVkResetCommandBuffer,
    pub cmd_bind_pipeline: FnVkCmdBindPipeline,
    pub cmd_bind_descriptor_sets: FnVkCmdBindDescriptorSets,
    pub cmd_push_constants: FnVkCmdPushConstants,
    pub cmd_dispatch: FnVkCmdDispatch,
    pub cmd_pipeline_barrier: FnVkCmdPipelineBarrier,
    pub create_fence: FnVkCreateFence,
    pub destroy_fence: FnVkDestroyFence,
    pub wait_for_fences: FnVkWaitForFences,
    pub reset_fences: FnVkResetFences,
}

#[cfg(target_os = "linux")]
mod dl {
    use std::ffi::{c_char, c_int, c_void};

    pub const RTLD_LAZY: c_int = 0x0001;
    pub const RTLD_LOCAL: c_int = 0x0000;

    #[link(name = "dl")]
    extern "C" {
        pub fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        pub fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        pub fn dlclose(handle: *mut c_void) -> c_int;
    }
}

impl VkEntry {
    #[cfg(target_os = "linux")]
    pub fn load() -> Result<Self> {
        let candidates = [
            "libvulkan.so.1",
            "libvulkan.so",
            "/usr/lib/x86_64-linux-gnu/libvulkan.so.1",
            "/usr/lib/aarch64-linux-gnu/libvulkan.so.1",
            "/usr/lib/libvulkan.so.1",
            "/usr/lib64/libvulkan.so.1",
        ];
        let mut lib_handle: *mut c_void = std::ptr::null_mut();
        for cand in candidates {
            if let Ok(cpath) = CString::new(cand) {
                let h = unsafe { dl::dlopen(cpath.as_ptr(), dl::RTLD_LAZY | dl::RTLD_LOCAL) };
                if !h.is_null() {
                    lib_handle = h;
                    break;
                }
            }
        }
        if lib_handle.is_null() {
            return Err(RadianError::BackendUnavailable(
                "could not dynamically load libvulkan.so.1 (Vulkan loader not found)".into(),
            ));
        }

        unsafe {
            let cname = CString::new("vkGetInstanceProcAddr").unwrap();
            let raw = dl::dlsym(lib_handle, cname.as_ptr());
            if raw.is_null() {
                dl::dlclose(lib_handle);
                return Err(RadianError::BackendUnavailable(
                    "missing vkGetInstanceProcAddr in libvulkan.so.1".into(),
                ));
            }
            let get_instance_proc_addr: FnVkGetInstanceProcAddr = std::mem::transmute_copy(&raw);
            let create_instance = load_inst_fn(
                get_instance_proc_addr,
                std::ptr::null_mut(),
                "vkCreateInstance",
            )?;
            Ok(Self {
                lib_handle,
                get_instance_proc_addr,
                create_instance,
            })
        }
    }

    #[cfg(not(target_os = "linux"))]
    pub fn load() -> Result<Self> {
        Err(RadianError::BackendUnavailable(
            "Vulkan dynamic loader backend is currently only supported on Linux".into(),
        ))
    }
}

#[cfg(target_os = "linux")]
impl Drop for VkEntry {
    fn drop(&mut self) {
        if !self.lib_handle.is_null() {
            unsafe {
                dl::dlclose(self.lib_handle);
            }
        }
    }
}

impl VkInstanceFns {
    /// # Safety
    /// `instance` must be a valid `VkInstance` created via `entry.create_instance`.
    pub unsafe fn load(entry: &VkEntry, instance: VkInstance) -> Result<Self> {
        let g = entry.get_instance_proc_addr;
        Ok(Self {
            destroy_instance: load_inst_fn(g, instance, "vkDestroyInstance")?,
            enumerate_physical_devices: load_inst_fn(g, instance, "vkEnumeratePhysicalDevices")?,
            get_physical_device_properties: load_inst_fn(
                g,
                instance,
                "vkGetPhysicalDeviceProperties",
            )?,
            get_physical_device_memory_properties: load_inst_fn(
                g,
                instance,
                "vkGetPhysicalDeviceMemoryProperties",
            )?,
            get_physical_device_queue_family_properties: load_inst_fn(
                g,
                instance,
                "vkGetPhysicalDeviceQueueFamilyProperties",
            )?,
            create_device: load_inst_fn(g, instance, "vkCreateDevice")?,
            get_device_proc_addr: load_inst_fn(g, instance, "vkGetDeviceProcAddr")?,
        })
    }
}

impl VkDeviceFns {
    /// # Safety
    /// `device` must be a valid `VkDevice` created via `inst.create_device`.
    pub unsafe fn load(inst: &VkInstanceFns, device: VkDevice) -> Result<Self> {
        let g = inst.get_device_proc_addr;
        Ok(Self {
            destroy_device: load_dev_fn(g, device, "vkDestroyDevice")?,
            get_device_queue: load_dev_fn(g, device, "vkGetDeviceQueue")?,
            queue_submit: load_dev_fn(g, device, "vkQueueSubmit")?,
            device_wait_idle: load_dev_fn(g, device, "vkDeviceWaitIdle")?,
            create_buffer: load_dev_fn(g, device, "vkCreateBuffer")?,
            destroy_buffer: load_dev_fn(g, device, "vkDestroyBuffer")?,
            get_buffer_memory_requirements: load_dev_fn(
                g,
                device,
                "vkGetBufferMemoryRequirements",
            )?,
            allocate_memory: load_dev_fn(g, device, "vkAllocateMemory")?,
            free_memory: load_dev_fn(g, device, "vkFreeMemory")?,
            bind_buffer_memory: load_dev_fn(g, device, "vkBindBufferMemory")?,
            map_memory: load_dev_fn(g, device, "vkMapMemory")?,
            unmap_memory: load_dev_fn(g, device, "vkUnmapMemory")?,
            create_shader_module: load_dev_fn(g, device, "vkCreateShaderModule")?,
            destroy_shader_module: load_dev_fn(g, device, "vkDestroyShaderModule")?,
            create_descriptor_set_layout: load_dev_fn(g, device, "vkCreateDescriptorSetLayout")?,
            destroy_descriptor_set_layout: load_dev_fn(g, device, "vkDestroyDescriptorSetLayout")?,
            create_pipeline_layout: load_dev_fn(g, device, "vkCreatePipelineLayout")?,
            destroy_pipeline_layout: load_dev_fn(g, device, "vkDestroyPipelineLayout")?,
            create_compute_pipelines: load_dev_fn(g, device, "vkCreateComputePipelines")?,
            destroy_pipeline: load_dev_fn(g, device, "vkDestroyPipeline")?,
            create_descriptor_pool: load_dev_fn(g, device, "vkCreateDescriptorPool")?,
            destroy_descriptor_pool: load_dev_fn(g, device, "vkDestroyDescriptorPool")?,
            reset_descriptor_pool: load_dev_fn(g, device, "vkResetDescriptorPool")?,
            allocate_descriptor_sets: load_dev_fn(g, device, "vkAllocateDescriptorSets")?,
            update_descriptor_sets: load_dev_fn(g, device, "vkUpdateDescriptorSets")?,
            create_command_pool: load_dev_fn(g, device, "vkCreateCommandPool")?,
            destroy_command_pool: load_dev_fn(g, device, "vkDestroyCommandPool")?,
            allocate_command_buffers: load_dev_fn(g, device, "vkAllocateCommandBuffers")?,
            free_command_buffers: load_dev_fn(g, device, "vkFreeCommandBuffers")?,
            begin_command_buffer: load_dev_fn(g, device, "vkBeginCommandBuffer")?,
            end_command_buffer: load_dev_fn(g, device, "vkEndCommandBuffer")?,
            reset_command_buffer: load_dev_fn(g, device, "vkResetCommandBuffer")?,
            cmd_bind_pipeline: load_dev_fn(g, device, "vkCmdBindPipeline")?,
            cmd_bind_descriptor_sets: load_dev_fn(g, device, "vkCmdBindDescriptorSets")?,
            cmd_push_constants: load_dev_fn(g, device, "vkCmdPushConstants")?,
            cmd_dispatch: load_dev_fn(g, device, "vkCmdDispatch")?,
            cmd_pipeline_barrier: load_dev_fn(g, device, "vkCmdPipelineBarrier")?,
            create_fence: load_dev_fn(g, device, "vkCreateFence")?,
            destroy_fence: load_dev_fn(g, device, "vkDestroyFence")?,
            wait_for_fences: load_dev_fn(g, device, "vkWaitForFences")?,
            reset_fences: load_dev_fn(g, device, "vkResetFences")?,
        })
    }
}

unsafe fn load_inst_fn<T>(
    loader: FnVkGetInstanceProcAddr,
    instance: VkInstance,
    name: &str,
) -> Result<T> {
    let cname = CString::new(name).unwrap();
    let ptr = loader(instance, cname.as_ptr());
    if ptr.is_null() {
        return Err(RadianError::BackendUnavailable(format!(
            "missing Vulkan instance function '{name}'"
        )));
    }
    Ok(std::mem::transmute_copy(&ptr))
}

unsafe fn load_dev_fn<T>(loader: FnVkGetDeviceProcAddr, device: VkDevice, name: &str) -> Result<T> {
    let cname = CString::new(name).unwrap();
    let ptr = loader(device, cname.as_ptr());
    if ptr.is_null() {
        return Err(RadianError::BackendUnavailable(format!(
            "missing Vulkan device function '{name}'"
        )));
    }
    Ok(std::mem::transmute_copy(&ptr))
}

pub fn vk_check(res: VkResult, op: &str) -> Result<()> {
    if res == VK_SUCCESS {
        return Ok(());
    }
    Err(RadianError::BackendUnavailable(format!(
        "Vulkan {op} failed with VkResult {res}"
    )))
}

pub fn c_char_array_to_string(buf: &[c_char]) -> String {
    let bytes: Vec<u8> = buf
        .iter()
        .take_while(|&&c| c != 0)
        .map(|&c| c as u8)
        .collect();
    CStr::from_bytes_until_nul(&bytes)
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|_| String::from_utf8_lossy(&bytes).into_owned())
}

#[cfg(all(test, target_pointer_width = "64"))]
mod tests {
    use super::*;
    use std::mem::{align_of, offset_of, size_of};

    #[test]
    fn vulkan_abi_struct_layouts_match_vulkan_1_1_lp64() {
        assert_eq!(size_of::<VkApplicationInfo>(), 48);
        assert_eq!(size_of::<VkInstanceCreateInfo>(), 64);
        assert_eq!(size_of::<VkPhysicalDeviceProperties>(), 824);
        assert_eq!(align_of::<VkPhysicalDeviceProperties>(), 8);
        assert_eq!(offset_of!(VkPhysicalDeviceProperties, device_name), 20);
        assert_eq!(size_of::<VkPhysicalDeviceMemoryProperties>(), 520);
        assert_eq!(
            offset_of!(VkPhysicalDeviceMemoryProperties, memory_types),
            4
        );
        assert_eq!(
            offset_of!(VkPhysicalDeviceMemoryProperties, memory_heap_count),
            260
        );
        assert_eq!(
            offset_of!(VkPhysicalDeviceMemoryProperties, memory_heaps),
            264
        );
        assert_eq!(size_of::<VkQueueFamilyProperties>(), 24);
        assert_eq!(size_of::<VkDeviceQueueCreateInfo>(), 40);
        assert_eq!(size_of::<VkDeviceCreateInfo>(), 72);
        assert_eq!(size_of::<VkBufferCreateInfo>(), 56);
        assert_eq!(size_of::<VkMemoryRequirements>(), 24);
        assert_eq!(size_of::<VkMemoryAllocateInfo>(), 32);
        assert_eq!(size_of::<VkShaderModuleCreateInfo>(), 40);
        assert_eq!(size_of::<VkDescriptorSetLayoutBinding>(), 24);
        assert_eq!(size_of::<VkDescriptorSetLayoutCreateInfo>(), 32);
        assert_eq!(size_of::<VkPushConstantRange>(), 12);
        assert_eq!(size_of::<VkPipelineLayoutCreateInfo>(), 48);
        assert_eq!(size_of::<VkSpecializationMapEntry>(), 16);
        assert_eq!(size_of::<VkSpecializationInfo>(), 32);
        assert_eq!(size_of::<VkPipelineShaderStageCreateInfo>(), 48);
        assert_eq!(size_of::<VkComputePipelineCreateInfo>(), 96);
        assert_eq!(size_of::<VkDescriptorPoolSize>(), 8);
        assert_eq!(size_of::<VkDescriptorPoolCreateInfo>(), 40);
        assert_eq!(size_of::<VkDescriptorSetAllocateInfo>(), 40);
        assert_eq!(size_of::<VkDescriptorBufferInfo>(), 24);
        assert_eq!(size_of::<VkWriteDescriptorSet>(), 64);
        assert_eq!(size_of::<VkCommandPoolCreateInfo>(), 24);
        assert_eq!(size_of::<VkCommandBufferAllocateInfo>(), 32);
        assert_eq!(size_of::<VkCommandBufferBeginInfo>(), 32);
        assert_eq!(size_of::<VkMemoryBarrier>(), 24);
        assert_eq!(size_of::<VkSubmitInfo>(), 72);
        assert_eq!(size_of::<VkFenceCreateInfo>(), 24);
    }
}
