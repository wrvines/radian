pub mod probe;

use radian_core::{AmdArch, BackendKind, HardwareTier, MatrixCaps, Result, WavefrontSize};

/// Memory tier in Radian's Strata-inspired 3-tier hierarchy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MemoryTier {
    /// Tier 0: Device-local GPU VRAM (Resident Spine, KV/DeltaNet state, Expert Cache).
    Vram,
    /// Tier 1: Pinned host RAM (ReBAR / async SDMA transfer pool & CPU cold compute).
    PinnedHostRam,
    /// Tier 2: NVMe backing store (.strx 4KB-aligned expert packs via io_uring).
    NvmeStorage,
}

/// Logical execution stream kind for compute/transfer overlap.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StreamKind {
    /// Primary matrix/attention/DeltaNet compute stream.
    Compute,
    /// Dedicated SDMA / async transfer stream for overlapping Tier 1 -> Tier 0 expert prefetch.
    DmaCopy,
}

/// Intended usage flags for a HAL buffer allocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BufferUsage {
    pub read_only_weights: bool,
    pub host_visible: bool,
    pub dma_staging: bool,
}

impl BufferUsage {
    pub const WEIGHTS: Self = Self {
        read_only_weights: true,
        host_visible: false,
        dma_staging: false,
    };

    pub const ACTIVATION: Self = Self {
        read_only_weights: false,
        host_visible: false,
        dma_staging: false,
    };

    pub const PINNED_STAGING: Self = Self {
        read_only_weights: false,
        host_visible: true,
        dma_staging: true,
    };
}

/// Allocation descriptor for a HAL buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BufferDesc {
    pub size_bytes: usize,
    pub alignment: usize,
    pub tier: MemoryTier,
    pub usage: BufferUsage,
}

/// Full capability profile of a discovered compute device.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceCapabilities {
    pub index: usize,
    pub name: String,
    pub arch: AmdArch,
    pub tier: HardwareTier,
    pub recommended_backend: BackendKind,
    pub wavefront: WavefrontSize,
    pub matrix_caps: MatrixCaps,
    pub vram_total_bytes: u64,
    pub vram_visible_bytes: u64,
    pub rebar_enabled: bool,
    pub infinity_cache_bytes: Option<u64>,
    pub compute_units: Option<u32>,
    pub pcie_link: Option<String>,
    pub pci_bus_id: Option<String>,
    pub drm_card: Option<String>,
}

/// Strategy for assigning layers and expert caches across one or more devices.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlacementPlan {
    /// Primary device owning the Resident Spine (or first pipeline stage).
    pub primary_device: usize,
    /// Ordered device indices participating in layer/pipeline split.
    pub pipeline_devices: Vec<usize>,
    /// Optional secondary devices acting as Strata-style helper expert caches.
    pub helper_cache_devices: Vec<usize>,
    /// Whether cold RAM-resident MoE experts may execute on the CPU SIMD backend.
    pub allow_cpu_cold_dispatch: bool,
}

impl PlacementPlan {
    pub fn single_device(device_index: usize, allow_cpu_cold_dispatch: bool) -> Self {
        Self {
            primary_device: device_index,
            pipeline_devices: vec![device_index],
            helper_cache_devices: Vec::new(),
            allow_cpu_cold_dispatch,
        }
    }
}

/// Group of one or more compute devices managed together by the runtime.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceGroup {
    pub devices: Vec<DeviceCapabilities>,
    pub placement: PlacementPlan,
}

/// Opaque device buffer handle owned by a backend implementation.
pub trait HalBuffer: Send + Sync {
    fn desc(&self) -> BufferDesc;
    fn device_index(&self) -> usize;
}

/// Backend contract implemented by HIP, Vulkan, and CPU SIMD engines (Phase 1+).
pub trait Backend: Send + Sync {
    fn kind(&self) -> BackendKind;
    fn capabilities(&self) -> &DeviceCapabilities;
    fn allocate(&self, desc: BufferDesc) -> Result<Box<dyn HalBuffer>>;
    fn synchronize(&self, stream: StreamKind) -> Result<()>;
    fn supports_graph_capture(&self) -> bool;
}
