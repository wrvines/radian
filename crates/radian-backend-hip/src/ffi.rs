use std::ffi::{c_char, c_int, c_uint, c_void, CStr, CString};

use radian_core::{RadianError, Result};

pub type HipError = c_int;
pub type HipModule = *mut c_void;
pub type HipFunction = *mut c_void;
pub type HipStream = *mut c_void;
pub type HipGraph = *mut c_void;
pub type HipGraphExec = *mut c_void;

pub const HIP_SUCCESS: HipError = 0;
pub const HIP_MEMCPY_HOST_TO_DEVICE: c_int = 1;
pub const HIP_MEMCPY_DEVICE_TO_HOST: c_int = 2;
pub const HIP_MEMCPY_DEVICE_TO_DEVICE: c_int = 3;
/// `hipStreamCaptureModeGlobal = 0`.
pub const HIP_STREAM_CAPTURE_MODE_GLOBAL: c_int = 0;

type FnHipInit = unsafe extern "C" fn(c_uint) -> HipError;
type FnHipGetDeviceCount = unsafe extern "C" fn(*mut c_int) -> HipError;
type FnHipSetDevice = unsafe extern "C" fn(c_int) -> HipError;
type FnHipDeviceGetName = unsafe extern "C" fn(*mut c_char, c_int, c_int) -> HipError;
type FnHipDeviceGetPciBusId = unsafe extern "C" fn(*mut c_char, c_int, c_int) -> HipError;
type FnHipMalloc = unsafe extern "C" fn(*mut *mut c_void, usize) -> HipError;
type FnHipFree = unsafe extern "C" fn(*mut c_void) -> HipError;
type FnHipMemcpy = unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int) -> HipError;
type FnHipMemcpyAsync =
    unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int, HipStream) -> HipError;
type FnHipMemset = unsafe extern "C" fn(*mut c_void, c_int, usize) -> HipError;
type FnHipMemsetAsync = unsafe extern "C" fn(*mut c_void, c_int, usize, HipStream) -> HipError;
type FnHipDeviceSynchronize = unsafe extern "C" fn() -> HipError;
type FnHipStreamCreate = unsafe extern "C" fn(*mut HipStream) -> HipError;
type FnHipStreamDestroy = unsafe extern "C" fn(HipStream) -> HipError;
type FnHipStreamSynchronize = unsafe extern "C" fn(HipStream) -> HipError;
type FnHipStreamBeginCapture = unsafe extern "C" fn(HipStream, c_int) -> HipError;
type FnHipStreamEndCapture = unsafe extern "C" fn(HipStream, *mut HipGraph) -> HipError;
type FnHipGraphInstantiate = unsafe extern "C" fn(
    *mut HipGraphExec,
    HipGraph,
    *mut *mut c_void,
    *mut c_char,
    usize,
) -> HipError;
type FnHipGraphLaunch = unsafe extern "C" fn(HipGraphExec, HipStream) -> HipError;
type FnHipGraphExecDestroy = unsafe extern "C" fn(HipGraphExec) -> HipError;
type FnHipGraphDestroy = unsafe extern "C" fn(HipGraph) -> HipError;
type FnHipModuleLoad = unsafe extern "C" fn(*mut HipModule, *const c_char) -> HipError;
type FnHipModuleUnload = unsafe extern "C" fn(HipModule) -> HipError;
type FnHipModuleGetFunction =
    unsafe extern "C" fn(*mut HipFunction, HipModule, *const c_char) -> HipError;
type FnHipModuleLaunchKernel = unsafe extern "C" fn(
    HipFunction,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    HipStream,
    *mut *mut c_void,
    *mut *mut c_void,
) -> HipError;
type FnHipGetErrorString = unsafe extern "C" fn(HipError) -> *const c_char;

/// Optional HIP Graph capture/replay function table (loaded dynamically when supported).
pub struct HipGraphApi {
    pub stream_begin_capture: FnHipStreamBeginCapture,
    pub stream_end_capture: FnHipStreamEndCapture,
    pub graph_instantiate: FnHipGraphInstantiate,
    pub graph_launch: FnHipGraphLaunch,
    pub graph_exec_destroy: FnHipGraphExecDestroy,
    pub graph_destroy: FnHipGraphDestroy,
}

/// Dynamically loaded `libamdhip64.so` runtime table (zero compile-time ROCm link dependency).
pub struct HipApi {
    #[cfg(target_os = "linux")]
    lib_handle: *mut c_void,
    pub hip_init: FnHipInit,
    pub hip_get_device_count: FnHipGetDeviceCount,
    pub hip_set_device: FnHipSetDevice,
    pub hip_device_get_name: FnHipDeviceGetName,
    pub hip_device_get_pci_bus_id: FnHipDeviceGetPciBusId,
    pub hip_malloc: FnHipMalloc,
    pub hip_free: FnHipFree,
    pub hip_memcpy: FnHipMemcpy,
    pub hip_memcpy_async: Option<FnHipMemcpyAsync>,
    pub hip_memset: FnHipMemset,
    pub hip_memset_async: Option<FnHipMemsetAsync>,
    pub hip_device_synchronize: FnHipDeviceSynchronize,
    pub hip_stream_create: Option<FnHipStreamCreate>,
    pub hip_stream_destroy: Option<FnHipStreamDestroy>,
    pub hip_stream_synchronize: Option<FnHipStreamSynchronize>,
    pub graph: Option<HipGraphApi>,
    pub hip_module_load: FnHipModuleLoad,
    pub hip_module_unload: FnHipModuleUnload,
    pub hip_module_get_function: FnHipModuleGetFunction,
    pub hip_module_launch_kernel: FnHipModuleLaunchKernel,
    pub hip_get_error_string: FnHipGetErrorString,
}

unsafe impl Send for HipApi {}
unsafe impl Sync for HipApi {}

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

impl HipApi {
    #[cfg(target_os = "linux")]
    pub fn load() -> Result<Self> {
        let mut candidates: Vec<String> = Vec::new();
        if let Ok(rocm_path) = std::env::var("ROCM_PATH") {
            candidates.push(format!("{rocm_path}/lib/libamdhip64.so"));
        }
        candidates.extend([
            "/opt/rocm/lib/libamdhip64.so".to_string(),
            "libamdhip64.so".to_string(),
            "libamdhip64.so.7".to_string(),
            "libamdhip64.so.6".to_string(),
            "/usr/lib/x86_64-linux-gnu/libamdhip64.so".to_string(),
            "/usr/lib/libamdhip64.so".to_string(),
            "/usr/lib64/libamdhip64.so".to_string(),
        ]);

        let mut lib_handle: *mut c_void = std::ptr::null_mut();
        for candidate in &candidates {
            if let Ok(cpath) = CString::new(candidate.as_str()) {
                let handle = unsafe { dl::dlopen(cpath.as_ptr(), dl::RTLD_LAZY | dl::RTLD_LOCAL) };
                if !handle.is_null() {
                    lib_handle = handle;
                    break;
                }
            }
        }

        if lib_handle.is_null() {
            return Err(RadianError::BackendUnavailable(
                "could not dynamically load libamdhip64.so (ROCm runtime not found)".into(),
            ));
        }

        unsafe {
            let graph = (|| -> Option<HipGraphApi> {
                Some(HipGraphApi {
                    stream_begin_capture: try_load_sym(lib_handle, "hipStreamBeginCapture")?,
                    stream_end_capture: try_load_sym(lib_handle, "hipStreamEndCapture")?,
                    graph_instantiate: try_load_sym(lib_handle, "hipGraphInstantiate")?,
                    graph_launch: try_load_sym(lib_handle, "hipGraphLaunch")?,
                    graph_exec_destroy: try_load_sym(lib_handle, "hipGraphExecDestroy")?,
                    graph_destroy: try_load_sym(lib_handle, "hipGraphDestroy")?,
                })
            })();

            let api = Self {
                lib_handle,
                hip_init: load_sym(lib_handle, "hipInit")?,
                hip_get_device_count: load_sym(lib_handle, "hipGetDeviceCount")?,
                hip_set_device: load_sym(lib_handle, "hipSetDevice")?,
                hip_device_get_name: load_sym(lib_handle, "hipDeviceGetName")?,
                hip_device_get_pci_bus_id: load_sym(lib_handle, "hipDeviceGetPCIBusId")?,
                hip_malloc: load_sym(lib_handle, "hipMalloc")?,
                hip_free: load_sym(lib_handle, "hipFree")?,
                hip_memcpy: load_sym(lib_handle, "hipMemcpy")?,
                hip_memcpy_async: try_load_sym(lib_handle, "hipMemcpyAsync"),
                hip_memset: load_sym(lib_handle, "hipMemset")?,
                hip_memset_async: try_load_sym(lib_handle, "hipMemsetAsync"),
                hip_device_synchronize: load_sym(lib_handle, "hipDeviceSynchronize")?,
                hip_stream_create: try_load_sym(lib_handle, "hipStreamCreate"),
                hip_stream_destroy: try_load_sym(lib_handle, "hipStreamDestroy"),
                hip_stream_synchronize: try_load_sym(lib_handle, "hipStreamSynchronize"),
                graph,
                hip_module_load: load_sym(lib_handle, "hipModuleLoad")?,
                hip_module_unload: load_sym(lib_handle, "hipModuleUnload")?,
                hip_module_get_function: load_sym(lib_handle, "hipModuleGetFunction")?,
                hip_module_launch_kernel: load_sym(lib_handle, "hipModuleLaunchKernel")?,
                hip_get_error_string: load_sym(lib_handle, "hipGetErrorString")?,
            };
            api.check((api.hip_init)(0), "hipInit")?;
            Ok(api)
        }
    }

    #[cfg(not(target_os = "linux"))]
    pub fn load() -> Result<Self> {
        Err(RadianError::BackendUnavailable(
            "HIP/ROCm backend is only available on Linux hosts".into(),
        ))
    }

    pub fn check(&self, err: HipError, op: &str) -> Result<()> {
        if err == HIP_SUCCESS {
            return Ok(());
        }
        let msg = unsafe {
            let ptr = (self.hip_get_error_string)(err);
            if ptr.is_null() {
                format!("error code {err}")
            } else {
                CStr::from_ptr(ptr).to_string_lossy().into_owned()
            }
        };
        Err(RadianError::BackendUnavailable(format!(
            "HIP {op} failed: {msg} ({err})"
        )))
    }
}

#[cfg(target_os = "linux")]
impl Drop for HipApi {
    fn drop(&mut self) {
        if !self.lib_handle.is_null() {
            unsafe {
                dl::dlclose(self.lib_handle);
            }
        }
    }
}

#[cfg(target_os = "linux")]
unsafe fn try_load_sym<T>(handle: *mut c_void, name: &str) -> Option<T> {
    let cname = CString::new(name).ok()?;
    let ptr = dl::dlsym(handle, cname.as_ptr());
    if ptr.is_null() {
        return None;
    }
    Some(std::mem::transmute_copy(&ptr))
}

#[cfg(target_os = "linux")]
unsafe fn load_sym<T>(handle: *mut c_void, name: &str) -> Result<T> {
    try_load_sym(handle, name).ok_or_else(|| {
        RadianError::BackendUnavailable(format!("missing symbol '{name}' in libamdhip64.so"))
    })
}
