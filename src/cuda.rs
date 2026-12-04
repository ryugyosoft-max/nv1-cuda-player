//! Minimal CUDA driver API binding (nvcuda.dll): just what the NV1 engine needs.
#![allow(non_camel_case_types, non_snake_case)]
use std::ffi::{c_char, c_int, c_uint, c_void, CString};
use std::ptr::null_mut;

type CUresult = c_int;
type CUdevice = c_int;
type CUcontext = *mut c_void;
type CUmodule = *mut c_void;
type CUfunction = *mut c_void;
pub type CUdeviceptr = u64;

#[link(name = "kernel32")]
unsafe extern "system" {
    fn LoadLibraryA(name: *const c_char) -> *mut c_void;
    fn GetProcAddress(m: *mut c_void, name: *const c_char) -> *mut c_void;
}

/// CUDA driver API entry points, loaded from nvcuda.dll at runtime.
struct Api {
    cuInit: unsafe extern "system" fn(c_uint) -> CUresult,
    cuDeviceGet: unsafe extern "system" fn(*mut CUdevice, c_int) -> CUresult,
    cuDeviceGetName: unsafe extern "system" fn(*mut c_char, c_int, CUdevice) -> CUresult,
    cuDeviceGetAttribute: unsafe extern "system" fn(*mut c_int, c_int, CUdevice) -> CUresult,
    cuDevicePrimaryCtxRetain: unsafe extern "system" fn(*mut CUcontext, CUdevice) -> CUresult,
    cuCtxSetCurrent: unsafe extern "system" fn(CUcontext) -> CUresult,
    cuCtxSynchronize: unsafe extern "system" fn() -> CUresult,
    cuModuleLoadData: unsafe extern "system" fn(*mut CUmodule, *const c_void) -> CUresult,
    cuModuleGetFunction: unsafe extern "system" fn(*mut CUfunction, CUmodule, *const c_char) -> CUresult,
    cuMemAlloc_v2: unsafe extern "system" fn(*mut CUdeviceptr, usize) -> CUresult,
    cuMemFree_v2: unsafe extern "system" fn(CUdeviceptr) -> CUresult,
    cuMemcpyHtoD_v2: unsafe extern "system" fn(CUdeviceptr, *const c_void, usize) -> CUresult,
    cuMemcpyDtoH_v2: unsafe extern "system" fn(*mut c_void, CUdeviceptr, usize) -> CUresult,
    cuMemsetD32_v2: unsafe extern "system" fn(CUdeviceptr, c_uint, usize) -> CUresult,
    cuMemGetInfo_v2: unsafe extern "system" fn(*mut usize, *mut usize) -> CUresult,
    cuLaunchKernel: unsafe extern "system" fn(CUfunction, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, *mut c_void, *mut *mut c_void, *mut *mut c_void) -> CUresult,
}

fn api() -> Result<&'static Api, String> {
    static A: std::sync::OnceLock<Result<Api, String>> = std::sync::OnceLock::new();
    A.get_or_init(|| unsafe {
        let h = LoadLibraryA(b"nvcuda.dll\0".as_ptr() as _);
        if h.is_null() { return Err("nvcuda.dll not found (NVIDIA driver required)".into()); }
        let sym = |n: &[u8]| -> Result<*mut c_void, String> {
            let p = GetProcAddress(h, n.as_ptr() as _);
            if p.is_null() { Err(format!("nvcuda.dll: {} missing", String::from_utf8_lossy(&n[..n.len() - 1]))) } else { Ok(p) }
        };
        Ok(Api {
            cuInit: std::mem::transmute(sym(b"cuInit\0")?),
            cuDeviceGet: std::mem::transmute(sym(b"cuDeviceGet\0")?),
            cuDeviceGetName: std::mem::transmute(sym(b"cuDeviceGetName\0")?),
            cuDeviceGetAttribute: std::mem::transmute(sym(b"cuDeviceGetAttribute\0")?),
            cuDevicePrimaryCtxRetain: std::mem::transmute(sym(b"cuDevicePrimaryCtxRetain\0")?),
            cuCtxSetCurrent: std::mem::transmute(sym(b"cuCtxSetCurrent\0")?),
            cuCtxSynchronize: std::mem::transmute(sym(b"cuCtxSynchronize\0")?),
            cuModuleLoadData: std::mem::transmute(sym(b"cuModuleLoadData\0")?),
            cuModuleGetFunction: std::mem::transmute(sym(b"cuModuleGetFunction\0")?),
            cuMemAlloc_v2: std::mem::transmute(sym(b"cuMemAlloc_v2\0")?),
            cuMemFree_v2: std::mem::transmute(sym(b"cuMemFree_v2\0")?),
            cuMemcpyHtoD_v2: std::mem::transmute(sym(b"cuMemcpyHtoD_v2\0")?),
            cuMemcpyDtoH_v2: std::mem::transmute(sym(b"cuMemcpyDtoH_v2\0")?),
            cuMemsetD32_v2: std::mem::transmute(sym(b"cuMemsetD32_v2\0")?),
            cuMemGetInfo_v2: std::mem::transmute(sym(b"cuMemGetInfo_v2\0")?),
            cuLaunchKernel: std::mem::transmute(sym(b"cuLaunchKernel\0")?),
        })
    }).as_ref().map_err(|e| e.clone())
}

fn ck(r: CUresult, what: &str) -> Result<(), String> {
    if r == 0 { Ok(()) } else { Err(format!("CUDA error {r} in {what}")) }
}

static PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/nv1_voices.ptx"));

pub struct Gpu {
    ctx: CUcontext,
    func: CUfunction,
    func_rt: CUfunction,
    pub name: String,
    pub sms: i32,
    pub cc: String,
}
// The primary context is shared by every thread; each call makes it current first.
unsafe impl Send for Gpu {}
unsafe impl Sync for Gpu {}

pub struct DevBuf {
    pub ptr: CUdeviceptr,
    pub bytes: usize,
}
impl Drop for DevBuf {
    fn drop(&mut self) {
        unsafe { (api().unwrap().cuMemFree_v2)(self.ptr) };
    }
}

impl Gpu {
    pub fn new() -> Result<Gpu, String> {
        unsafe {
            ck((api()?.cuInit)(0), "cuInit")?;
            let mut dev = 0;
            ck((api().unwrap().cuDeviceGet)(&mut dev, 0), "cuDeviceGet")?;
            let mut nm = [0 as c_char; 256];
            ck((api().unwrap().cuDeviceGetName)(nm.as_mut_ptr(), 255, dev), "cuDeviceGetName")?;
            let name = std::ffi::CStr::from_ptr(nm.as_ptr()).to_string_lossy().into_owned();
            let attr = |a| { let mut v = 0; (api().unwrap().cuDeviceGetAttribute)(&mut v, a, dev); v };
            let (sms, maj, min) = (attr(16), attr(75), attr(76));
            let mut ctx = null_mut();
            ck((api().unwrap().cuDevicePrimaryCtxRetain)(&mut ctx, dev), "cuDevicePrimaryCtxRetain")?;
            ck((api().unwrap().cuCtxSetCurrent)(ctx), "cuCtxSetCurrent")?;
            let ptx = CString::new(PTX).unwrap();
            let mut m = null_mut();
            ck((api().unwrap().cuModuleLoadData)(&mut m, ptx.as_ptr() as _), "cuModuleLoadData")?;
            let mut func = null_mut();
            let fname = CString::new("nv1_voices").unwrap();
            ck((api().unwrap().cuModuleGetFunction)(&mut func, m, fname.as_ptr()), "cuModuleGetFunction")?;
            let mut func_rt = null_mut();
            let fname = CString::new("nv1_rt").unwrap();
            ck((api().unwrap().cuModuleGetFunction)(&mut func_rt, m, fname.as_ptr()), "cuModuleGetFunction")?;
            Ok(Gpu { ctx, func, func_rt, name, sms, cc: format!("{maj}.{min}") })
        }
    }

    pub fn bind(&self) {
        unsafe { (api().unwrap().cuCtxSetCurrent)(self.ctx) };
    }

    pub fn mem_info(&self) -> (usize, usize) {
        self.bind();
        let (mut f, mut t) = (0usize, 0usize);
        unsafe { (api().unwrap().cuMemGetInfo_v2)(&mut f, &mut t) };
        (f, t)
    }

    pub fn upload<T: Copy>(&self, data: &[T]) -> Result<DevBuf, String> {
        self.bind();
        let bytes = std::mem::size_of_val(data).max(4);
        let mut ptr = 0;
        unsafe {
            ck((api().unwrap().cuMemAlloc_v2)(&mut ptr, bytes), "cuMemAlloc")?;
            let b = DevBuf { ptr, bytes };
            if !data.is_empty() {
                ck((api().unwrap().cuMemcpyHtoD_v2)(ptr, data.as_ptr() as _, std::mem::size_of_val(data)), "cuMemcpyHtoD")?;
            }
            Ok(b)
        }
    }

    pub fn zeros_f32(&self, n: usize) -> Result<DevBuf, String> {
        self.bind();
        let mut ptr = 0;
        unsafe {
            ck((api().unwrap().cuMemAlloc_v2)(&mut ptr, n * 4), "cuMemAlloc")?;
            let b = DevBuf { ptr, bytes: n * 4 };
            ck((api().unwrap().cuMemsetD32_v2)(ptr, 0, n), "cuMemset")?;
            Ok(b)
        }
    }

    pub fn download_f32(&self, b: &DevBuf, n: usize) -> Result<Vec<f32>, String> {
        self.bind();
        let mut v = vec![0f32; n];
        unsafe { ck((api().unwrap().cuMemcpyDtoH_v2)(v.as_mut_ptr() as _, b.ptr, n * 4), "cuMemcpyDtoH")? };
        Ok(v)
    }

    pub fn sync(&self) -> Result<(), String> {
        self.bind();
        unsafe { ck((api().unwrap().cuCtxSynchronize)(), "cuCtxSynchronize") }
    }

    pub fn alloc(&self, bytes: usize) -> Result<DevBuf, String> {
        self.bind();
        let mut ptr = 0;
        unsafe { ck((api().unwrap().cuMemAlloc_v2)(&mut ptr, bytes.max(4)), "cuMemAlloc")? };
        Ok(DevBuf { ptr, bytes: bytes.max(4) })
    }

    /// Copy host data into an existing device buffer (must fit).
    pub fn htod<T: Copy>(&self, b: &DevBuf, data: &[T]) -> Result<(), String> {
        let n = std::mem::size_of_val(data);
        if n == 0 { return Ok(()); }
        if n > b.bytes { return Err("device buffer too small".into()); }
        self.bind();
        unsafe { ck((api().unwrap().cuMemcpyHtoD_v2)(b.ptr, data.as_ptr() as _, n), "cuMemcpyHtoD") }
    }

    pub fn zero(&self, b: &DevBuf, words: usize) -> Result<(), String> {
        self.bind();
        unsafe { ck((api().unwrap().cuMemsetD32_v2)(b.ptr, 0, words), "cuMemset") }
    }

    pub fn dtoh_f32(&self, b: &DevBuf, out: &mut [f32]) -> Result<(), String> {
        self.bind();
        unsafe { ck((api().unwrap().cuMemcpyDtoH_v2)(out.as_mut_ptr() as _, b.ptr, out.len() * 4), "cuMemcpyDtoH") }
    }

    /// Launch the real-time block kernel nv1_rt.
    pub fn launch_rt(&self, blocks: u32, threads: u32, args: &mut [*mut c_void]) -> Result<(), String> {
        self.bind();
        unsafe {
            ck((api().unwrap().cuLaunchKernel)(self.func_rt, blocks, 1, 1, threads, 1, 1, 0, null_mut(),
                              args.as_mut_ptr(), null_mut()), "cuLaunchKernel")
        }
    }

    /// Launch nv1_voices. `args` are pointers to each kernel argument value, in order.
    pub fn launch(&self, blocks: u32, threads: u32, args: &mut [*mut c_void]) -> Result<(), String> {
        self.bind();
        unsafe {
            ck((api().unwrap().cuLaunchKernel)(self.func, blocks, 1, 1, threads, 1, 1, 0, null_mut(),
                              args.as_mut_ptr(), null_mut()), "cuLaunchKernel")
        }
    }
}
