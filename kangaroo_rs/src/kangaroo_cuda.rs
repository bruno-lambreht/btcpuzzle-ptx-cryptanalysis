use std::ffi::{CStr, CString, c_void};
use std::ptr;
use std::time::Instant;

use libloading::Library;

use crate::kangaroo_common::{
    DpCollisionTable, DpObservation, JumpTable, KangarooMode, SOTA_JUMP_TABLE_SIZE,
    SotaSearchConfig, build_initial_kangaroos, build_sota_kangaroos_configured, wild_sign_to_herd,
};
use crate::kangaroo_cpu::SolveMetrics;
use crate::point::AffinePoint;

pub(crate) const CUDA_SUCCESS: i32 = 0;
pub(crate) const CU_JIT_INFO_LOG_BUFFER: u32 = 3;
pub(crate) const CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES: u32 = 4;
pub(crate) const CU_JIT_ERROR_LOG_BUFFER: u32 = 5;
pub(crate) const CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES: u32 = 6;
pub(crate) const JIT_LOG_CAPACITY: usize = 16_384;

const CUDA_BLOCK_SIZE: u32 = 128;
const MAX_CUDA_DPS_PER_DISPATCH: u32 = 131_072;

#[repr(C)]
#[derive(Clone, Copy)]
struct CudaJump {
    x: [u64; 4],
    y: [u64; 4],
    dist_lo: u64,
    dist_hi: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CudaDpRecord {
    x: [u64; 4],
    dist_lo: u64,
    dist_hi: u64,
    wild_sign: i32,
    y_is_odd: u32,
    pad: u64,
}

pub(crate) const CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: i32 = 16;
pub(crate) const CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES: i32 = 8;

type CuInitFn = unsafe extern "C" fn(u32) -> i32;
type CuDeviceGetCountFn = unsafe extern "C" fn(*mut i32) -> i32;
type CuDeviceGetFn = unsafe extern "C" fn(*mut i32, i32) -> i32;
type CuDeviceGetNameFn = unsafe extern "C" fn(*mut u8, i32, i32) -> i32;
type CuDeviceGetAttributeFn = unsafe extern "C" fn(*mut i32, i32, i32) -> i32;
type CuCtxCreateFn = unsafe extern "C" fn(*mut *mut c_void, u32, i32) -> i32;
type CuCtxSetCurrentFn = unsafe extern "C" fn(*mut c_void) -> i32;
type CuCtxDestroyFn = unsafe extern "C" fn(*mut c_void) -> i32;
type CuModuleLoadDataExFn =
    unsafe extern "C" fn(*mut *mut c_void, *const c_void, u32, *mut u32, *mut *mut c_void) -> i32;
type CuModuleUnloadFn = unsafe extern "C" fn(*mut c_void) -> i32;
type CuModuleGetFunctionFn = unsafe extern "C" fn(*mut *mut c_void, *mut c_void, *const u8) -> i32;
type CuFuncSetAttributeFn = unsafe extern "C" fn(*mut c_void, i32, i32) -> i32;
type CuMemAllocFn = unsafe extern "C" fn(*mut u64, usize) -> i32;
type CuMemFreeFn = unsafe extern "C" fn(u64) -> i32;
type CuMemcpyHtoDFn = unsafe extern "C" fn(u64, *const c_void, usize) -> i32;
type CuMemcpyDtoHFn = unsafe extern "C" fn(*mut c_void, u64, usize) -> i32;
type CuMemsetD32Fn = unsafe extern "C" fn(u64, u32, usize) -> i32;
type CuLaunchKernelFn = unsafe extern "C" fn(
    *mut c_void,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    *mut c_void,
    *mut *mut c_void,
    *mut *mut c_void,
) -> i32;
type CuCtxSynchronizeFn = unsafe extern "C" fn() -> i32;

pub(crate) struct CudaApi {
    _lib: Library,
    pub(crate) cu_init: CuInitFn,
    pub(crate) cu_device_get_count: CuDeviceGetCountFn,
    pub(crate) cu_device_get: CuDeviceGetFn,
    pub(crate) cu_device_get_name: CuDeviceGetNameFn,
    pub(crate) cu_device_get_attribute: CuDeviceGetAttributeFn,
    pub(crate) cu_ctx_create: CuCtxCreateFn,
    pub(crate) cu_ctx_set_current: CuCtxSetCurrentFn,
    pub(crate) cu_ctx_destroy: CuCtxDestroyFn,
    pub(crate) cu_module_load_data_ex: CuModuleLoadDataExFn,
    pub(crate) cu_module_unload: CuModuleUnloadFn,
    pub(crate) cu_module_get_function: CuModuleGetFunctionFn,
    pub(crate) cu_func_set_attribute: CuFuncSetAttributeFn,
    pub(crate) cu_mem_alloc: CuMemAllocFn,
    pub(crate) cu_mem_free: CuMemFreeFn,
    pub(crate) cu_memcpy_htod: CuMemcpyHtoDFn,
    pub(crate) cu_memcpy_dtoh: CuMemcpyDtoHFn,
    pub(crate) cu_memset_d32: CuMemsetD32Fn,
    pub(crate) cu_launch_kernel: CuLaunchKernelFn,
    pub(crate) cu_ctx_synchronize: CuCtxSynchronizeFn,
}

impl CudaApi {
    pub(crate) fn load() -> Result<Self, String> {
        // SAFETY: Loading NVIDIA's system CUDA driver DLL (nvcuda.dll) and binding documented C ABI symbols.
        unsafe {
            let lib = Library::new("nvcuda.dll")
                .map_err(|e| format!("Failed loading nvcuda.dll (CUDA driver): {e}"))?;
            let load_sym = |name: &[u8]| -> Result<*const c_void, String> {
                lib.get::<*const c_void>(name)
                    .map(|s| *s)
                    .map_err(|e| format!("Missing CUDA symbol {:?}: {e}", std::str::from_utf8(name)))
            };
            let cu_init: CuInitFn = std::mem::transmute(load_sym(b"cuInit\0")?);
            let cu_device_get_count: CuDeviceGetCountFn =
                std::mem::transmute(load_sym(b"cuDeviceGetCount\0")?);
            let cu_device_get: CuDeviceGetFn = std::mem::transmute(load_sym(b"cuDeviceGet\0")?);
            let cu_device_get_name: CuDeviceGetNameFn =
                std::mem::transmute(load_sym(b"cuDeviceGetName\0")?);
            let cu_device_get_attribute: CuDeviceGetAttributeFn =
                std::mem::transmute(load_sym(b"cuDeviceGetAttribute\0")?);
            let cu_ctx_create: CuCtxCreateFn = std::mem::transmute(load_sym(b"cuCtxCreate_v2\0")?);
            let cu_ctx_set_current: CuCtxSetCurrentFn =
                std::mem::transmute(load_sym(b"cuCtxSetCurrent\0")?);
            let cu_ctx_destroy: CuCtxDestroyFn =
                std::mem::transmute(load_sym(b"cuCtxDestroy_v2\0")?);
            let cu_module_load_data_ex: CuModuleLoadDataExFn =
                std::mem::transmute(load_sym(b"cuModuleLoadDataEx\0")?);
            let cu_module_unload: CuModuleUnloadFn =
                std::mem::transmute(load_sym(b"cuModuleUnload\0")?);
            let cu_module_get_function: CuModuleGetFunctionFn =
                std::mem::transmute(load_sym(b"cuModuleGetFunction\0")?);
            let cu_func_set_attribute: CuFuncSetAttributeFn =
                std::mem::transmute(load_sym(b"cuFuncSetAttribute\0")?);
            let cu_mem_alloc: CuMemAllocFn = std::mem::transmute(load_sym(b"cuMemAlloc_v2\0")?);
            let cu_mem_free: CuMemFreeFn = std::mem::transmute(load_sym(b"cuMemFree_v2\0")?);
            let cu_memcpy_htod: CuMemcpyHtoDFn =
                std::mem::transmute(load_sym(b"cuMemcpyHtoD_v2\0")?);
            let cu_memcpy_dtoh: CuMemcpyDtoHFn =
                std::mem::transmute(load_sym(b"cuMemcpyDtoH_v2\0")?);
            let cu_memset_d32: CuMemsetD32Fn =
                std::mem::transmute(load_sym(b"cuMemsetD32_v2\0")?);
            let cu_launch_kernel: CuLaunchKernelFn =
                std::mem::transmute(load_sym(b"cuLaunchKernel\0")?);
            let cu_ctx_synchronize: CuCtxSynchronizeFn =
                std::mem::transmute(load_sym(b"cuCtxSynchronize\0")?);

            Ok(Self {
                _lib: lib,
                cu_init,
                cu_device_get_count,
                cu_device_get,
                cu_device_get_name,
                cu_device_get_attribute,
                cu_ctx_create,
                cu_ctx_set_current,
                cu_ctx_destroy,
                cu_module_load_data_ex,
                cu_module_unload,
                cu_module_get_function,
                cu_func_set_attribute,
                cu_mem_alloc,
                cu_mem_free,
                cu_memcpy_htod,
                cu_memcpy_dtoh,
                cu_memset_d32,
                cu_launch_kernel,
                cu_ctx_synchronize,
            })
        }
    }
}

pub struct CudaDeviceInfo {
    pub index: i32,
    pub name: String,
    pub sm_count: i32,
}

pub fn list_cuda_devices() -> Result<Vec<CudaDeviceInfo>, String> {
    let api = CudaApi::load()?;
    check_cu(unsafe { (api.cu_init)(0) }, "cuInit")?;
    let mut count: i32 = 0;
    check_cu(unsafe { (api.cu_device_get_count)(&mut count) }, "cuDeviceGetCount")?;
    let mut devices = Vec::with_capacity(count.max(0) as usize);
    for idx in 0..count {
        let mut dev: i32 = 0;
        check_cu(unsafe { (api.cu_device_get)(&mut dev, idx) }, "cuDeviceGet")?;
        let mut name_buf = [0u8; 128];
        check_cu(
            unsafe { (api.cu_device_get_name)(name_buf.as_mut_ptr(), name_buf.len() as i32, dev) },
            "cuDeviceGetName",
        )?;
        let name = CStr::from_bytes_until_nul(&name_buf)
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|_| format!("NVIDIA CUDA GPU #{idx}"));
        let mut sm_count: i32 = 0;
        check_cu(
            unsafe {
                (api.cu_device_get_attribute)(
                    &mut sm_count,
                    CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
                    dev,
                )
            },
            "cuDeviceGetAttribute(MULTIPROCESSOR_COUNT)",
        )?;
        devices.push(CudaDeviceInfo {
            index: idx,
            name,
            sm_count,
        });
    }
    Ok(devices)
}

pub(crate) fn check_cu(code: i32, context: &str) -> Result<(), String> {
    if code == CUDA_SUCCESS {
        return Ok(());
    }
    Err(format!("CUDA driver error {code} during {context}"))
}

pub(crate) struct DeviceBuffer<'a> {
    api: &'a CudaApi,
    pub(crate) ptr: u64,
    bytes: usize,
}

impl<'a> DeviceBuffer<'a> {
    pub(crate) fn alloc(api: &'a CudaApi, bytes: usize) -> Result<Self, String> {
        let mut ptr: u64 = 0;
        let rc = unsafe { (api.cu_mem_alloc)(&mut ptr, bytes.max(4)) };
        check_cu(rc, "cuMemAlloc_v2")?;
        Ok(Self { api, ptr, bytes })
    }

    pub(crate) fn upload_slice<T>(&self, data: &[T]) -> Result<(), String> {
        let byte_len = std::mem::size_of_val(data);
        if byte_len > self.bytes {
            return Err(format!("Upload overflow: {byte_len} > {}", self.bytes));
        }
        let rc = unsafe {
            (self.api.cu_memcpy_htod)(self.ptr, data.as_ptr() as *const c_void, byte_len)
        };
        check_cu(rc, "cuMemcpyHtoD_v2")
    }

    pub(crate) fn download_slice<T>(&self, out: &mut [T]) -> Result<(), String> {
        let byte_len = std::mem::size_of_val(out);
        if byte_len > self.bytes {
            return Err(format!("Download overflow: {byte_len} > {}", self.bytes));
        }
        let rc = unsafe {
            (self.api.cu_memcpy_dtoh)(out.as_mut_ptr() as *mut c_void, self.ptr, byte_len)
        };
        check_cu(rc, "cuMemcpyDtoH_v2")
    }

    pub(crate) fn zero_u32(&self, count: usize) -> Result<(), String> {
        let byte_len = count
            .checked_mul(4)
            .ok_or_else(|| format!("zero_u32 byte length overflow for count={count}"))?;
        if byte_len > self.bytes {
            return Err(format!("zero_u32 overflow: {byte_len} > {}", self.bytes));
        }
        let rc = unsafe { (self.api.cu_memset_d32)(self.ptr, 0, count) };
        check_cu(rc, "cuMemsetD32_v2")
    }
}

impl Drop for DeviceBuffer<'_> {
    fn drop(&mut self) {
        if self.ptr != 0 {
            unsafe {
                let _ = (self.api.cu_mem_free)(self.ptr);
            }
        }
    }
}

/// 100% coalesced Struct-of-Arrays GPU state buffers for `num_kangaroos` kangaroos.
struct SoaBuffers<'a> {
    x_lo: DeviceBuffer<'a>,
    x_hi: DeviceBuffer<'a>,
    y_lo: DeviceBuffer<'a>,
    y_hi: DeviceBuffer<'a>,
    dist: DeviceBuffer<'a>,
    meta: DeviceBuffer<'a>,
    pref_lo: DeviceBuffer<'a>,
    pref_hi: DeviceBuffer<'a>,
}

impl<'a> SoaBuffers<'a> {
    fn alloc_and_upload(
        api: &'a CudaApi,
        x_lo: &[[u64; 2]],
        x_hi: &[[u64; 2]],
        y_lo: &[[u64; 2]],
        y_hi: &[[u64; 2]],
        dist: &[[u64; 2]],
        meta: &[u32],
    ) -> Result<Self, String> {
        let n = meta.len();
        let b16 = n * 16;
        let b4 = n * 4;
        let d_x_lo = DeviceBuffer::alloc(api, b16)?;
        let d_x_hi = DeviceBuffer::alloc(api, b16)?;
        let d_y_lo = DeviceBuffer::alloc(api, b16)?;
        let d_y_hi = DeviceBuffer::alloc(api, b16)?;
        let d_dist = DeviceBuffer::alloc(api, b16)?;
        let d_meta = DeviceBuffer::alloc(api, b4)?;
        let d_pref_lo = DeviceBuffer::alloc(api, b16)?;
        let d_pref_hi = DeviceBuffer::alloc(api, b16)?;

        d_x_lo.upload_slice(x_lo)?;
        d_x_hi.upload_slice(x_hi)?;
        d_y_lo.upload_slice(y_lo)?;
        d_y_hi.upload_slice(y_hi)?;
        d_dist.upload_slice(dist)?;
        d_meta.upload_slice(meta)?;

        Ok(Self {
            x_lo: d_x_lo,
            x_hi: d_x_hi,
            y_lo: d_y_lo,
            y_hi: d_y_hi,
            dist: d_dist,
            meta: d_meta,
            pref_lo: d_pref_lo,
            pref_hi: d_pref_hi,
        })
    }
}

fn pack_meta(herd: u8, last_jump: u32) -> u32 {
    let last_byte = if last_jump > 0xFF { 0xFF } else { last_jump };
    (herd as u32) | (last_byte << 8) | (0xFFu32 << 16)
}

pub struct CudaKangarooEngine {
    api: CudaApi,
    ctx: *mut c_void,
    module: *mut c_void,
    step_kernel: *mut c_void,
    step_v2_kernel: *mut c_void,
    #[cfg(test)]
    test_kernel: *mut c_void,
    pub device_name: String,
}

impl CudaKangarooEngine {
    pub fn new() -> Result<Self, String> {
        let api = CudaApi::load()?;
        check_cu(unsafe { (api.cu_init)(0) }, "cuInit")?;

        let mut dev: i32 = 0;
        check_cu(unsafe { (api.cu_device_get)(&mut dev, 0) }, "cuDeviceGet")?;

        let mut name_buf = [0u8; 128];
        check_cu(
            unsafe { (api.cu_device_get_name)(name_buf.as_mut_ptr(), name_buf.len() as i32, dev) },
            "cuDeviceGetName",
        )?;
        let device_name = CStr::from_bytes_until_nul(&name_buf)
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|_| "NVIDIA CUDA GPU".to_string());

        let mut ctx: *mut c_void = ptr::null_mut();
        check_cu(unsafe { (api.cu_ctx_create)(&mut ctx, 0, dev) }, "cuCtxCreate_v2")?;

        let ptx_source = crate::ptx_gen::generate_inline_ptx();
        let ptx_cstr = match CString::new(ptx_source) {
            Ok(s) => s,
            Err(e) => {
                unsafe {
                    let _ = (api.cu_ctx_destroy)(ctx);
                }
                return Err(format!("Invalid PTX string (interior NUL): {e}"));
            }
        };

        let mut info_log = vec![0u8; JIT_LOG_CAPACITY];
        let mut err_log = vec![0u8; JIT_LOG_CAPACITY];
        let mut opts = [
            CU_JIT_INFO_LOG_BUFFER,
            CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES,
            CU_JIT_ERROR_LOG_BUFFER,
            CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES,
        ];
        let mut opt_vals: [*mut c_void; 4] = [
            info_log.as_mut_ptr() as *mut c_void,
            JIT_LOG_CAPACITY as *mut c_void,
            err_log.as_mut_ptr() as *mut c_void,
            JIT_LOG_CAPACITY as *mut c_void,
        ];

        let mut module: *mut c_void = ptr::null_mut();
        let rc = unsafe {
            (api.cu_module_load_data_ex)(
                &mut module,
                ptx_cstr.as_ptr() as *const c_void,
                opts.len() as u32,
                opts.as_mut_ptr(),
                opt_vals.as_mut_ptr(),
            )
        };
        if rc != CUDA_SUCCESS {
            let err_msg = CStr::from_bytes_until_nul(&err_log)
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_default();
            unsafe {
                let _ = (api.cu_ctx_destroy)(ctx);
            }
            return Err(format!("PTX JIT compilation failed (code {rc}): {err_msg}"));
        }

        let mut step_kernel: *mut c_void = ptr::null_mut();
        let step_name = b"kangaroo_cuda_step\0";
        if let Err(e) = check_cu(
            unsafe { (api.cu_module_get_function)(&mut step_kernel, module, step_name.as_ptr()) },
            "cuModuleGetFunction(kangaroo_cuda_step)",
        ) {
            unsafe {
                let _ = (api.cu_module_unload)(module);
                let _ = (api.cu_ctx_destroy)(ctx);
            }
            return Err(e);
        }

        let mut step_v2_kernel: *mut c_void = ptr::null_mut();
        let step_v2_name = b"kangaroo_sota_v2_step\0";
        if let Err(e) = check_cu(
            unsafe {
                (api.cu_module_get_function)(&mut step_v2_kernel, module, step_v2_name.as_ptr())
            },
            "cuModuleGetFunction(kangaroo_sota_v2_step)",
        ) {
            unsafe {
                let _ = (api.cu_module_unload)(module);
                let _ = (api.cu_ctx_destroy)(ctx);
            }
            return Err(e);
        }

        #[cfg(test)]
        let mut test_kernel: *mut c_void = ptr::null_mut();
        #[cfg(test)]
        {
            let test_name = b"test_fe_ops\0";
            if let Err(e) = check_cu(
                unsafe { (api.cu_module_get_function)(&mut test_kernel, module, test_name.as_ptr()) },
                "cuModuleGetFunction(test_fe_ops)",
            ) {
                unsafe {
                    let _ = (api.cu_module_unload)(module);
                    let _ = (api.cu_ctx_destroy)(ctx);
                }
                return Err(e);
            }
        }

        Ok(Self {
            api,
            ctx,
            module,
            step_kernel,
            step_v2_kernel,
            #[cfg(test)]
            test_kernel,
            device_name,
        })
    }

    fn bind_ctx(&self) -> Result<(), String> {
        check_cu(
            unsafe { (self.api.cu_ctx_set_current)(self.ctx) },
            "cuCtxSetCurrent(CudaKangarooEngine)",
        )
    }

    pub fn solve(
        &self,
        bits: u32,
        range_start: u128,
        range_end: u128,
        target_pubkey: AffinePoint,
        mode: KangarooMode,
        dp_bits_override: Option<u32>,
    ) -> Result<SolveMetrics, String> {
        self.bind_ctx()?;
        if range_end < range_start {
            return Err("Invalid range: range_end < range_start".to_string());
        }
        let (num_blocks, batch_per_thread, steps_per_dispatch, auto_dp_bits) =
            choose_cuda_launch_geometry(bits);
        let num_threads = num_blocks * CUDA_BLOCK_SIZE;
        let num_kangaroos = (num_threads * batch_per_thread) as usize;
        let range_width = range_end.saturating_sub(range_start).saturating_add(1);
        let dp_bits = dp_bits_override.unwrap_or(auto_dp_bits);
        if dp_bits == 0 || dp_bits > 32 {
            return Err(format!("Invalid CUDA dp_bits={dp_bits} (expected 1..=32)"));
        }
        let dp_mask: u32 = ((1u64 << dp_bits) - 1) as u32;

        let is_sota = mode == KangarooMode::SotaEquivalence;
        let jump_table = JumpTable::build(range_width, num_kangaroos, mode);
        let jump_mask: u32 = (jump_table.distances.len() - 1) as u32;
        let initial =
            build_initial_kangaroos(range_start, range_end, target_pubkey, num_kangaroos, mode);

        let cuda_jumps: Vec<CudaJump> = (0..jump_table.distances.len())
            .map(|i| CudaJump {
                x: jump_table.points[i].x.limbs,
                y: jump_table.points[i].y.limbs,
                dist_lo: jump_table.distances[i],
                dist_hi: 0,
            })
            .collect();

        let mut x_lo = Vec::with_capacity(num_kangaroos);
        let mut x_hi = Vec::with_capacity(num_kangaroos);
        let mut y_lo = Vec::with_capacity(num_kangaroos);
        let mut y_hi = Vec::with_capacity(num_kangaroos);
        let mut dist = Vec::with_capacity(num_kangaroos);
        let mut meta = Vec::with_capacity(num_kangaroos);
        for k in &initial {
            let raw = k.distance as u128;
            x_lo.push([k.point.x.limbs[0], k.point.x.limbs[1]]);
            x_hi.push([k.point.x.limbs[2], k.point.x.limbs[3]]);
            y_lo.push([k.point.y.limbs[0], k.point.y.limbs[1]]);
            y_hi.push([k.point.y.limbs[2], k.point.y.limbs[3]]);
            dist.push([raw as u64, (raw >> 64) as u64]);
            meta.push(pack_meta(k.herd, k.last_jump));
        }

        let d_jumps = DeviceBuffer::alloc(&self.api, std::mem::size_of_val(cuda_jumps.as_slice()))?;
        d_jumps.upload_slice(&cuda_jumps)?;
        let soa = SoaBuffers::alloc_and_upload(&self.api, &x_lo, &x_hi, &y_lo, &y_hi, &dist, &meta)?;
        let d_dp_out = DeviceBuffer::alloc(
            &self.api,
            (MAX_CUDA_DPS_PER_DISPATCH as usize) * std::mem::size_of::<CudaDpRecord>(),
        )?;
        let d_dp_counter = DeviceBuffer::alloc(&self.api, 4)?;

        let mut host_dps = vec![
            CudaDpRecord {
                x: [0; 4],
                dist_lo: 0,
                dist_hi: 0,
                wild_sign: 0,
                y_is_odd: 0,
                pad: 0,
            };
            MAX_CUDA_DPS_PER_DISPATCH as usize
        ];

        let mut collision_table = DpCollisionTable::new(range_start, range_end, target_pubkey);
        let ops_per_dispatch = (num_kangaroos as u64) * (steps_per_dispatch as u64);
        let max_ops_guard = (((range_width as f64).sqrt() * 25.0) as u64).max(ops_per_dispatch * 8);
        let mut total_ops: u64 = 0;

        let mut p_jumps = d_jumps.ptr;
        let mut p_x_lo = soa.x_lo.ptr;
        let mut p_x_hi = soa.x_hi.ptr;
        let mut p_y_lo = soa.y_lo.ptr;
        let mut p_y_hi = soa.y_hi.ptr;
        let mut p_dist = soa.dist.ptr;
        let mut p_meta = soa.meta.ptr;
        let mut p_pref_lo = soa.pref_lo.ptr;
        let mut p_pref_hi = soa.pref_hi.ptr;
        let mut p_dp_out = d_dp_out.ptr;
        let mut p_dp_counter = d_dp_counter.ptr;
        let mut p_num_threads = num_threads;
        let mut p_batch = batch_per_thread;
        let mut p_steps = steps_per_dispatch;
        let mut p_jump_mask = jump_mask;
        let mut p_dp_mask = dp_mask;
        let mut p_max_dps = MAX_CUDA_DPS_PER_DISPATCH;
        let mut p_sota_mode: u32 = if is_sota { 1 } else { 0 };

        let mut kernel_args: [*mut c_void; 18] = [
            (&mut p_jumps as *mut u64).cast(),
            (&mut p_x_lo as *mut u64).cast(),
            (&mut p_x_hi as *mut u64).cast(),
            (&mut p_y_lo as *mut u64).cast(),
            (&mut p_y_hi as *mut u64).cast(),
            (&mut p_dist as *mut u64).cast(),
            (&mut p_meta as *mut u64).cast(),
            (&mut p_pref_lo as *mut u64).cast(),
            (&mut p_pref_hi as *mut u64).cast(),
            (&mut p_dp_out as *mut u64).cast(),
            (&mut p_dp_counter as *mut u64).cast(),
            (&mut p_num_threads as *mut u32).cast(),
            (&mut p_batch as *mut u32).cast(),
            (&mut p_steps as *mut u32).cast(),
            (&mut p_jump_mask as *mut u32).cast(),
            (&mut p_dp_mask as *mut u32).cast(),
            (&mut p_max_dps as *mut u32).cast(),
            (&mut p_sota_mode as *mut u32).cast(),
        ];

        let started = Instant::now();

        loop {
            if total_ops > max_ops_guard {
                return Err(format!(
                    "CUDA PTX Kangaroo exceeded safety budget ({total_ops} ops > {max_ops_guard}, DPs={}, unique={})",
                    collision_table.total_dps,
                    collision_table.unique_entries()
                ));
            }

            d_dp_counter.zero_u32(1)?;
            let rc = unsafe {
                (self.api.cu_launch_kernel)(
                    self.step_kernel,
                    num_blocks,
                    1,
                    1,
                    CUDA_BLOCK_SIZE,
                    1,
                    1,
                    0,
                    ptr::null_mut(),
                    kernel_args.as_mut_ptr(),
                    ptr::null_mut(),
                )
            };
            check_cu(rc, "cuLaunchKernel(kangaroo_cuda_step)")?;
            check_cu(unsafe { (self.api.cu_ctx_synchronize)() }, "cuCtxSynchronize")?;

            total_ops += ops_per_dispatch;

            let mut dp_count_arr = [0u32; 1];
            d_dp_counter.download_slice(&mut dp_count_arr)?;
            let dp_count = dp_count_arr[0].min(MAX_CUDA_DPS_PER_DISPATCH) as usize;
            if dp_count == 0 {
                continue;
            }

            d_dp_out.download_slice(&mut host_dps[..dp_count])?;
            for rec in &host_dps[..dp_count] {
                let raw_dist = (rec.dist_lo as u128) | ((rec.dist_hi as u128) << 64);
                let obs = DpObservation {
                    x_limbs: rec.x,
                    y_is_odd: rec.y_is_odd == 1,
                    distance: raw_dist as i128,
                    herd: wild_sign_to_herd(rec.wild_sign),
                };
                if let Some(recovered) = collision_table.insert_and_check(obs) {
                    let elapsed = started.elapsed().as_secs_f64();
                    let sqrt_n = (range_width as f64).sqrt();
                    return Ok(SolveMetrics {
                        backend: format!("cuda_ptx_soa[{}]", self.device_name),
                        mode: mode.label().to_string(),
                        bits,
                        recovered_key_hex: format!("{recovered:x}"),
                        elapsed_seconds: elapsed,
                        total_ops,
                        ops_per_second: (total_ops as f64) / elapsed.max(1e-9),
                        sqrt_n,
                        empirical_constant_c: (total_ops as f64) / sqrt_n,
                        total_dps: collision_table.total_dps,
                        dp_bits,
                        num_kangaroos,
                    });
                }
            }
        }
    }

    /// Solves a bounded-interval ECDLP target with full `SotaSearchConfig` control,
    /// optional prebuilt `JumpTable`, and optional launch geometry `(blocks, batch, steps, dp_bits)`.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_sota_configured(
        &self,
        bits: u32,
        range_start: u128,
        range_end: u128,
        target_pubkey: AffinePoint,
        cfg: &SotaSearchConfig,
        seed_salt: u64,
        prebuilt_jumps: Option<&JumpTable>,
        geom_override: Option<(u32, u32, u32, u32)>,
    ) -> Result<SolveMetrics, String> {
        self.bind_ctx()?;
        if range_end < range_start {
            return Err("Invalid range: range_end < range_start".to_string());
        }
        if !cfg.stored_jumps.is_power_of_two() || cfg.stored_jumps < 2 {
            return Err(format!(
                "stored_jumps={} must be a power of two >= 2",
                cfg.stored_jumps
            ));
        }
        if !cfg.use_stateless_v2 && (cfg.stored_jumps > SOTA_JUMP_TABLE_SIZE || cfg.virtual_sym_jumps) {
            return Err(format!(
                "Stateful v1 kernel supports at most {SOTA_JUMP_TABLE_SIZE} non-virtual jumps (got stored_jumps={}, virtual_sym={})",
                cfg.stored_jumps, cfg.virtual_sym_jumps
            ));
        }
        let (num_blocks, batch_per_thread, steps_per_dispatch, dp_bits) =
            geom_override.unwrap_or_else(|| choose_cuda_launch_geometry(bits));
        if num_blocks == 0 || batch_per_thread == 0 || steps_per_dispatch == 0 {
            return Err("Launch geometry blocks, batch_per_thread, and steps_per_dispatch must be > 0".to_string());
        }
        if dp_bits == 0 || dp_bits > 32 {
            return Err(format!("Invalid CUDA dp_bits={dp_bits} (expected 1..=32)"));
        }
        let num_threads = num_blocks * CUDA_BLOCK_SIZE;
        let num_kangaroos = (num_threads * batch_per_thread) as usize;
        let range_width = range_end.saturating_sub(range_start).saturating_add(1);
        let dp_mask: u32 = ((1u64 << dp_bits) - 1) as u32;

        let owned_table;
        let jump_table = match prebuilt_jumps {
            Some(t) => t,
            None => {
                owned_table = JumpTable::build_configured(range_width, num_kangaroos, cfg, seed_salt);
                &owned_table
            }
        };
        if jump_table.distances.len() != cfg.stored_jumps || jump_table.points.len() != cfg.stored_jumps {
            return Err(format!(
                "Prebuilt jump table size mismatch: distances={} points={} expected={}",
                jump_table.distances.len(),
                jump_table.points.len(),
                cfg.stored_jumps
            ));
        }
        let initial = build_sota_kangaroos_configured(
            range_start,
            range_end,
            target_pubkey,
            num_kangaroos,
            cfg,
            seed_salt,
        );

        let cuda_jumps: Vec<CudaJump> = (0..jump_table.distances.len())
            .map(|i| CudaJump {
                x: jump_table.points[i].x.limbs,
                y: jump_table.points[i].y.limbs,
                dist_lo: jump_table.distances[i],
                dist_hi: 0,
            })
            .collect();

        let mut x_lo = Vec::with_capacity(num_kangaroos);
        let mut x_hi = Vec::with_capacity(num_kangaroos);
        let mut y_lo = Vec::with_capacity(num_kangaroos);
        let mut y_hi = Vec::with_capacity(num_kangaroos);
        let mut dist = Vec::with_capacity(num_kangaroos);
        let mut meta = Vec::with_capacity(num_kangaroos);
        for k in &initial {
            let raw = k.distance as u128;
            x_lo.push([k.point.x.limbs[0], k.point.x.limbs[1]]);
            x_hi.push([k.point.x.limbs[2], k.point.x.limbs[3]]);
            y_lo.push([k.point.y.limbs[0], k.point.y.limbs[1]]);
            y_hi.push([k.point.y.limbs[2], k.point.y.limbs[3]]);
            dist.push([raw as u64, (raw >> 64) as u64]);
            if cfg.use_stateless_v2 {
                meta.push(k.herd as u32);
            } else {
                meta.push(pack_meta(k.herd, k.last_jump));
            }
        }

        let d_jumps = DeviceBuffer::alloc(&self.api, std::mem::size_of_val(cuda_jumps.as_slice()))?;
        d_jumps.upload_slice(&cuda_jumps)?;
        let soa = SoaBuffers::alloc_and_upload(&self.api, &x_lo, &x_hi, &y_lo, &y_hi, &dist, &meta)?;
        let d_dp_out = DeviceBuffer::alloc(
            &self.api,
            (MAX_CUDA_DPS_PER_DISPATCH as usize) * std::mem::size_of::<CudaDpRecord>(),
        )?;
        let d_dp_counter = DeviceBuffer::alloc(&self.api, 4)?;
        let d_adds_out = DeviceBuffer::alloc(&self.api, 8)?;

        let mut host_dps = vec![
            CudaDpRecord {
                x: [0; 4],
                dist_lo: 0,
                dist_hi: 0,
                wild_sign: 0,
                y_is_odd: 0,
                pad: 0,
            };
            MAX_CUDA_DPS_PER_DISPATCH as usize
        ];

        let mut collision_table = DpCollisionTable::new(range_start, range_end, target_pubkey);
        let ops_per_dispatch = (num_kangaroos as u64) * (steps_per_dispatch as u64);
        let max_ops_guard = (((range_width as f64).sqrt() * 25.0) as u64).max(ops_per_dispatch * 8);
        let mut total_ops: u64 = 0;

        let smem_bytes = (cfg.stored_jumps * std::mem::size_of::<CudaJump>()) as u32;
        if cfg.use_stateless_v2 {
            check_cu(
                unsafe {
                    (self.api.cu_func_set_attribute)(
                        self.step_v2_kernel,
                        CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                        smem_bytes as i32,
                    )
                },
                "cuFuncSetAttribute(kangaroo_sota_v2_step)",
            )?;
        }

        let mut p_jumps = d_jumps.ptr;
        let mut p_x_lo = soa.x_lo.ptr;
        let mut p_x_hi = soa.x_hi.ptr;
        let mut p_y_lo = soa.y_lo.ptr;
        let mut p_y_hi = soa.y_hi.ptr;
        let mut p_dist = soa.dist.ptr;
        let mut p_meta = soa.meta.ptr;
        let mut p_pref_lo = soa.pref_lo.ptr;
        let mut p_pref_hi = soa.pref_hi.ptr;
        let mut p_dp_out = d_dp_out.ptr;
        let mut p_dp_counter = d_dp_counter.ptr;
        let mut p_adds_out = d_adds_out.ptr;
        let mut p_num_threads = num_threads;
        let mut p_batch = batch_per_thread;
        let mut p_steps = steps_per_dispatch;
        let mut p_stored_jumps = cfg.stored_jumps as u32;
        let mut p_eff_mask = (cfg.effective_jumps() - 1) as u32;
        let mut p_sym_virtual: u32 = if cfg.virtual_sym_jumps { 1 } else { 0 };
        let mut p_dp_mask = dp_mask;
        let mut p_max_dps = MAX_CUDA_DPS_PER_DISPATCH;
        let mut p_sota_mode: u32 = 1;

        let mut v1_args: [*mut c_void; 18] = [
            (&mut p_jumps as *mut u64).cast(),
            (&mut p_x_lo as *mut u64).cast(),
            (&mut p_x_hi as *mut u64).cast(),
            (&mut p_y_lo as *mut u64).cast(),
            (&mut p_y_hi as *mut u64).cast(),
            (&mut p_dist as *mut u64).cast(),
            (&mut p_meta as *mut u64).cast(),
            (&mut p_pref_lo as *mut u64).cast(),
            (&mut p_pref_hi as *mut u64).cast(),
            (&mut p_dp_out as *mut u64).cast(),
            (&mut p_dp_counter as *mut u64).cast(),
            (&mut p_num_threads as *mut u32).cast(),
            (&mut p_batch as *mut u32).cast(),
            (&mut p_steps as *mut u32).cast(),
            (&mut p_eff_mask as *mut u32).cast(),
            (&mut p_dp_mask as *mut u32).cast(),
            (&mut p_max_dps as *mut u32).cast(),
            (&mut p_sota_mode as *mut u32).cast(),
        ];

        let mut v2_args: [*mut c_void; 20] = [
            (&mut p_jumps as *mut u64).cast(),
            (&mut p_x_lo as *mut u64).cast(),
            (&mut p_x_hi as *mut u64).cast(),
            (&mut p_y_lo as *mut u64).cast(),
            (&mut p_y_hi as *mut u64).cast(),
            (&mut p_dist as *mut u64).cast(),
            (&mut p_meta as *mut u64).cast(),
            (&mut p_pref_lo as *mut u64).cast(),
            (&mut p_pref_hi as *mut u64).cast(),
            (&mut p_dp_out as *mut u64).cast(),
            (&mut p_dp_counter as *mut u64).cast(),
            (&mut p_adds_out as *mut u64).cast(),
            (&mut p_num_threads as *mut u32).cast(),
            (&mut p_batch as *mut u32).cast(),
            (&mut p_steps as *mut u32).cast(),
            (&mut p_stored_jumps as *mut u32).cast(),
            (&mut p_eff_mask as *mut u32).cast(),
            (&mut p_sym_virtual as *mut u32).cast(),
            (&mut p_dp_mask as *mut u32).cast(),
            (&mut p_max_dps as *mut u32).cast(),
        ];

        let started = Instant::now();

        loop {
            if total_ops > max_ops_guard {
                return Err(format!(
                    "SOTA config '{}' exceeded safety budget ({total_ops} > {max_ops_guard})",
                    cfg.label
                ));
            }
            d_dp_counter.zero_u32(1)?;
            if cfg.use_stateless_v2 {
                d_adds_out.zero_u32(2)?;
                check_cu(
                    unsafe {
                        (self.api.cu_launch_kernel)(
                            self.step_v2_kernel,
                            num_blocks,
                            1,
                            1,
                            CUDA_BLOCK_SIZE,
                            1,
                            1,
                            smem_bytes,
                            ptr::null_mut(),
                            v2_args.as_mut_ptr(),
                            ptr::null_mut(),
                        )
                    },
                    "cuLaunchKernel(kangaroo_sota_v2_step)",
                )?;
                check_cu(unsafe { (self.api.cu_ctx_synchronize)() }, "sync v2")?;
                let mut adds_arr = [0u64; 1];
                d_adds_out.download_slice(&mut adds_arr)?;
                total_ops += adds_arr[0];
            } else {
                check_cu(
                    unsafe {
                        (self.api.cu_launch_kernel)(
                            self.step_kernel,
                            num_blocks,
                            1,
                            1,
                            CUDA_BLOCK_SIZE,
                            1,
                            1,
                            0,
                            ptr::null_mut(),
                            v1_args.as_mut_ptr(),
                            ptr::null_mut(),
                        )
                    },
                    "cuLaunchKernel(kangaroo_cuda_step)",
                )?;
                check_cu(unsafe { (self.api.cu_ctx_synchronize)() }, "sync v1")?;
                total_ops += ops_per_dispatch;
            }

            let mut dp_count_arr = [0u32; 1];
            d_dp_counter.download_slice(&mut dp_count_arr)?;
            let dp_count = dp_count_arr[0].min(MAX_CUDA_DPS_PER_DISPATCH) as usize;
            if dp_count == 0 {
                continue;
            }

            d_dp_out.download_slice(&mut host_dps[..dp_count])?;
            for rec in &host_dps[..dp_count] {
                let raw_dist = (rec.dist_lo as u128) | ((rec.dist_hi as u128) << 64);
                let obs = DpObservation {
                    x_limbs: rec.x,
                    y_is_odd: rec.y_is_odd == 1,
                    distance: raw_dist as i128,
                    herd: wild_sign_to_herd(rec.wild_sign),
                };
                if let Some(recovered) = collision_table.insert_and_check(obs) {
                    let elapsed = started.elapsed().as_secs_f64();
                    let sqrt_n = (range_width as f64).sqrt();
                    return Ok(SolveMetrics {
                        backend: format!("cuda_ptx_v2[{}]", self.device_name),
                        mode: cfg.label.to_string(),
                        bits,
                        recovered_key_hex: format!("{recovered:x}"),
                        elapsed_seconds: elapsed,
                        total_ops,
                        ops_per_second: (total_ops as f64) / elapsed.max(1e-9),
                        sqrt_n,
                        empirical_constant_c: (total_ops as f64) / sqrt_n,
                        total_dps: collision_table.total_dps,
                        dp_bits,
                        num_kangaroos,
                    });
                }
            }
        }
    }

    /// Raw throughput benchmark for `kangaroo_sota_v2_step` (measuring exact Gops/s with 256/512/1024 jumps).
    pub fn benchmark_sota_v2_throughput(
        &self,
        num_blocks: u32,
        batch_per_thread: u32,
        steps_per_dispatch: u32,
        dispatches: u32,
        stored_jumps: usize,
        virtual_sym: bool,
    ) -> Result<(u64, f64, f64), String> {
        self.bind_ctx()?;
        if num_blocks == 0 || batch_per_thread == 0 || steps_per_dispatch == 0 || dispatches == 0 {
            return Err("Benchmark geometry parameters must be > 0".to_string());
        }
        if !stored_jumps.is_power_of_two() || stored_jumps < 2 {
            return Err(format!("stored_jumps={stored_jumps} must be a power of two >= 2"));
        }
        let num_threads = num_blocks * CUDA_BLOCK_SIZE;
        let num_kangaroos = (num_threads * batch_per_thread) as usize;
        let range_start = 1u128 << 63;
        let range_end = (1u128 << 64) - 1;
        let range_width = range_end - range_start + 1;
        let pubkey = crate::point::scalar_mul_gen_u128(range_start + 0x1234_5678_9ABC_DEF0);
        let cfg = SotaSearchConfig {
            stored_jumps,
            virtual_sym_jumps: virtual_sym,
            ..SotaSearchConfig::OPTIMIZED_DEFAULT
        };
        let jump_table = JumpTable::build_configured(range_width, num_kangaroos, &cfg, 0);
        let initial =
            build_sota_kangaroos_configured(range_start, range_end, pubkey, num_kangaroos, &cfg, 0);
        let cuda_jumps: Vec<CudaJump> = (0..jump_table.distances.len())
            .map(|i| CudaJump {
                x: jump_table.points[i].x.limbs,
                y: jump_table.points[i].y.limbs,
                dist_lo: jump_table.distances[i],
                dist_hi: 0,
            })
            .collect();
        let mut x_lo = Vec::with_capacity(num_kangaroos);
        let mut x_hi = Vec::with_capacity(num_kangaroos);
        let mut y_lo = Vec::with_capacity(num_kangaroos);
        let mut y_hi = Vec::with_capacity(num_kangaroos);
        let mut dist = Vec::with_capacity(num_kangaroos);
        let mut meta = Vec::with_capacity(num_kangaroos);
        for k in &initial {
            let raw = k.distance as u128;
            x_lo.push([k.point.x.limbs[0], k.point.x.limbs[1]]);
            x_hi.push([k.point.x.limbs[2], k.point.x.limbs[3]]);
            y_lo.push([k.point.y.limbs[0], k.point.y.limbs[1]]);
            y_hi.push([k.point.y.limbs[2], k.point.y.limbs[3]]);
            dist.push([raw as u64, (raw >> 64) as u64]);
            meta.push(k.herd as u32);
        }
        let d_jumps = DeviceBuffer::alloc(&self.api, std::mem::size_of_val(cuda_jumps.as_slice()))?;
        d_jumps.upload_slice(&cuda_jumps)?;
        let soa = SoaBuffers::alloc_and_upload(&self.api, &x_lo, &x_hi, &y_lo, &y_hi, &dist, &meta)?;
        let d_dp_out = DeviceBuffer::alloc(&self.api, 4096 * std::mem::size_of::<CudaDpRecord>())?;
        let d_dp_counter = DeviceBuffer::alloc(&self.api, 4)?;
        let d_adds_out = DeviceBuffer::alloc(&self.api, 8)?;

        let smem_bytes = (stored_jumps * std::mem::size_of::<CudaJump>()) as u32;
        check_cu(
            unsafe {
                (self.api.cu_func_set_attribute)(
                    self.step_v2_kernel,
                    CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                    smem_bytes as i32,
                )
            },
            "cuFuncSetAttribute(v2 bench)",
        )?;

        let mut p_jumps = d_jumps.ptr;
        let mut p_x_lo = soa.x_lo.ptr;
        let mut p_x_hi = soa.x_hi.ptr;
        let mut p_y_lo = soa.y_lo.ptr;
        let mut p_y_hi = soa.y_hi.ptr;
        let mut p_dist = soa.dist.ptr;
        let mut p_meta = soa.meta.ptr;
        let mut p_pref_lo = soa.pref_lo.ptr;
        let mut p_pref_hi = soa.pref_hi.ptr;
        let mut p_dp_out = d_dp_out.ptr;
        let mut p_dp_counter = d_dp_counter.ptr;
        let mut p_adds_out = d_adds_out.ptr;
        let mut p_num_threads = num_threads;
        let mut p_batch = batch_per_thread;
        let mut p_steps = steps_per_dispatch;
        let mut p_stored = stored_jumps as u32;
        let mut p_eff_mask = (cfg.effective_jumps() - 1) as u32;
        let mut p_sym: u32 = if virtual_sym { 1 } else { 0 };
        let mut p_dp_mask = (1u32 << 24) - 1;
        let mut p_max_dps = 4096u32;

        let mut args: [*mut c_void; 20] = [
            (&mut p_jumps as *mut u64).cast(),
            (&mut p_x_lo as *mut u64).cast(),
            (&mut p_x_hi as *mut u64).cast(),
            (&mut p_y_lo as *mut u64).cast(),
            (&mut p_y_hi as *mut u64).cast(),
            (&mut p_dist as *mut u64).cast(),
            (&mut p_meta as *mut u64).cast(),
            (&mut p_pref_lo as *mut u64).cast(),
            (&mut p_pref_hi as *mut u64).cast(),
            (&mut p_dp_out as *mut u64).cast(),
            (&mut p_dp_counter as *mut u64).cast(),
            (&mut p_adds_out as *mut u64).cast(),
            (&mut p_num_threads as *mut u32).cast(),
            (&mut p_batch as *mut u32).cast(),
            (&mut p_steps as *mut u32).cast(),
            (&mut p_stored as *mut u32).cast(),
            (&mut p_eff_mask as *mut u32).cast(),
            (&mut p_sym as *mut u32).cast(),
            (&mut p_dp_mask as *mut u32).cast(),
            (&mut p_max_dps as *mut u32).cast(),
        ];

        // Warmup
        d_dp_counter.zero_u32(1)?;
        d_adds_out.zero_u32(2)?;
        check_cu(
            unsafe {
                (self.api.cu_launch_kernel)(
                    self.step_v2_kernel,
                    num_blocks,
                    1,
                    1,
                    CUDA_BLOCK_SIZE,
                    1,
                    1,
                    smem_bytes,
                    ptr::null_mut(),
                    args.as_mut_ptr(),
                    ptr::null_mut(),
                )
            },
            "v2 warmup",
        )?;
        check_cu(unsafe { (self.api.cu_ctx_synchronize)() }, "v2 warmup sync")?;

        d_adds_out.zero_u32(2)?;
        let started = Instant::now();
        for _ in 0..dispatches {
            d_dp_counter.zero_u32(1)?;
            check_cu(
                unsafe {
                    (self.api.cu_launch_kernel)(
                        self.step_v2_kernel,
                        num_blocks,
                        1,
                        1,
                        CUDA_BLOCK_SIZE,
                        1,
                        1,
                        smem_bytes,
                        ptr::null_mut(),
                        args.as_mut_ptr(),
                        ptr::null_mut(),
                    )
                },
                "v2 bench",
            )?;
        }
        check_cu(unsafe { (self.api.cu_ctx_synchronize)() }, "v2 bench sync")?;
        let elapsed = started.elapsed().as_secs_f64();
        let mut adds = [0u64; 1];
        d_adds_out.download_slice(&mut adds)?;
        Ok((adds[0], elapsed, (adds[0] as f64) / elapsed.max(1e-9)))
    }

    pub fn benchmark_alu_ceiling(&self, num_blocks: u32, batch: u32, steps: u32) -> Result<f64, String> {
        self.bind_ctx()?;
        if num_blocks == 0 || batch == 0 || steps == 0 {
            return Err("ALU benchmark parameters must be > 0".to_string());
        }
        let mut func: *mut c_void = ptr::null_mut();
        let name = b"bench_alu_ceiling\0";
        check_cu(
            unsafe { (self.api.cu_module_get_function)(&mut func, self.module, name.as_ptr()) },
            "cuModuleGetFunction(bench_alu_ceiling)",
        )?;
        let num_threads = num_blocks * CUDA_BLOCK_SIZE;
        let d_out = DeviceBuffer::alloc(&self.api, (num_threads as usize) * 8)?;
        let mut p_out = d_out.ptr;
        let mut p_nt = num_threads;
        let mut p_steps = steps;
        let mut p_batch = batch;
        let mut args: [*mut c_void; 4] = [
            (&mut p_out as *mut u64).cast(),
            (&mut p_nt as *mut u32).cast(),
            (&mut p_steps as *mut u32).cast(),
            (&mut p_batch as *mut u32).cast(),
        ];
        // Warmup
        check_cu(
            unsafe {
                (self.api.cu_launch_kernel)(func, num_blocks, 1, 1, CUDA_BLOCK_SIZE, 1, 1, 0, ptr::null_mut(), args.as_mut_ptr(), ptr::null_mut())
            },
            "alu warmup",
        )?;
        check_cu(unsafe { (self.api.cu_ctx_synchronize)() }, "alu warmup sync")?;

        let started = Instant::now();
        for _ in 0..4 {
            check_cu(
                unsafe {
                    (self.api.cu_launch_kernel)(func, num_blocks, 1, 1, CUDA_BLOCK_SIZE, 1, 1, 0, ptr::null_mut(), args.as_mut_ptr(), ptr::null_mut())
                },
                "alu bench",
            )?;
        }
        check_cu(unsafe { (self.api.cu_ctx_synchronize)() }, "alu bench sync")?;
        let elapsed = started.elapsed().as_secs_f64();
        let total_ops = (num_threads as u64) * (batch as u64) * (steps as u64) * 4;
        Ok((total_ops as f64) / elapsed.max(1e-9))
    }

    pub fn benchmark_throughput(
        &self,
        num_blocks: u32,
        batch_per_thread: u32,
        steps_per_dispatch: u32,
        dispatches: u32,
    ) -> Result<(String, u64, f64, f64), String> {
        self.bind_ctx()?;
        if num_blocks == 0 || batch_per_thread == 0 || steps_per_dispatch == 0 || dispatches == 0 {
            return Err("Throughput benchmark parameters must be > 0".to_string());
        }
        let num_threads = num_blocks * CUDA_BLOCK_SIZE;
        let num_kangaroos = (num_threads * batch_per_thread) as usize;
        let range_start = 1u128 << 59;
        let range_end = (1u128 << 60) - 1;
        let target = AffinePoint::GENERATOR;

        let jump_table =
            JumpTable::build(range_end - range_start + 1, num_kangaroos, KangarooMode::SotaEquivalence);
        let cuda_jumps: Vec<CudaJump> = (0..SOTA_JUMP_TABLE_SIZE)
            .map(|i| CudaJump {
                x: jump_table.points[i].x.limbs,
                y: jump_table.points[i].y.limbs,
                dist_lo: jump_table.distances[i],
                dist_hi: 0,
            })
            .collect();

        let mut x_lo = Vec::with_capacity(num_kangaroos);
        let mut x_hi = Vec::with_capacity(num_kangaroos);
        let mut y_lo = Vec::with_capacity(num_kangaroos);
        let mut y_hi = Vec::with_capacity(num_kangaroos);
        let mut dist = Vec::with_capacity(num_kangaroos);
        let mut meta = Vec::with_capacity(num_kangaroos);
        let mut cur_pt = target;
        let step_pt = jump_table.points[0];
        for i in 0..num_kangaroos {
            if i % 1024 == 0 {
                cur_pt = jump_table.points[(i / 1024) % SOTA_JUMP_TABLE_SIZE];
            } else {
                cur_pt = cur_pt.add(&step_pt);
            }
            x_lo.push([cur_pt.x.limbs[0], cur_pt.x.limbs[1]]);
            x_hi.push([cur_pt.x.limbs[2], cur_pt.x.limbs[3]]);
            y_lo.push([cur_pt.y.limbs[0], cur_pt.y.limbs[1]]);
            y_hi.push([cur_pt.y.limbs[2], cur_pt.y.limbs[3]]);
            dist.push([(i as u64) + 1, 0]);
            meta.push(pack_meta(if i % 2 == 0 { 0 } else { 1 }, u32::MAX));
        }

        let d_jumps = DeviceBuffer::alloc(&self.api, std::mem::size_of_val(cuda_jumps.as_slice()))?;
        d_jumps.upload_slice(&cuda_jumps)?;
        let soa = SoaBuffers::alloc_and_upload(&self.api, &x_lo, &x_hi, &y_lo, &y_hi, &dist, &meta)?;
        let d_dp_out = DeviceBuffer::alloc(&self.api, 64 * std::mem::size_of::<CudaDpRecord>())?;
        let d_dp_counter = DeviceBuffer::alloc(&self.api, 4)?;
        d_dp_counter.zero_u32(1)?;

        let mut p_jumps = d_jumps.ptr;
        let mut p_x_lo = soa.x_lo.ptr;
        let mut p_x_hi = soa.x_hi.ptr;
        let mut p_y_lo = soa.y_lo.ptr;
        let mut p_y_hi = soa.y_hi.ptr;
        let mut p_dist = soa.dist.ptr;
        let mut p_meta = soa.meta.ptr;
        let mut p_pref_lo = soa.pref_lo.ptr;
        let mut p_pref_hi = soa.pref_hi.ptr;
        let mut p_dp_out = d_dp_out.ptr;
        let mut p_dp_counter = d_dp_counter.ptr;
        let mut p_num_threads = num_threads;
        let mut p_batch = batch_per_thread;
        let mut p_steps = steps_per_dispatch;
        let mut p_jump_mask: u32 = (SOTA_JUMP_TABLE_SIZE - 1) as u32;
        let mut p_dp_mask: u32 = 0xFFFF_FFFF;
        let mut p_max_dps: u32 = 64;
        let mut p_sota_mode: u32 = 1;

        let mut kernel_args: [*mut c_void; 18] = [
            (&mut p_jumps as *mut u64).cast(),
            (&mut p_x_lo as *mut u64).cast(),
            (&mut p_x_hi as *mut u64).cast(),
            (&mut p_y_lo as *mut u64).cast(),
            (&mut p_y_hi as *mut u64).cast(),
            (&mut p_dist as *mut u64).cast(),
            (&mut p_meta as *mut u64).cast(),
            (&mut p_pref_lo as *mut u64).cast(),
            (&mut p_pref_hi as *mut u64).cast(),
            (&mut p_dp_out as *mut u64).cast(),
            (&mut p_dp_counter as *mut u64).cast(),
            (&mut p_num_threads as *mut u32).cast(),
            (&mut p_batch as *mut u32).cast(),
            (&mut p_steps as *mut u32).cast(),
            (&mut p_jump_mask as *mut u32).cast(),
            (&mut p_dp_mask as *mut u32).cast(),
            (&mut p_max_dps as *mut u32).cast(),
            (&mut p_sota_mode as *mut u32).cast(),
        ];

        check_cu(
            unsafe {
                (self.api.cu_launch_kernel)(
                    self.step_kernel,
                    num_blocks,
                    1,
                    1,
                    CUDA_BLOCK_SIZE,
                    1,
                    1,
                    0,
                    ptr::null_mut(),
                    kernel_args.as_mut_ptr(),
                    ptr::null_mut(),
                )
            },
            "cuLaunchKernel(warmup)",
        )?;
        check_cu(unsafe { (self.api.cu_ctx_synchronize)() }, "warmup sync")?;

        let started = Instant::now();
        for _ in 0..dispatches {
            check_cu(
                unsafe {
                    (self.api.cu_launch_kernel)(
                        self.step_kernel,
                        num_blocks,
                        1,
                        1,
                        CUDA_BLOCK_SIZE,
                        1,
                        1,
                        0,
                        ptr::null_mut(),
                        kernel_args.as_mut_ptr(),
                        ptr::null_mut(),
                    )
                },
                "cuLaunchKernel(bench)",
            )?;
        }
        check_cu(unsafe { (self.api.cu_ctx_synchronize)() }, "bench sync")?;
        let elapsed = started.elapsed().as_secs_f64();
        let total_ops = (num_kangaroos as u64) * (steps_per_dispatch as u64) * (dispatches as u64);
        Ok((
            self.device_name.clone(),
            total_ops,
            elapsed,
            (total_ops as f64) / elapsed.max(1e-9),
        ))
    }

    #[cfg(test)]
    fn verify_field_ops_against_cpu(&self) -> Result<(), String> {
        self.bind_ctx()?;
        use crate::field::{FieldElement, SECP256K1_P};
        use crate::kangaroo_common::splitmix64;

        let count: usize = 512;
        let mut a_vec = Vec::with_capacity(count);
        let mut b_vec = Vec::with_capacity(count);
        let mut seed: u64 = 0xCAFE_BABE_1234_5678;

        let p_minus_1 = [
            SECP256K1_P[0] - 1,
            SECP256K1_P[1],
            SECP256K1_P[2],
            SECP256K1_P[3],
        ];
        a_vec.push([1, 0, 0, 0]);
        b_vec.push(p_minus_1);
        a_vec.push(p_minus_1);
        b_vec.push(p_minus_1);
        a_vec.push([0, 0, 0, 0]);
        b_vec.push([1, 0, 0, 0]);
        a_vec.push([u64::MAX, u64::MAX, u64::MAX, 0x7FFF_FFFF_FFFF_FFFF]);
        b_vec.push([u64::MAX, u64::MAX, u64::MAX, 0x7FFF_FFFF_FFFF_FFFF]);

        while a_vec.len() < count {
            let mut mk = || {
                let mut l = [0u64; 4];
                for x in &mut l {
                    seed = splitmix64(seed);
                    *x = seed;
                }
                l[3] &= 0x7FFF_FFFF_FFFF_FFFF;
                if (l[0] | l[1] | l[2] | l[3]) == 0 {
                    l[0] = 1;
                }
                l
            };
            a_vec.push(mk());
            b_vec.push(mk());
        }

        let bytes = count * 32;
        let d_a = DeviceBuffer::alloc(&self.api, bytes)?;
        let d_b = DeviceBuffer::alloc(&self.api, bytes)?;
        let d_sub = DeviceBuffer::alloc(&self.api, bytes)?;
        let d_mul = DeviceBuffer::alloc(&self.api, bytes)?;
        let d_sqr = DeviceBuffer::alloc(&self.api, bytes)?;
        let d_inv = DeviceBuffer::alloc(&self.api, bytes)?;
        d_a.upload_slice(&a_vec)?;
        d_b.upload_slice(&b_vec)?;

        let mut p_a = d_a.ptr;
        let mut p_b = d_b.ptr;
        let mut p_sub = d_sub.ptr;
        let mut p_mul = d_mul.ptr;
        let mut p_sqr = d_sqr.ptr;
        let mut p_inv = d_inv.ptr;
        let mut p_count = count as u32;
        let mut args: [*mut c_void; 7] = [
            (&mut p_a as *mut u64).cast(),
            (&mut p_b as *mut u64).cast(),
            (&mut p_sub as *mut u64).cast(),
            (&mut p_mul as *mut u64).cast(),
            (&mut p_sqr as *mut u64).cast(),
            (&mut p_inv as *mut u64).cast(),
            (&mut p_count as *mut u32).cast(),
        ];

        check_cu(
            unsafe {
                (self.api.cu_launch_kernel)(
                    self.test_kernel,
                    (count as u32).div_ceil(128),
                    1,
                    1,
                    128,
                    1,
                    1,
                    0,
                    ptr::null_mut(),
                    args.as_mut_ptr(),
                    ptr::null_mut(),
                )
            },
            "cuLaunchKernel(test_fe_ops)",
        )?;
        check_cu(unsafe { (self.api.cu_ctx_synchronize)() }, "test_fe_ops sync")?;

        let mut got_sub = vec![[0u64; 4]; count];
        let mut got_mul = vec![[0u64; 4]; count];
        let mut got_sqr = vec![[0u64; 4]; count];
        let mut got_inv = vec![[0u64; 4]; count];
        d_sub.download_slice(&mut got_sub)?;
        d_mul.download_slice(&mut got_mul)?;
        d_sqr.download_slice(&mut got_sqr)?;
        d_inv.download_slice(&mut got_inv)?;

        for i in 0..count {
            let fa = FieldElement::from_limbs(a_vec[i]);
            let fb = FieldElement::from_limbs(b_vec[i]);
            let exp_sub = fa.sub(&fb).limbs;
            let exp_mul = fa.mul(&fb).limbs;
            let exp_sqr = fa.sqr().limbs;
            let exp_inv = fa.inv().limbs;
            if got_sub[i] != exp_sub {
                return Err(format!("PTX fe_sub mismatch at idx {i}: got={:?} exp={:?}", got_sub[i], exp_sub));
            }
            if got_mul[i] != exp_mul {
                return Err(format!("PTX fe_mul mismatch at idx {i}: got={:?} exp={:?}", got_mul[i], exp_mul));
            }
            if got_sqr[i] != exp_sqr {
                return Err(format!("PTX fe_sqr mismatch at idx {i}: got={:?} exp={:?}", got_sqr[i], exp_sqr));
            }
            if !fa.is_zero() && got_inv[i] != exp_inv {
                return Err(format!("PTX fe_inv mismatch at idx {i}: got={:?} exp={:?}", got_inv[i], exp_inv));
            }
        }
        Ok(())
    }
}

impl Drop for CudaKangarooEngine {
    fn drop(&mut self) {
        unsafe {
            if !self.module.is_null() {
                let _ = (self.api.cu_module_unload)(self.module);
            }
            if !self.ctx.is_null() {
                let _ = (self.api.cu_ctx_destroy)(self.ctx);
            }
        }
    }
}

fn choose_cuda_launch_geometry(bits: u32) -> (u32, u32, u32, u32) {
    // L2-resident sweet spot on RTX 4070 (36 MB L2): 92 blocks x 128 threads x 24 batch = 31.3 MB -> 2.347 Gops/s!
    if bits <= 28 {
        (1, 8, 16, 4)
    } else if bits <= 36 {
        (4, 16, 32, 5)
    } else if bits <= 44 {
        (16, 16, 64, 7)
    } else if bits <= 50 {
        (24, 24, 96, 8)
    } else if bits <= 56 {
        (46, 24, 128, 10)
    } else if bits <= 62 {
        (92, 24, 192, 11)
    } else if bits <= 66 {
        (92, 24, 256, 12)
    } else {
        (92, 24, 256, 14)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::point::scalar_mul_gen_u128;

    #[test]
    fn test_ptx_field_arithmetic_bit_exact_against_cpu() {
        let engine = CudaKangarooEngine::new().expect("Failed initializing CUDA PTX engine");
        engine
            .verify_field_ops_against_cpu()
            .expect("PTX field ops diverged from CPU secp256k1");
    }

    #[test]
    fn test_cuda_ptx_sota_solves_real_puzzle_32() {
        let engine = CudaKangarooEngine::new().expect("Failed initializing CUDA PTX engine");
        let bits = 32;
        let range_start = 1u128 << (bits - 1);
        let range_end = (1u128 << bits) - 1;
        let expected = 0xb862a62eu128;
        let pubkey = scalar_mul_gen_u128(expected);

        let metrics = engine
            .solve(bits, range_start, range_end, pubkey, KangarooMode::SotaEquivalence, None)
            .expect("CUDA PTX SOTA Kangaroo failed on puzzle #32");
        assert_eq!(metrics.recovered_key_hex, "b862a62e");
    }

    #[test]
    fn test_cuda_ptx_sota_v2_virtual_sym_solves_puzzle_32() {
        let engine = CudaKangarooEngine::new().expect("Failed initializing CUDA PTX engine");
        let bits = 32;
        let range_start = 1u128 << (bits - 1);
        let range_end = (1u128 << bits) - 1;
        let expected = 0xb862a62eu128;
        let pubkey = scalar_mul_gen_u128(expected);

        let direct_cfg = SotaSearchConfig {
            label: "test_v2_direct256",
            use_stateless_v2: true,
            stored_jumps: 256,
            virtual_sym_jumps: false,
            ..SotaSearchConfig::OPTIMIZED_DEFAULT
        };
        let m_dir = engine
            .solve_sota_configured(bits, range_start, range_end, pubkey, &direct_cfg, 1, None, None)
            .expect("SOTA v2 direct 256 jumps failed on puzzle #32");
        assert_eq!(m_dir.recovered_key_hex, "b862a62e");

        let sym_cfg = SotaSearchConfig::OPTIMIZED_DEFAULT;
        let m_sym = engine
            .solve_sota_configured(bits, range_start, range_end, pubkey, &sym_cfg, 2, None, None)
            .expect("SOTA v2 virtual +/-J 512 jumps failed on puzzle #32");
        assert_eq!(m_sym.recovered_key_hex, "b862a62e");
    }
}
