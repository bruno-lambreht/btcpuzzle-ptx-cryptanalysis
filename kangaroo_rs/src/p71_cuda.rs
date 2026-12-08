//! Native CUDA PTX (`sm_89`) Puzzle #71 P2PKH search engine (`EC + SHA-256 + RIPEMD-160`).
//! Uses zero-global-center `C +/- i*G` dual-key symmetry, SafeGCD 12x62 batch inversion,
//! L2-resident prefix products, 2-stage 64-bit register bloom filter supporting 1..16 simultaneous
//! target + Proof-of-Work addresses, and specialized single-block SHA-256 + RIPEMD-160.

use std::collections::hash_map::RandomState;
use std::ffi::{CStr, CString, c_void};
use std::fs;
use std::hash::{BuildHasher, Hasher};
use std::path::Path;
use std::ptr;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use rayon::prelude::*;

use crate::hash160::{
    decode_p2pkh_address, hash160_bytes_to_le_words, hash160_compressed_pubkey,
    private_key_to_compressed_wif,
};
use crate::kangaroo_cuda::{
    CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES, CU_JIT_INFO_LOG_BUFFER,
    CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES, CUDA_SUCCESS, CudaApi, DeviceBuffer, JIT_LOG_CAPACITY,
    check_cu,
};
use crate::p71_ptx::{
    P71_CUDA_BLOCK_SIZE, P71_MAX_FOUND_RECORDS, P71_MAX_HALF_WINDOW, P71_MAX_TARGETS,
    generate_p71_ptx_with_max_regs,
};
use crate::point::{AffinePoint, scalar_mul_gen};

pub const DEFAULT_P71_BLOCKS: u32 = 230;
pub const DEFAULT_P71_HALF_WINDOW: u32 = 64;
pub const DEFAULT_P71_STEPS_PER_DISPATCH: u32 = 32;
const P71_DISPATCHES_PER_RANDOM_SUBRANGE: u64 = 128;
const P71_FOUND_OUTPUT_REL_PATH: &str = "../reports/p71_found_key.txt";

#[repr(C)]
#[derive(Clone, Copy)]
struct GTableEntry {
    x: [u64; 4],
    y: [u64; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct FoundRecord {
    gid: u32,
    step: u32,
    signed_off: i32,
    target_idx: u32,
}

fn prepare_target_words_and_bloom(targets: &[[u8; 20]]) -> Result<(Vec<[u32; 5]>, u64, u64), String> {
    if targets.is_empty() || targets.len() > P71_MAX_TARGETS {
        return Err(format!(
            "Invalid target count {} (must be in 1..={P71_MAX_TARGETS})",
            targets.len()
        ));
    }
    let mut words = Vec::with_capacity(targets.len());
    let mut bloom_a: u64 = 0;
    let mut bloom_b: u64 = 0;
    for h160 in targets {
        let w = hash160_bytes_to_le_words(h160);
        bloom_a |= 1u64 << (w[0] & 63);
        bloom_b |= 1u64 << ((w[0] >> 6) & 63);
        words.push(w);
    }
    Ok((words, bloom_a, bloom_b))
}

fn build_g_table(half_window: usize) -> Result<Vec<GTableEntry>, String> {
    if half_window == 0 || half_window > P71_MAX_HALF_WINDOW {
        return Err(format!(
            "Invalid half_window={half_window} (must be in 1..={P71_MAX_HALF_WINDOW})"
        ));
    }
    let stride = (2 * half_window + 1) as u128;
    let stride_pt = scalar_mul_gen(stride);
    let mut table = Vec::with_capacity(half_window + 1);
    table.push(GTableEntry {
        x: stride_pt.x.limbs,
        y: stride_pt.y.limbs,
    });

    let mut cur = AffinePoint::GENERATOR;
    for i in 1..=half_window {
        table.push(GTableEntry {
            x: cur.x.limbs,
            y: cur.y.limbs,
        });
        if i < half_window {
            cur = cur.add(&AffinePoint::GENERATOR);
        }
    }
    Ok(table)
}

/// Fast O(N) parallel initialization of `num_threads` starting centers `k_init(t) * G`,
/// where `k_init(t) = first_center + t * lane_key_stride`.
fn build_center_points_soa(
    first_center: u128,
    lane_key_stride: u128,
    num_threads: usize,
) -> (Vec<[u64; 2]>, Vec<[u64; 2]>, Vec<[u64; 2]>, Vec<[u64; 2]>) {
    let chunk_size = 512usize;
    let stride_pt = scalar_mul_gen(lane_key_stride);

    let points: Vec<AffinePoint> = (0..num_threads)
        .into_par_iter()
        .chunks(chunk_size)
        .flat_map_iter(|chunk| {
            let start_idx = chunk[0];
            let len = chunk.len();
            let mut local = Vec::with_capacity(len);
            let mut cur = scalar_mul_gen(first_center + (start_idx as u128) * lane_key_stride);
            for i in 0..len {
                local.push(cur);
                if i + 1 < len {
                    cur = cur.add(&stride_pt);
                }
            }
            local
        })
        .collect();

    let mut cx_lo = Vec::with_capacity(num_threads);
    let mut cx_hi = Vec::with_capacity(num_threads);
    let mut cy_lo = Vec::with_capacity(num_threads);
    let mut cy_hi = Vec::with_capacity(num_threads);
    for pt in &points {
        cx_lo.push([pt.x.limbs[0], pt.x.limbs[1]]);
        cx_hi.push([pt.x.limbs[2], pt.x.limbs[3]]);
        cy_lo.push([pt.y.limbs[0], pt.y.limbs[1]]);
        cy_hi.push([pt.y.limbs[2], pt.y.limbs[3]]);
    }
    (cx_lo, cx_hi, cy_lo, cy_hi)
}

fn os_entropy_u128() -> u128 {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0x9E37_79B9_7F4A_7C15);
    let mut h1 = RandomState::new().build_hasher();
    h1.write_u128(nanos);
    let a = h1.finish();
    let mut h2 = RandomState::new().build_hasher();
    h2.write_u64(a.wrapping_mul(0xBF58_476D_1CE4_E5B9));
    let b = h2.finish();
    ((a as u128) << 64) | (b as u128)
}

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

pub struct P71CudaEngine {
    api: CudaApi,
    ctx: *mut c_void,
    module: *mut c_void,
    search_kernel: *mut c_void,
    pass1_kernel: *mut c_void,
    pass2_kernel: *mut c_void,
    #[cfg(test)]
    test_hash160_kernel: *mut c_void,
    pub device_id: i32,
    pub device_name: String,
    pub sm_count: i32,
}

impl P71CudaEngine {
    pub fn new() -> Result<Self, String> {
        Self::for_device(0, None)
    }

    pub fn for_device(device_id: i32, max_regs: Option<u32>) -> Result<Self, String> {
        let api = CudaApi::load()?;
        check_cu(unsafe { (api.cu_init)(0) }, "cuInit")?;

        let mut dev: i32 = 0;
        check_cu(unsafe { (api.cu_device_get)(&mut dev, device_id) }, "cuDeviceGet")?;

        let mut name_buf = [0u8; 128];
        check_cu(
            unsafe { (api.cu_device_get_name)(name_buf.as_mut_ptr(), name_buf.len() as i32, dev) },
            "cuDeviceGetName",
        )?;
        let device_name = CStr::from_bytes_until_nul(&name_buf)
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|_| format!("NVIDIA CUDA GPU #{device_id}"));

        let mut sm_count: i32 = 0;
        check_cu(
            unsafe {
                (api.cu_device_get_attribute)(
                    &mut sm_count,
                    crate::kangaroo_cuda::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
                    dev,
                )
            },
            "cuDeviceGetAttribute(MULTIPROCESSOR_COUNT)",
        )?;
        if sm_count <= 0 {
            return Err(format!(
                "Invalid multiprocessor count ({sm_count}) reported for CUDA device #{device_id}"
            ));
        }

        let mut ctx: *mut c_void = ptr::null_mut();
        check_cu(unsafe { (api.cu_ctx_create)(&mut ctx, 0, dev) }, "cuCtxCreate_v2")?;

        let cleanup_ctx = |ctx_ptr: *mut c_void, mod_ptr: *mut c_void| unsafe {
            if !mod_ptr.is_null() {
                let _ = (api.cu_module_unload)(mod_ptr);
            }
            if !ctx_ptr.is_null() {
                let _ = (api.cu_ctx_destroy)(ctx_ptr);
            }
        };

        let ptx_source = generate_p71_ptx_with_max_regs(max_regs);
        let ptx_cstr = match CString::new(ptx_source) {
            Ok(s) => s,
            Err(e) => {
                cleanup_ctx(ctx, ptr::null_mut());
                return Err(format!("Invalid P71 PTX string (interior NUL): {e}"));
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
            cleanup_ctx(ctx, ptr::null_mut());
            return Err(format!(
                "cuModuleLoadDataEx(p71_ptx) failed (rc={rc}): {err_msg}"
            ));
        }

        let load_fn = |name: &'static [u8], label: &str| -> Result<*mut c_void, String> {
            let mut func: *mut c_void = ptr::null_mut();
            if let Err(e) = check_cu(
                unsafe { (api.cu_module_get_function)(&mut func, module, name.as_ptr()) },
                label,
            ) {
                cleanup_ctx(ctx, module);
                return Err(e);
            }
            Ok(func)
        };

        let search_kernel = load_fn(
            b"p71_search_kernel\0",
            "cuModuleGetFunction(p71_search_kernel)",
        )?;
        let pass1_kernel = load_fn(
            b"p71_pass1_safegcd\0",
            "cuModuleGetFunction(p71_pass1_safegcd)",
        )?;
        let pass2_kernel = load_fn(
            b"p71_pass2_hash\0",
            "cuModuleGetFunction(p71_pass2_hash)",
        )?;
        #[cfg(test)]
        let test_hash160_kernel = load_fn(
            b"p71_test_hash160\0",
            "cuModuleGetFunction(p71_test_hash160)",
        )?;

        Ok(Self {
            api,
            ctx,
            module,
            search_kernel,
            pass1_kernel,
            pass2_kernel,
            #[cfg(test)]
            test_hash160_kernel,
            device_id,
            device_name,
            sm_count,
        })
    }

    fn bind_ctx(&self) -> Result<(), String> {
        check_cu(
            unsafe { (self.api.cu_ctx_set_current)(self.ctx) },
            "cuCtxSetCurrent(P71CudaEngine)",
        )
    }

    #[cfg(test)]
    pub fn test_hash160_batch(&self, points: &[AffinePoint]) -> Result<Vec<[u8; 20]>, String> {
        self.bind_ctx()?;
        let n = points.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        let x_in: Vec<[u64; 4]> = points.iter().map(|p| p.x.limbs).collect();
        let y0_in: Vec<u64> = points.iter().map(|p| p.y.limbs[0]).collect();

        let d_x = DeviceBuffer::alloc(&self.api, n * 32)?;
        let d_y0 = DeviceBuffer::alloc(&self.api, n * 8)?;
        let d_out = DeviceBuffer::alloc(&self.api, n * 20)?;
        d_x.upload_slice(&x_in)?;
        d_y0.upload_slice(&y0_in)?;

        let mut p_x = d_x.ptr;
        let mut p_y0 = d_y0.ptr;
        let mut p_out = d_out.ptr;
        let mut p_count = n as u32;
        let mut args: [*mut c_void; 4] = [
            (&mut p_x as *mut u64).cast(),
            (&mut p_y0 as *mut u64).cast(),
            (&mut p_out as *mut u64).cast(),
            (&mut p_count as *mut u32).cast(),
        ];

        let grid = ((n as u32) + P71_CUDA_BLOCK_SIZE - 1) / P71_CUDA_BLOCK_SIZE;
        check_cu(
            unsafe {
                (self.api.cu_launch_kernel)(
                    self.test_hash160_kernel,
                    grid,
                    1,
                    1,
                    P71_CUDA_BLOCK_SIZE,
                    1,
                    1,
                    0,
                    ptr::null_mut(),
                    args.as_mut_ptr(),
                    ptr::null_mut(),
                )
            },
            "cuLaunchKernel(p71_test_hash160)",
        )?;
        check_cu(unsafe { (self.api.cu_ctx_synchronize)() }, "cuCtxSynchronize")?;

        let mut out_words = vec![[0u32; 5]; n];
        d_out.download_slice(&mut out_words)?;
        let mut out = Vec::with_capacity(n);
        for w in out_words {
            let mut bytes = [0u8; 20];
            for (i, word) in w.iter().enumerate() {
                bytes[4 * i..4 * i + 4].copy_from_slice(&word.to_le_bytes());
            }
            out.push(bytes);
        }
        Ok(out)
    }

    pub fn benchmark_throughput(
        &self,
        num_blocks: u32,
        half_window: u32,
        steps_per_dispatch: u32,
        dispatches: u32,
    ) -> Result<(u64, f64, f64), String> {
        self.bind_ctx()?;
        if num_blocks == 0 || steps_per_dispatch == 0 || dispatches == 0 {
            return Err("P71 benchmark num_blocks, steps_per_dispatch, and dispatches must be > 0".to_string());
        }
        let num_threads = (num_blocks * P71_CUDA_BLOCK_SIZE) as usize;
        let g_table = build_g_table(half_window as usize)?;
        let window_size = (2 * half_window + 1) as u64;
        let lane_stride = (window_size as u128) * (steps_per_dispatch as u128) * ((dispatches + 2) as u128);
        let first_center: u128 = (1u128 << 70) + (half_window as u128);
        let (cx_lo, cx_hi, cy_lo, cy_hi) =
            build_center_points_soa(first_center, lane_stride, num_threads);

        let dummy_target = [[0xABu8; 20]];
        let (target_words, bloom_a, bloom_b) = prepare_target_words_and_bloom(&dummy_target)?;

        let d_gtab = DeviceBuffer::alloc(&self.api, g_table.len() * std::mem::size_of::<GTableEntry>())?;
        let d_cx_lo = DeviceBuffer::alloc(&self.api, num_threads * 16)?;
        let d_cx_hi = DeviceBuffer::alloc(&self.api, num_threads * 16)?;
        let d_cy_lo = DeviceBuffer::alloc(&self.api, num_threads * 16)?;
        let d_cy_hi = DeviceBuffer::alloc(&self.api, num_threads * 16)?;
        let pref_slots = num_threads * ((half_window as usize) + 1);
        let d_pref_lo = DeviceBuffer::alloc(&self.api, pref_slots * 16)?;
        let d_pref_hi = DeviceBuffer::alloc(&self.api, pref_slots * 16)?;
        let d_targets = DeviceBuffer::alloc(&self.api, target_words.len() * 20)?;
        let d_flag = DeviceBuffer::alloc(&self.api, 4)?;
        let d_fout = DeviceBuffer::alloc(
            &self.api,
            P71_MAX_FOUND_RECORDS * std::mem::size_of::<FoundRecord>(),
        )?;

        d_gtab.upload_slice(&g_table)?;
        d_cx_lo.upload_slice(&cx_lo)?;
        d_cx_hi.upload_slice(&cx_hi)?;
        d_cy_lo.upload_slice(&cy_lo)?;
        d_cy_hi.upload_slice(&cy_hi)?;
        d_targets.upload_slice(&target_words)?;
        d_flag.zero_u32(1)?;

        let mut p_gtab = d_gtab.ptr;
        let mut p_cx_lo = d_cx_lo.ptr;
        let mut p_cx_hi = d_cx_hi.ptr;
        let mut p_cy_lo = d_cy_lo.ptr;
        let mut p_cy_hi = d_cy_hi.ptr;
        let mut p_pref_lo = d_pref_lo.ptr;
        let mut p_pref_hi = d_pref_hi.ptr;
        let mut p_targets = d_targets.ptr;
        let mut p_flag = d_flag.ptr;
        let mut p_fout = d_fout.ptr;
        let mut p_nt = num_threads as u32;
        let mut p_hw = half_window;
        let mut p_steps = steps_per_dispatch;
        let mut p_ntgt = target_words.len() as u32;
        let mut p_ba = bloom_a;
        let mut p_bb = bloom_b;

        let mut args: [*mut c_void; 16] = [
            (&mut p_gtab as *mut u64).cast(),
            (&mut p_cx_lo as *mut u64).cast(),
            (&mut p_cx_hi as *mut u64).cast(),
            (&mut p_cy_lo as *mut u64).cast(),
            (&mut p_cy_hi as *mut u64).cast(),
            (&mut p_pref_lo as *mut u64).cast(),
            (&mut p_pref_hi as *mut u64).cast(),
            (&mut p_targets as *mut u64).cast(),
            (&mut p_flag as *mut u64).cast(),
            (&mut p_fout as *mut u64).cast(),
            (&mut p_nt as *mut u32).cast(),
            (&mut p_hw as *mut u32).cast(),
            (&mut p_steps as *mut u32).cast(),
            (&mut p_ntgt as *mut u32).cast(),
            (&mut p_ba as *mut u64).cast(),
            (&mut p_bb as *mut u64).cast(),
        ];

        // Warmup dispatch
        check_cu(
            unsafe {
                (self.api.cu_launch_kernel)(
                    self.search_kernel,
                    num_blocks,
                    1,
                    1,
                    P71_CUDA_BLOCK_SIZE,
                    1,
                    1,
                    0,
                    ptr::null_mut(),
                    args.as_mut_ptr(),
                    ptr::null_mut(),
                )
            },
            "p71 bench warmup",
        )?;
        check_cu(unsafe { (self.api.cu_ctx_synchronize)() }, "p71 bench warmup sync")?;

        let started = Instant::now();
        for _ in 0..dispatches {
            check_cu(
                unsafe {
                    (self.api.cu_launch_kernel)(
                        self.search_kernel,
                        num_blocks,
                        1,
                        1,
                        P71_CUDA_BLOCK_SIZE,
                        1,
                        1,
                        0,
                        ptr::null_mut(),
                        args.as_mut_ptr(),
                        ptr::null_mut(),
                    )
                },
                "p71 bench launch",
            )?;
        }
        check_cu(unsafe { (self.api.cu_ctx_synchronize)() }, "p71 bench sync")?;
        let elapsed = started.elapsed().as_secs_f64();
        let total_keys = (num_threads as u64) * window_size * (steps_per_dispatch as u64) * (dispatches as u64);
        Ok((total_keys, elapsed, (total_keys as f64) / elapsed.max(1e-9)))
    }

    pub fn benchmark_split_throughput(
        &self,
        num_blocks: u32,
        half_window: u32,
        steps_per_dispatch: u32,
        dispatches: u32,
    ) -> Result<(u64, f64, f64), String> {
        self.bind_ctx()?;
        if num_blocks == 0 || steps_per_dispatch == 0 || dispatches == 0 {
            return Err("P71 split benchmark num_blocks, steps_per_dispatch, and dispatches must be > 0".to_string());
        }
        let num_threads = (num_blocks * P71_CUDA_BLOCK_SIZE) as usize;
        let g_table = build_g_table(half_window as usize)?;
        let window_size = (2 * half_window + 1) as u64;
        let lane_stride = (window_size as u128) * (steps_per_dispatch as u128) * ((dispatches + 2) as u128);
        let first_center: u128 = (1u128 << 70) + (half_window as u128);
        let (cx_lo, cx_hi, cy_lo, cy_hi) =
            build_center_points_soa(first_center, lane_stride, num_threads);

        let dummy_target = [[0xABu8; 20]];
        let (target_words, bloom_a, bloom_b) = prepare_target_words_and_bloom(&dummy_target)?;

        let d_gtab = DeviceBuffer::alloc(&self.api, g_table.len() * std::mem::size_of::<GTableEntry>())?;
        let d_cx_lo = DeviceBuffer::alloc(&self.api, num_threads * 16)?;
        let d_cx_hi = DeviceBuffer::alloc(&self.api, num_threads * 16)?;
        let d_cy_lo = DeviceBuffer::alloc(&self.api, num_threads * 16)?;
        let d_cy_hi = DeviceBuffer::alloc(&self.api, num_threads * 16)?;
        let pref_slots = num_threads * ((half_window as usize) + 1);
        let d_pref_lo = DeviceBuffer::alloc(&self.api, pref_slots * 16)?;
        let d_pref_hi = DeviceBuffer::alloc(&self.api, pref_slots * 16)?;
        let d_inv_lo = DeviceBuffer::alloc(&self.api, num_threads * 16)?;
        let d_inv_hi = DeviceBuffer::alloc(&self.api, num_threads * 16)?;
        let d_targets = DeviceBuffer::alloc(&self.api, target_words.len() * 20)?;
        let d_flag = DeviceBuffer::alloc(&self.api, 4)?;
        let d_fout = DeviceBuffer::alloc(
            &self.api,
            P71_MAX_FOUND_RECORDS * std::mem::size_of::<FoundRecord>(),
        )?;

        d_gtab.upload_slice(&g_table)?;
        d_cx_lo.upload_slice(&cx_lo)?;
        d_cx_hi.upload_slice(&cx_hi)?;
        d_cy_lo.upload_slice(&cy_lo)?;
        d_cy_hi.upload_slice(&cy_hi)?;
        d_targets.upload_slice(&target_words)?;
        d_flag.zero_u32(1)?;

        let mut p_gtab = d_gtab.ptr;
        let mut p_cx_lo = d_cx_lo.ptr;
        let mut p_cx_hi = d_cx_hi.ptr;
        let mut p_cy_lo = d_cy_lo.ptr;
        let mut p_cy_hi = d_cy_hi.ptr;
        let mut p_pref_lo = d_pref_lo.ptr;
        let mut p_pref_hi = d_pref_hi.ptr;
        let mut p_inv_lo = d_inv_lo.ptr;
        let mut p_inv_hi = d_inv_hi.ptr;
        let mut p_targets = d_targets.ptr;
        let mut p_flag = d_flag.ptr;
        let mut p_fout = d_fout.ptr;
        let mut p_nt = num_threads as u32;
        let mut p_hw = half_window;
        let mut p_ntgt = target_words.len() as u32;
        let mut p_ba = bloom_a;
        let mut p_bb = bloom_b;

        let mut args1: [*mut c_void; 9] = [
            (&mut p_gtab as *mut u64).cast(),
            (&mut p_cx_lo as *mut u64).cast(),
            (&mut p_cx_hi as *mut u64).cast(),
            (&mut p_pref_lo as *mut u64).cast(),
            (&mut p_pref_hi as *mut u64).cast(),
            (&mut p_inv_lo as *mut u64).cast(),
            (&mut p_inv_hi as *mut u64).cast(),
            (&mut p_nt as *mut u32).cast(),
            (&mut p_hw as *mut u32).cast(),
        ];

        let mut args2: [*mut c_void; 18] = [
            (&mut p_gtab as *mut u64).cast(),
            (&mut p_cx_lo as *mut u64).cast(),
            (&mut p_cx_hi as *mut u64).cast(),
            (&mut p_cy_lo as *mut u64).cast(),
            (&mut p_cy_hi as *mut u64).cast(),
            (&mut p_pref_lo as *mut u64).cast(),
            (&mut p_pref_hi as *mut u64).cast(),
            (&mut p_inv_lo as *mut u64).cast(),
            (&mut p_inv_hi as *mut u64).cast(),
            (&mut p_targets as *mut u64).cast(),
            (&mut p_flag as *mut u64).cast(),
            (&mut p_fout as *mut u64).cast(),
            (&mut p_nt as *mut u32).cast(),
            (&mut p_hw as *mut u32).cast(),
            ptr::null_mut(),
            (&mut p_ntgt as *mut u32).cast(),
            (&mut p_ba as *mut u64).cast(),
            (&mut p_bb as *mut u64).cast(),
        ];

        // Warmup
        for _ in 0..2 {
            let mut warmup_step: u32 = 0;
            args2[14] = ptr::addr_of_mut!(warmup_step).cast();
            check_cu(
                unsafe {
                    (self.api.cu_launch_kernel)(
                        self.pass1_kernel, num_blocks, 1, 1, P71_CUDA_BLOCK_SIZE, 1, 1, 0,
                        ptr::null_mut(), args1.as_mut_ptr(), ptr::null_mut(),
                    )
                },
                "p71 split warmup p1",
            )?;
            check_cu(
                unsafe {
                    (self.api.cu_launch_kernel)(
                        self.pass2_kernel, num_blocks, 1, 1, P71_CUDA_BLOCK_SIZE, 1, 1, 0,
                        ptr::null_mut(), args2.as_mut_ptr(), ptr::null_mut(),
                    )
                },
                "p71 split warmup p2",
            )?;
        }
        check_cu(unsafe { (self.api.cu_ctx_synchronize)() }, "p71 split warmup sync")?;

        let started = Instant::now();
        let total_steps = steps_per_dispatch * dispatches;
        for s in 0..total_steps {
            let mut step_val = s;
            args2[14] = ptr::addr_of_mut!(step_val).cast();
            check_cu(
                unsafe {
                    (self.api.cu_launch_kernel)(
                        self.pass1_kernel, num_blocks, 1, 1, P71_CUDA_BLOCK_SIZE, 1, 1, 0,
                        ptr::null_mut(), args1.as_mut_ptr(), ptr::null_mut(),
                    )
                },
                "p71 split p1",
            )?;
            check_cu(
                unsafe {
                    (self.api.cu_launch_kernel)(
                        self.pass2_kernel, num_blocks, 1, 1, P71_CUDA_BLOCK_SIZE, 1, 1, 0,
                        ptr::null_mut(), args2.as_mut_ptr(), ptr::null_mut(),
                    )
                },
                "p71 split p2",
            )?;
        }
        check_cu(unsafe { (self.api.cu_ctx_synchronize)() }, "p71 split bench sync")?;
        let elapsed = started.elapsed().as_secs_f64();
        let total_keys = (num_threads as u64) * window_size * (total_steps as u64);
        Ok((total_keys, elapsed, (total_keys as f64) / elapsed.max(1e-9)))
    }

    /// Exhaustively scans `[range_start, range_end]` simultaneously against `1..=16` HASH160 targets
    /// (e.g., 1 real Puzzle #71 target + up to 15 pool Proof-of-Work addresses).
    pub fn scan_contiguous_multi_target(
        &self,
        targets: &[[u8; 20]],
        range_start: u128,
        range_end: u128,
        stop_on_first: bool,
        num_blocks: u32,
        half_window: u32,
        steps_per_dispatch: u32,
    ) -> Result<(Vec<(usize, u128)>, u64, f64), String> {
        self.bind_ctx()?;
        if num_blocks == 0 || steps_per_dispatch == 0 {
            return Err("scan_contiguous_multi_target requires num_blocks > 0 and steps_per_dispatch > 0".to_string());
        }
        if range_end < range_start {
            return Err("Invalid scan range: range_end < range_start".to_string());
        }
        let hw = half_window as u128;
        if range_start <= 2 * hw + 1 {
            return Err(format!(
                "range_start ({range_start}) must exceed 2*half_window+1 ({}) to avoid P==Q",
                2 * hw + 1
            ));
        }

        let (target_words, bloom_a, bloom_b) = prepare_target_words_and_bloom(targets)?;
        let num_threads = (num_blocks * P71_CUDA_BLOCK_SIZE) as usize;
        let window_size = (2 * half_window + 1) as u128;
        let total_keys_span = range_end
            .checked_sub(range_start)
            .and_then(|d| d.checked_add(1))
            .ok_or_else(|| "Scan range span overflows u128".to_string())?;
        let keys_per_grid_window = (num_threads as u128) * window_size;
        let total_windows_per_thread = total_keys_span.div_ceil(keys_per_grid_window);
        let lane_key_stride = total_windows_per_thread
            .checked_mul(window_size)
            .ok_or_else(|| "lane_key_stride overflow".to_string())?;

        let first_center = range_start + hw;
        let g_table = build_g_table(half_window as usize)?;
        let (cx_lo, cx_hi, cy_lo, cy_hi) =
            build_center_points_soa(first_center, lane_key_stride, num_threads);

        let d_gtab = DeviceBuffer::alloc(&self.api, g_table.len() * std::mem::size_of::<GTableEntry>())?;
        let d_cx_lo = DeviceBuffer::alloc(&self.api, num_threads * 16)?;
        let d_cx_hi = DeviceBuffer::alloc(&self.api, num_threads * 16)?;
        let d_cy_lo = DeviceBuffer::alloc(&self.api, num_threads * 16)?;
        let d_cy_hi = DeviceBuffer::alloc(&self.api, num_threads * 16)?;
        let pref_slots = num_threads * ((half_window as usize) + 1);
        let d_pref_lo = DeviceBuffer::alloc(&self.api, pref_slots * 16)?;
        let d_pref_hi = DeviceBuffer::alloc(&self.api, pref_slots * 16)?;
        let d_inv_lo = DeviceBuffer::alloc(&self.api, num_threads * 16)?;
        let d_inv_hi = DeviceBuffer::alloc(&self.api, num_threads * 16)?;
        let d_targets = DeviceBuffer::alloc(&self.api, target_words.len() * 20)?;
        let d_flag = DeviceBuffer::alloc(&self.api, 4)?;
        let d_fout = DeviceBuffer::alloc(
            &self.api,
            P71_MAX_FOUND_RECORDS * std::mem::size_of::<FoundRecord>(),
        )?;

        d_gtab.upload_slice(&g_table)?;
        d_cx_lo.upload_slice(&cx_lo)?;
        d_cx_hi.upload_slice(&cx_hi)?;
        d_cy_lo.upload_slice(&cy_lo)?;
        d_cy_hi.upload_slice(&cy_hi)?;
        d_targets.upload_slice(&target_words)?;
        d_flag.zero_u32(1)?;

        let mut p_gtab = d_gtab.ptr;
        let mut p_cx_lo = d_cx_lo.ptr;
        let mut p_cx_hi = d_cx_hi.ptr;
        let mut p_cy_lo = d_cy_lo.ptr;
        let mut p_cy_hi = d_cy_hi.ptr;
        let mut p_pref_lo = d_pref_lo.ptr;
        let mut p_pref_hi = d_pref_hi.ptr;
        let mut p_inv_lo = d_inv_lo.ptr;
        let mut p_inv_hi = d_inv_hi.ptr;
        let mut p_targets = d_targets.ptr;
        let mut p_flag = d_flag.ptr;
        let mut p_fout = d_fout.ptr;
        let mut p_nt = num_threads as u32;
        let mut p_hw = half_window;
        let mut p_ntgt = target_words.len() as u32;
        let mut p_ba = bloom_a;
        let mut p_bb = bloom_b;

        let mut args1: [*mut c_void; 9] = [
            (&mut p_gtab as *mut u64).cast(),
            (&mut p_cx_lo as *mut u64).cast(),
            (&mut p_cx_hi as *mut u64).cast(),
            (&mut p_pref_lo as *mut u64).cast(),
            (&mut p_pref_hi as *mut u64).cast(),
            (&mut p_inv_lo as *mut u64).cast(),
            (&mut p_inv_hi as *mut u64).cast(),
            (&mut p_nt as *mut u32).cast(),
            (&mut p_hw as *mut u32).cast(),
        ];

        let mut args2: [*mut c_void; 18] = [
            (&mut p_gtab as *mut u64).cast(),
            (&mut p_cx_lo as *mut u64).cast(),
            (&mut p_cx_hi as *mut u64).cast(),
            (&mut p_cy_lo as *mut u64).cast(),
            (&mut p_cy_hi as *mut u64).cast(),
            (&mut p_pref_lo as *mut u64).cast(),
            (&mut p_pref_hi as *mut u64).cast(),
            (&mut p_inv_lo as *mut u64).cast(),
            (&mut p_inv_hi as *mut u64).cast(),
            (&mut p_targets as *mut u64).cast(),
            (&mut p_flag as *mut u64).cast(),
            (&mut p_fout as *mut u64).cast(),
            (&mut p_nt as *mut u32).cast(),
            (&mut p_hw as *mut u32).cast(),
            ptr::null_mut(),
            (&mut p_ntgt as *mut u32).cast(),
            (&mut p_ba as *mut u64).cast(),
            (&mut p_bb as *mut u64).cast(),
        ];

        let started = Instant::now();
        let mut last_progress = Instant::now();
        let mut windows_done: u128 = 0;
        let mut total_checked: u64 = 0;
        let mut found_all: Vec<(usize, u128)> = Vec::new();
        let mut host_recs = vec![FoundRecord::default(); P71_MAX_FOUND_RECORDS];

        while windows_done < total_windows_per_thread {
            let batch_steps = (total_windows_per_thread - windows_done)
                .min(steps_per_dispatch as u128) as u32;

            // Enqueue `batch_steps` split (SafeGCD 104r -> Hash160 118r) pairs asynchronously on GPU stream
            for s in 0..batch_steps {
                let mut step_val = s;
                args2[14] = ptr::addr_of_mut!(step_val).cast();
                check_cu(
                    unsafe {
                        (self.api.cu_launch_kernel)(
                            self.pass1_kernel,
                            num_blocks,
                            1,
                            1,
                            P71_CUDA_BLOCK_SIZE,
                            1,
                            1,
                            0,
                            ptr::null_mut(),
                            args1.as_mut_ptr(),
                            ptr::null_mut(),
                        )
                    },
                    "cuLaunchKernel(p71_pass1_safegcd)",
                )?;
                check_cu(
                    unsafe {
                        (self.api.cu_launch_kernel)(
                            self.pass2_kernel,
                            num_blocks,
                            1,
                            1,
                            P71_CUDA_BLOCK_SIZE,
                            1,
                            1,
                            0,
                            ptr::null_mut(),
                            args2.as_mut_ptr(),
                            ptr::null_mut(),
                        )
                    },
                    "cuLaunchKernel(p71_pass2_hash)",
                )?;
            }
            check_cu(unsafe { (self.api.cu_ctx_synchronize)() }, "cuCtxSynchronize")?;

            total_checked = total_checked.saturating_add(
                (num_threads as u64) * (window_size as u64) * (batch_steps as u64),
            );

            let mut cnt = [0u32; 1];
            d_flag.download_slice(&mut cnt)?;
            if cnt[0] > 0 {
                let n_hits = (cnt[0] as usize).min(P71_MAX_FOUND_RECORDS);
                d_fout.download_slice(&mut host_recs[..n_hits])?;
                d_flag.zero_u32(1)?;

                for hit in &host_recs[..n_hits] {
                    let tidx = hit.target_idx as usize;
                    if tidx >= targets.len() {
                        return Err(format!("GPU returned out-of-range target_idx={tidx}"));
                    }
                    let center_at_hit = first_center
                        + (hit.gid as u128) * lane_key_stride
                        + (windows_done + (hit.step as u128)) * window_size;
                    let candidate = if hit.signed_off >= 0 {
                        center_at_hit + (hit.signed_off as u128)
                    } else {
                        center_at_hit - ((-hit.signed_off) as u128)
                    };

                    let verified_h160 = hash160_compressed_pubkey(&scalar_mul_gen(candidate));
                    if verified_h160 != targets[tidx] {
                        return Err(format!(
                            "CRITICAL P71 MISMATCH: gid={} step={} off={} tidx={tidx} key={candidate:x}",
                            hit.gid, hit.step, hit.signed_off
                        ));
                    }
                    if candidate >= range_start
                        && candidate <= range_end
                        && !found_all.iter().any(|&(t, k)| t == tidx && k == candidate)
                    {
                        found_all.push((tidx, candidate));
                    }
                }

                if (stop_on_first && !found_all.is_empty()) || found_all.len() == targets.len() {
                    return Ok((found_all, total_checked, started.elapsed().as_secs_f64()));
                }
            }

            windows_done += batch_steps as u128;
            if last_progress.elapsed().as_secs() >= 5 {
                let elapsed = started.elapsed().as_secs_f64();
                let pct = ((windows_done as f64) / (total_windows_per_thread as f64) * 100.0).min(100.0);
                let gkeys = (total_checked as f64) / elapsed.max(1e-9) / 1e9;
                let rem_keys = total_keys_span.saturating_sub(total_checked as u128) as f64;
                let eta_min = (rem_keys / (gkeys * 1e9).max(1.0)) / 60.0;
                eprintln!(
                    "[p71-range] {pct:5.2}% | {:.2}B/{:.2}B keys | {gkeys:.3} Gkeys/s | hits={}/{} | ETA {eta_min:.1}m",
                    (total_checked as f64) / 1e9,
                    (total_keys_span as f64) / 1e9,
                    found_all.len(),
                    targets.len()
                );
                last_progress = Instant::now();
            }
        }

        Ok((found_all, total_checked, started.elapsed().as_secs_f64()))
    }

    pub fn scan_contiguous_range(
        &self,
        target_hash160: [u8; 20],
        range_start: u128,
        range_end: u128,
        num_blocks: u32,
        half_window: u32,
        steps_per_dispatch: u32,
    ) -> Result<(Option<u128>, u64, f64), String> {
        let (hits, checked, sec) = self.scan_contiguous_multi_target(
            &[target_hash160],
            range_start,
            range_end,
            true,
            num_blocks,
            half_window,
            steps_per_dispatch,
        )?;
        Ok((hits.first().map(|&(_, k)| k), checked, sec))
    }

    /// Scans uniformly random contiguous sub-ranges inside `[range_start, range_end]` (e.g. Puzzle #71).
    /// `max_seconds == 0` runs indefinitely until hit or Ctrl+C.
    pub fn scan_random_subranges(
        &self,
        target_address: &str,
        range_start: u128,
        range_end: u128,
        max_seconds: u64,
        num_blocks: u32,
        half_window: u32,
        steps_per_dispatch: u32,
    ) -> Result<Option<u128>, String> {
        self.bind_ctx()?;
        if num_blocks == 0 || steps_per_dispatch == 0 {
            return Err("scan_random_subranges requires num_blocks > 0 and steps_per_dispatch > 0".to_string());
        }
        let hw = half_window as u128;
        if range_start <= 2 * hw + 1 {
            return Err(format!(
                "range_start ({range_start}) must exceed 2*half_window+1 ({}) to avoid P==Q",
                2 * hw + 1
            ));
        }
        let target_hash160 = decode_p2pkh_address(target_address)?;
        let num_threads = (num_blocks * P71_CUDA_BLOCK_SIZE) as usize;
        let window_size = (2 * half_window + 1) as u128;
        let subrange_span = (num_threads as u128)
            * window_size
            * (steps_per_dispatch as u128)
            * (P71_DISPATCHES_PER_RANDOM_SUBRANGE as u128);
        let full_span = range_end
            .checked_sub(range_start)
            .and_then(|d| d.checked_add(1))
            .ok_or_else(|| "Invalid range: end < start or u128 span overflow".to_string())?;
        if subrange_span >= full_span {
            let (found, checked, sec) = self.scan_contiguous_range(
                target_hash160,
                range_start,
                range_end,
                num_blocks,
                half_window,
                steps_per_dispatch,
            )?;
            println!(
                "Exhaustive scan complete: {} keys in {:.3}s => {:.3} Gkeys/s",
                checked,
                sec,
                (checked as f64) / sec.max(1e-9) / 1e9
            );
            return Ok(found);
        }

        let max_offset = (full_span - subrange_span).saturating_add(1);
        let seed_raw = os_entropy_u128();
        let mut rng_state = (seed_raw as u64) ^ ((seed_raw >> 64) as u64);

        let (target_words, bloom_a, bloom_b) = prepare_target_words_and_bloom(&[target_hash160])?;
        let g_table = build_g_table(half_window as usize)?;
        let d_gtab = DeviceBuffer::alloc(&self.api, g_table.len() * std::mem::size_of::<GTableEntry>())?;
        let d_cx_lo = DeviceBuffer::alloc(&self.api, num_threads * 16)?;
        let d_cx_hi = DeviceBuffer::alloc(&self.api, num_threads * 16)?;
        let d_cy_lo = DeviceBuffer::alloc(&self.api, num_threads * 16)?;
        let d_cy_hi = DeviceBuffer::alloc(&self.api, num_threads * 16)?;
        let pref_slots = num_threads * ((half_window as usize) + 1);
        let d_pref_lo = DeviceBuffer::alloc(&self.api, pref_slots * 16)?;
        let d_pref_hi = DeviceBuffer::alloc(&self.api, pref_slots * 16)?;
        let d_targets = DeviceBuffer::alloc(&self.api, target_words.len() * 20)?;
        let d_flag = DeviceBuffer::alloc(&self.api, 4)?;
        let d_fout = DeviceBuffer::alloc(
            &self.api,
            P71_MAX_FOUND_RECORDS * std::mem::size_of::<FoundRecord>(),
        )?;
        d_gtab.upload_slice(&g_table)?;
        d_targets.upload_slice(&target_words)?;

        let lane_key_stride =
            (steps_per_dispatch as u128) * (P71_DISPATCHES_PER_RANDOM_SUBRANGE as u128) * window_size;
        let keys_per_dispatch = (num_threads as u64) * (window_size as u64) * (steps_per_dispatch as u64);

        let mut p_gtab = d_gtab.ptr;
        let mut p_cx_lo = d_cx_lo.ptr;
        let mut p_cx_hi = d_cx_hi.ptr;
        let mut p_cy_lo = d_cy_lo.ptr;
        let mut p_cy_hi = d_cy_hi.ptr;
        let mut p_pref_lo = d_pref_lo.ptr;
        let mut p_pref_hi = d_pref_hi.ptr;
        let mut p_targets = d_targets.ptr;
        let mut p_flag = d_flag.ptr;
        let mut p_fout = d_fout.ptr;
        let mut p_nt = num_threads as u32;
        let mut p_hw = half_window;
        let mut p_steps = steps_per_dispatch;
        let mut p_ntgt: u32 = 1;
        let mut p_ba = bloom_a;
        let mut p_bb = bloom_b;

        let mut args: [*mut c_void; 16] = [
            (&mut p_gtab as *mut u64).cast(),
            (&mut p_cx_lo as *mut u64).cast(),
            (&mut p_cx_hi as *mut u64).cast(),
            (&mut p_cy_lo as *mut u64).cast(),
            (&mut p_cy_hi as *mut u64).cast(),
            (&mut p_pref_lo as *mut u64).cast(),
            (&mut p_pref_hi as *mut u64).cast(),
            (&mut p_targets as *mut u64).cast(),
            (&mut p_flag as *mut u64).cast(),
            (&mut p_fout as *mut u64).cast(),
            (&mut p_nt as *mut u32).cast(),
            (&mut p_hw as *mut u32).cast(),
            (&mut p_steps as *mut u32).cast(),
            (&mut p_ntgt as *mut u32).cast(),
            (&mut p_ba as *mut u64).cast(),
            (&mut p_bb as *mut u64).cast(),
        ];

        println!(
            "P71 CUDA PTX Scanner [{}] | target={} | blk={} M={} ({} keys/win) | range=[0x{:x}..0x{:x}]",
            self.device_name,
            target_address,
            num_blocks,
            half_window,
            window_size,
            range_start,
            range_end
        );

        let global_start = Instant::now();
        let mut total_keys: u128 = 0;
        let mut subrange_idx: u64 = 0;

        loop {
            let r_lo = splitmix64(&mut rng_state) as u128;
            let r_hi = splitmix64(&mut rng_state) as u128;
            let rand_off = ((r_hi << 64) | r_lo) % max_offset;
            let sub_start = range_start + rand_off;
            let first_center = sub_start + (half_window as u128);

            let (cx_lo, cx_hi, cy_lo, cy_hi) =
                build_center_points_soa(first_center, lane_key_stride, num_threads);
            d_cx_lo.upload_slice(&cx_lo)?;
            d_cx_hi.upload_slice(&cx_hi)?;
            d_cy_lo.upload_slice(&cy_lo)?;
            d_cy_hi.upload_slice(&cy_hi)?;
            d_flag.zero_u32(1)?;

            let mut windows_done: u128 = 0;
            for _ in 0..P71_DISPATCHES_PER_RANDOM_SUBRANGE {
                check_cu(
                    unsafe {
                        (self.api.cu_launch_kernel)(
                            self.search_kernel,
                            num_blocks,
                            1,
                            1,
                            P71_CUDA_BLOCK_SIZE,
                            1,
                            1,
                            0,
                            ptr::null_mut(),
                            args.as_mut_ptr(),
                            ptr::null_mut(),
                        )
                    },
                    "p71 random scan launch",
                )?;
                check_cu(unsafe { (self.api.cu_ctx_synchronize)() }, "p71 random scan sync")?;

                total_keys += keys_per_dispatch as u128;

                let mut flag = [0u32; 1];
                d_flag.download_slice(&mut flag)?;
                if flag[0] != 0 {
                    let mut rec = [FoundRecord::default(); 1];
                    d_fout.download_slice(&mut rec)?;
                    let hit = rec[0];
                    let center_at_hit = first_center
                        + (hit.gid as u128) * lane_key_stride
                        + (windows_done + (hit.step as u128)) * window_size;
                    let candidate = if hit.signed_off >= 0 {
                        center_at_hit + (hit.signed_off as u128)
                    } else {
                        center_at_hit - ((-hit.signed_off) as u128)
                    };
                    let verified_h160 = hash160_compressed_pubkey(&scalar_mul_gen(candidate));
                    if verified_h160 != target_hash160 {
                        return Err(format!(
                            "CRITICAL P71 MISMATCH on candidate 0x{candidate:x}!"
                        ));
                    }
                    let wif = private_key_to_compressed_wif(candidate);
                    let msg = format!(
                        "FOUND TARGET {target_address}!\nPrivate Key (hex): {candidate:064x}\nPrivate Key (WIF): {wif}\nCRITICAL: DO NOT broadcast to public mempool — submit raw signed tx directly via MARA Slipstream!\n"
                    );
                    println!("\n{msg}");
                    let out_path = Path::new(P71_FOUND_OUTPUT_REL_PATH);
                    if let Some(parent) = out_path.parent().filter(|p| !p.as_os_str().is_empty()) {
                        if let Err(err) = fs::create_dir_all(parent) {
                            eprintln!("ERROR creating directory {}: {err}", parent.display());
                        }
                    }
                    if let Err(err) = fs::write(out_path, &msg) {
                        eprintln!("ERROR writing found key to {P71_FOUND_OUTPUT_REL_PATH}: {err}");
                    }
                    return Ok(Some(candidate));
                }

                windows_done += steps_per_dispatch as u128;
                if max_seconds > 0 && global_start.elapsed().as_secs() >= max_seconds {
                    let elapsed = global_start.elapsed().as_secs_f64();
                    let gkeys = (total_keys as f64) / elapsed.max(1e-9) / 1e9;
                    println!(
                        "[sub#{subrange_idx}] sub_start=0x{sub_start:018x} | total={:.3}B keys in {:.2}s => {:.3} Gkeys/s (timeout reached)",
                        (total_keys as f64) / 1e9,
                        elapsed,
                        gkeys
                    );
                    return Ok(None);
                }
            }

            let elapsed = global_start.elapsed().as_secs_f64();
            let gkeys = (total_keys as f64) / elapsed.max(1e-9) / 1e9;
            println!(
                "[sub#{subrange_idx}] sub_start=0x{sub_start:018x}..+0x{subrange_span:x} | total={:.3}B keys in {:.2}s => {:.3} Gkeys/s",
                (total_keys as f64) / 1e9,
                elapsed,
                gkeys
            );
            subrange_idx += 1;
        }
    }
}

impl Drop for P71CudaEngine {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_p71_ptx_hash160_bit_exact_against_cpu() {
        let engine = P71CudaEngine::new().expect("RTX 4070 CUDA PTX P71 init failed");
        let count = 256usize;
        let mut points = Vec::with_capacity(count);
        let mut cur = scalar_mul_gen(0x1_0000_0001u128);
        for i in 0..count {
            points.push(cur);
            if i + 1 < count {
                cur = cur.add(&AffinePoint::GENERATOR);
            }
        }
        points[0] = scalar_mul_gen(0x1);
        points[1] = scalar_mul_gen(0xdc2a04);
        points[2] = scalar_mul_gen(0xb862a62e);
        points[3] = scalar_mul_gen(0xe9ae4933d6);

        let gpu_hashes = engine
            .test_hash160_batch(&points)
            .expect("p71_test_hash160 kernel execution failed");
        for (idx, (pt, gpu_h)) in points.iter().zip(gpu_hashes.iter()).enumerate() {
            let cpu_h = hash160_compressed_pubkey(pt);
            assert_eq!(
                gpu_h, &cpu_h,
                "PTX hash160 mismatch at vector {idx}: x={:016x?}, y_odd={}",
                pt.x.limbs,
                pt.y.is_odd()
            );
        }
    }

    #[test]
    fn test_p71_ptx_blind_solves_real_puzzle_24_from_address_only() {
        let engine = P71CudaEngine::new().expect("RTX 4070 CUDA PTX P71 init failed");
        let target_h160 = decode_p2pkh_address("1rSnXMr63jdCuegJFuidJqWxUPV7AtUf7").unwrap();
        let (found, checked, sec) = engine
            .scan_contiguous_range(target_h160, 0x800000, 0xffffff, 92, 32, 8)
            .expect("Puzzle #24 PTX scan failed");
        assert_eq!(found, Some(0xdc2a04), "Failed to recover exact Puzzle #24 private key");
        assert!(checked > 0 && sec > 0.0);
        println!(
            "Puzzle #24 P2PKH blind-solved (address only): key=0xdc2a04 in {:.3}s ({:.3} Gkeys/s)",
            sec,
            (checked as f64) / sec / 1e9
        );
    }

    #[test]
    fn test_p71_ptx_handles_center_plus_and_minus_offsets() {
        let engine = P71CudaEngine::new().expect("RTX 4070 CUDA PTX P71 init failed");
        let base: u128 = 0x10_0000_0000;
        let hw = 16u32;
        let test_keys = [
            base,
            base + (hw as u128),
            base + (hw as u128) + 7,
            base + (hw as u128) - 5,
            base + 200_000,
        ];
        for &k in &test_keys {
            let h160 = hash160_compressed_pubkey(&scalar_mul_gen(k));
            let (found, _, _) = engine
                .scan_contiguous_range(h160, base, base + 250_000, 4, hw, 8)
                .expect("offset coverage scan failed");
            assert_eq!(found, Some(k), "Missed key 0x{k:x} in contiguous window scan");
        }
    }

    #[test]
    fn test_p71_ptx_multi_target_pow_recovers_all_targets_in_one_pass() {
        let engine = P71CudaEngine::new().expect("RTX 4070 CUDA PTX P71 init failed");
        // Real Puzzle #24 target + 3 planted Proof-of-Work keys inside [0x800000..0xffffff]
        let expected_keys: [u128; 4] = [0xdc2a04, 0x812345, 0xa5a5a5, 0xfedcba];
        let targets: Vec<[u8; 20]> = expected_keys
            .iter()
            .map(|&k| hash160_compressed_pubkey(&scalar_mul_gen(k)))
            .collect();

        let (hits, checked, sec) = engine
            .scan_contiguous_multi_target(&targets, 0x800000, 0xffffff, false, 92, 64, 8)
            .expect("multi-target PoW scan failed");
        assert_eq!(
            hits.len(),
            expected_keys.len(),
            "Expected all 4 multi-target PoW hits, got {hits:?}"
        );
        for (idx, &expected_k) in expected_keys.iter().enumerate() {
            assert!(
                hits.contains(&(idx, expected_k)),
                "Missing multi-target hit idx={idx} key=0x{expected_k:x}"
            );
        }
        println!(
            "Multi-target PoW (4 simultaneous P2PKH targets): 4/4 recovered in {:.3}s ({:.3} Gkeys/s)",
            sec,
            (checked as f64) / sec / 1e9
        );
    }
}
