use std::time::Instant;

use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;

use crate::field::FieldElement;
use crate::kangaroo_common::{
    DpCollisionTable, DpObservation, JUMP_TABLE_SIZE, JumpTable, KangarooMode,
    build_initial_kangaroos,
};
use crate::kangaroo_cpu::SolveMetrics;
use crate::point::AffinePoint;

const WORKGROUP_SIZE: u32 = 64;
const DEFAULT_BATCH_PER_THREAD: u32 = 16;
const MAX_DP_RECORDS_PER_DISPATCH: u32 = 65_536;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuParams {
    num_threads: u32,
    batch_per_thread: u32,
    steps_per_dispatch: u32,
    dp_mask: u32,
    max_dps: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuKangaroo {
    x: [u32; 8],
    y: [u32; 8],
    dist: [u32; 4],
    herd: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuJump {
    x: [u32; 8],
    y: [u32; 8],
    dist_lo: u32,
    dist_hi: u32,
    pad0: u32,
    pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuDpRecord {
    x: [u32; 8],
    dist: [u32; 4],
    herd: u32,
    y_is_odd: u32,
    pad0: u32,
    pad1: u32,
}

pub struct GpuKangarooEngine {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    pub adapter_name: String,
}

impl GpuKangarooEngine {
    pub async fn new_async() -> Result<Self, String> {
        let backend_choice =
            std::env::var("KANGAROO_WGPU_BACKEND").unwrap_or_else(|_| "dx12".to_string());
        let backends = match backend_choice.to_ascii_lowercase().as_str() {
            "dx12" => wgpu::Backends::DX12,
            "vulkan" => wgpu::Backends::VULKAN,
            _ => wgpu::Backends::VULKAN | wgpu::Backends::DX12,
        };
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends,
            ..Default::default()
        });
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
            })
            .await
            .ok_or_else(|| format!("No high-performance GPU adapter found via wgpu ({backend_choice})"))?;

        let adapter_name = format!("{} ({:?})", adapter.get_info().name, adapter.get_info().backend);
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor::default(), None)
            .await
            .map_err(|e| format!("Failed requesting wgpu device: {e}"))?;

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("kangaroo_shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/kangaroo.wgsl").into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("kangaroo_pipeline"),
            layout: None,
            module: &shader,
            entry_point: Some("kangaroo_step"),
            compilation_options: Default::default(),
            cache: None,
        });

        Ok(Self {
            device,
            queue,
            pipeline,
            adapter_name,
        })
    }

    pub fn new() -> Result<Self, String> {
        pollster::block_on(Self::new_async())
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
        pollster::block_on(self.solve_async(
            bits,
            range_start,
            range_end,
            target_pubkey,
            mode,
            dp_bits_override,
        ))
    }

    pub async fn solve_async(
        &self,
        bits: u32,
        range_start: u128,
        range_end: u128,
        target_pubkey: AffinePoint,
        mode: KangarooMode,
        dp_bits_override: Option<u32>,
    ) -> Result<SolveMetrics, String> {
        if mode == KangarooMode::SotaEquivalence {
            return Err(
                "SotaEquivalence mode is not supported by the wgpu WGSL backend (use 'cuda' or 'cpu', or run wgpu with 'three'/'standard')".to_string(),
            );
        }
        if range_end < range_start {
            return Err("Invalid range: range_end < range_start".to_string());
        }
        let (num_threads, batch_per_thread, steps_per_dispatch, auto_dp_bits) =
            choose_gpu_launch_geometry(bits);
        let num_kangaroos = (num_threads * batch_per_thread) as usize;
        let range_width = range_end.saturating_sub(range_start).saturating_add(1);
        let dp_bits = dp_bits_override.unwrap_or(auto_dp_bits);
        if dp_bits == 0 || dp_bits > 32 {
            return Err(format!("Invalid GPU dp_bits={dp_bits} (expected 1..=32)"));
        }
        let dp_mask: u32 = ((1u64 << dp_bits) - 1) as u32;

        let jump_table = JumpTable::build(range_width, num_kangaroos, mode);
        let initial =
            build_initial_kangaroos(range_start, range_end, target_pubkey, num_kangaroos, mode);

        let gpu_jumps: Vec<GpuJump> = (0..JUMP_TABLE_SIZE)
            .map(|i| GpuJump {
                x: jump_table.points[i].x.to_u32_limbs(),
                y: jump_table.points[i].y.to_u32_limbs(),
                dist_lo: jump_table.distances[i] as u32,
                dist_hi: (jump_table.distances[i] >> 32) as u32,
                pad0: 0,
                pad1: 0,
            })
            .collect();

        let gpu_kangaroos: Vec<GpuKangaroo> = initial
            .iter()
            .map(|k| GpuKangaroo {
                x: k.point.x.to_u32_limbs(),
                y: k.point.y.to_u32_limbs(),
                dist: i128_to_u32_limbs(k.distance),
                herd: k.herd as u32,
                pad0: 0,
                pad1: 0,
                pad2: 0,
            })
            .collect();

        let params = GpuParams {
            num_threads,
            batch_per_thread,
            steps_per_dispatch,
            dp_mask,
            max_dps: MAX_DP_RECORDS_PER_DISPATCH,
            pad0: 0,
            pad1: 0,
            pad2: 0,
        };

        let params_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("params"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let jumps_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("jumps"),
            contents: bytemuck::cast_slice(&gpu_jumps),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let kangaroos_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("kangaroos"),
            contents: bytemuck::cast_slice(&gpu_kangaroos),
            usage: wgpu::BufferUsages::STORAGE,
        });

        let dp_out_bytes =
            (MAX_DP_RECORDS_PER_DISPATCH as u64) * (std::mem::size_of::<GpuDpRecord>() as u64);
        let dp_out_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("dp_out"),
            size: dp_out_bytes,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let dp_staging_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("dp_staging"),
            size: dp_out_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let counter_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("dp_counter"),
            contents: bytemuck::bytes_of(&0u32),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
        });
        let counter_staging_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("dp_counter_staging"),
            size: 4,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("kangaroo_bind_group"),
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: jumps_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: kangaroos_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: dp_out_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: counter_buf.as_entire_binding() },
            ],
        });

        let mut collision_table = DpCollisionTable::new(range_start, range_end, target_pubkey);
        let workgroups_x = num_threads / WORKGROUP_SIZE;
        let ops_per_dispatch = (num_kangaroos as u64) * (steps_per_dispatch as u64);
        let max_ops_guard = (((range_width as f64).sqrt() * 25.0) as u64).max(ops_per_dispatch * 4);
        let mut total_ops: u64 = 0;

        let started = Instant::now();

        loop {
            if total_ops > max_ops_guard {
                return Err(format!(
                    "GPU Kangaroo exceeded safety budget ({total_ops} ops > {max_ops_guard}, DPs={}) without collision",
                    collision_table.total_dps
                ));
            }
            self.queue.write_buffer(&counter_buf, 0, bytemuck::bytes_of(&0u32));

            let mut encoder = self.device.create_command_encoder(&Default::default());
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                pass.set_pipeline(&self.pipeline);
                pass.set_bind_group(0, &bind_group, &[]);
                pass.dispatch_workgroups(workgroups_x, 1, 1);
            }
            encoder.copy_buffer_to_buffer(&counter_buf, 0, &counter_staging_buf, 0, 4);
            self.queue.submit(Some(encoder.finish()));

            total_ops += ops_per_dispatch;

            let count_bytes = read_staging_buffer_bytes(&self.device, &counter_staging_buf, 4).await?;
            let raw_count = u32::from_le_bytes(count_bytes[0..4].try_into().unwrap());
            let dp_count = raw_count.min(MAX_DP_RECORDS_PER_DISPATCH);
            if dp_count == 0 {
                continue;
            }

            let copy_size = (dp_count as u64) * (std::mem::size_of::<GpuDpRecord>() as u64);
            let mut copy_encoder = self.device.create_command_encoder(&Default::default());
            copy_encoder.copy_buffer_to_buffer(&dp_out_buf, 0, &dp_staging_buf, 0, copy_size);
            self.queue.submit(Some(copy_encoder.finish()));

            let dp_bytes =
                read_staging_buffer_bytes(&self.device, &dp_staging_buf, copy_size).await?;
            let records: &[GpuDpRecord] = bytemuck::cast_slice(&dp_bytes);

            for rec in records {
                let obs = DpObservation {
                    x_limbs: FieldElement::from_u32_limbs(rec.x).limbs,
                    y_is_odd: rec.y_is_odd == 1,
                    distance: u32_limbs_to_i128(rec.dist),
                    herd: rec.herd as u8,
                };
                if let Some(recovered) = collision_table.insert_and_check(obs) {
                    let elapsed = started.elapsed().as_secs_f64();
                    let sqrt_n = (range_width as f64).sqrt();
                    return Ok(SolveMetrics {
                        backend: format!("gpu_wgpu[{}]", self.adapter_name),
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

    pub fn benchmark_throughput(
        &self,
        num_workgroups: u32,
        steps_per_dispatch: u32,
        dispatches: u32,
    ) -> Result<(String, u64, f64, f64), String> {
        let num_threads = num_workgroups * WORKGROUP_SIZE;
        let num_kangaroos = (num_threads * DEFAULT_BATCH_PER_THREAD) as usize;
        let range_start = 1u128 << 49;
        let range_end = (1u128 << 50) - 1;
        let target = AffinePoint::GENERATOR;

        let jump_table = JumpTable::build(
            range_end - range_start + 1,
            num_kangaroos,
            KangarooMode::ThreeKangaroo,
        );
        let initial = build_initial_kangaroos(
            range_start,
            range_end,
            target,
            num_kangaroos,
            KangarooMode::ThreeKangaroo,
        );

        let gpu_jumps: Vec<GpuJump> = (0..JUMP_TABLE_SIZE)
            .map(|i| GpuJump {
                x: jump_table.points[i].x.to_u32_limbs(),
                y: jump_table.points[i].y.to_u32_limbs(),
                dist_lo: jump_table.distances[i] as u32,
                dist_hi: (jump_table.distances[i] >> 32) as u32,
                pad0: 0,
                pad1: 0,
            })
            .collect();
        let gpu_kangaroos: Vec<GpuKangaroo> = initial
            .iter()
            .map(|k| GpuKangaroo {
                x: k.point.x.to_u32_limbs(),
                y: k.point.y.to_u32_limbs(),
                dist: i128_to_u32_limbs(k.distance),
                herd: k.herd as u32,
                pad0: 0,
                pad1: 0,
                pad2: 0,
            })
            .collect();

        let params = GpuParams {
            num_threads,
            batch_per_thread: DEFAULT_BATCH_PER_THREAD,
            steps_per_dispatch,
            dp_mask: 0xFFFF_FFFF,
            max_dps: 64,
            pad0: 0,
            pad1: 0,
            pad2: 0,
        };

        let params_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("bench_params"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let jumps_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("bench_jumps"),
            contents: bytemuck::cast_slice(&gpu_jumps),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let kangaroos_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("bench_kangaroos"),
            contents: bytemuck::cast_slice(&gpu_kangaroos),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let dp_out_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("bench_dp_out"),
            size: 64 * (std::mem::size_of::<GpuDpRecord>() as u64),
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let counter_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("bench_counter"),
            contents: bytemuck::bytes_of(&0u32),
            usage: wgpu::BufferUsages::STORAGE,
        });

        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bench_bg"),
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: jumps_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: kangaroos_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: dp_out_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: counter_buf.as_entire_binding() },
            ],
        });

        // Warmup dispatch
        let mut enc = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(num_workgroups, 1, 1);
        }
        self.queue.submit(Some(enc.finish()));
        self.device.poll(wgpu::Maintain::Wait);

        let started = Instant::now();
        for _ in 0..dispatches {
            let mut enc = self.device.create_command_encoder(&Default::default());
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&self.pipeline);
                pass.set_bind_group(0, &bind_group, &[]);
                pass.dispatch_workgroups(num_workgroups, 1, 1);
            }
            self.queue.submit(Some(enc.finish()));
        }
        self.device.poll(wgpu::Maintain::Wait);
        let elapsed = started.elapsed().as_secs_f64();
        let total_ops = (num_kangaroos as u64) * (steps_per_dispatch as u64) * (dispatches as u64);
        Ok((self.adapter_name.clone(), total_ops, elapsed, (total_ops as f64) / elapsed.max(1e-9)))
    }
}

fn i128_to_u32_limbs(val: i128) -> [u32; 4] {
    let raw = val as u128;
    [
        raw as u32,
        (raw >> 32) as u32,
        (raw >> 64) as u32,
        (raw >> 96) as u32,
    ]
}

fn u32_limbs_to_i128(w: [u32; 4]) -> i128 {
    let raw = (w[0] as u128)
        | ((w[1] as u128) << 32)
        | ((w[2] as u128) << 64)
        | ((w[3] as u128) << 96);
    raw as i128
}

fn choose_gpu_launch_geometry(bits: u32) -> (u32, u32, u32, u32) {
    // Choose (workgroups, steps_per_dispatch, dp_bits) so expected DPs/dispatch stay <= 16k
    // (never overflowing MAX_DP_RECORDS_PER_DISPATCH = 65,536) while saturating the RTX 4070.
    let (num_workgroups, steps_per_dispatch, dp_bits) = if bits <= 26 {
        (1u32, 16u32, 4u32)
    } else if bits <= 34 {
        (4u32, 16u32, 4u32)
    } else if bits <= 42 {
        (16u32, 32u32, 6u32)
    } else if bits <= 50 {
        (32u32, 64u32, 7u32)
    } else if bits <= 54 {
        (64u32, 96u32, 9u32)
    } else if bits <= 58 {
        (64u32, 128u32, 10u32)
    } else {
        (128u32, 128u32, 11u32)
    };
    let num_threads = num_workgroups * WORKGROUP_SIZE;
    (num_threads, DEFAULT_BATCH_PER_THREAD, steps_per_dispatch, dp_bits)
}

async fn read_staging_buffer_bytes(
    device: &wgpu::Device,
    staging: &wgpu::Buffer,
    len_bytes: u64,
) -> Result<Vec<u8>, String> {
    let slice = staging.slice(..len_bytes);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    device.poll(wgpu::Maintain::Wait);
    let map_res = rx
        .recv()
        .map_err(|e| format!("GPU buffer map channel error: {e}"))?;
    map_res.map_err(|e| format!("GPU buffer map failed: {e}"))?;

    let view = slice.get_mapped_range();
    let bytes = view.to_vec();
    drop(view);
    staging.unmap();
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::point::scalar_mul_gen_u128;

    #[test]
    fn test_gpu_solves_real_puzzle_24() {
        let engine = GpuKangarooEngine::new().expect("Failed initializing GPU engine");
        let bits = 24;
        let range_start = 1u128 << (bits - 1);
        let range_end = (1u128 << bits) - 1;
        let expected = 0xdc2a04u128;
        let pubkey = scalar_mul_gen_u128(expected);

        let metrics = engine
            .solve(bits, range_start, range_end, pubkey, KangarooMode::ThreeKangaroo, None)
            .expect("GPU Kangaroo failed on puzzle #24");
        assert_eq!(metrics.recovered_key_hex, "dc2a04");
    }
}
