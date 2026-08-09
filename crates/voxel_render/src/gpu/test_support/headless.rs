//! Headless GPU 设备基建（`#[cfg(test)]`，跨子模块共享）。
//!
//! 无 surface 的 wgpu 实例：`Instance::new_without_display_handle()` →
//! `request_adapter`（不带 `compatible_surface`）→ `request_device`
//! （`Features::default()`，与 bootstarp_render 一致；storage/compute/indirect
//! 均为核心特性，无需额外 feature）。async 由 `pollster::block_on` 驱动。
//!
//! buffer 上传一律走 `queue.write_buffer`（不用 `create_buffer_init`，为 C3
//! 的 `STORAGE + COPY_DST` 用途铺垫）；读回走 staging buffer
//! （`COPY_DST | MAP_READ`）+ `copy_buffer_to_buffer` + `map_async`。
//!
//! **无物理 GPU 降级**：`create()` 返回 `Err` 时调用方测试打印 skip 原因并
//! `return`（环境受限，**不静默通过**、不 panic 整个测试套件）。

use std::sync::mpsc;

/// Headless 设备创建错误（无可用 GPU 环境的降级信号）。
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum HeadlessError {
    /// `request_adapter` 失败（无可用适配器，如无 GPU 的 CI/容器）。
    Adapter,
    /// `request_device` 失败（设备/特性不可满足）。
    Device,
}

/// 读回错误。
///
/// 手动实现 `Debug`（而非 derive），使 `Async`/`Range` 字段在 dead code
/// 分析中被视为已读取，同时保留底层 wgpu 错误的上下文。
pub enum ReadbackError {
    /// `map_async` 失败。
    Async(wgpu::BufferAsyncError),
    /// `get_mapped_range` 失败。
    Range(wgpu::MapRangeError),
    /// `device.poll` 失败（设备异常）。
    Poll,
    /// map 回调通道断开（不应发生）。
    Channel,
}

impl std::fmt::Debug for ReadbackError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ReadbackError::Async(e) => f.debug_tuple("Async").field(e).finish(),
            ReadbackError::Range(e) => f.debug_tuple("Range").field(e).finish(),
            ReadbackError::Poll => f.write_str("Poll"),
            ReadbackError::Channel => f.write_str("Channel"),
        }
    }
}

/// Headless 设备上下文：只有 device + queue，无 surface。
pub struct HeadlessContext {
    /// wgpu 设备。
    pub device: wgpu::Device,
    /// 命令队列（上传/提交用）。
    pub queue: wgpu::Queue,
}

impl HeadlessContext {
    /// 创建 headless 设备（无 GPU 环境返回 [`HeadlessError`]，由调用方降级）。
    pub fn create() -> Result<Self, HeadlessError> {
        pollster::block_on(async {
            let instance =
                wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
            let adapter = instance
                .request_adapter(&wgpu::RequestAdapterOptions {
                    compatible_surface: None,
                    power_preference: wgpu::PowerPreference::HighPerformance,
                    force_fallback_adapter: false,
                    apply_limit_buckets: false,
                })
                .await
                .map_err(|_| HeadlessError::Adapter)?;
            let (device, queue) = adapter
                .request_device(&wgpu::DeviceDescriptor {
                    required_features: wgpu::Features::default(),
                    required_limits: wgpu::Limits::default(),
                    label: None,
                    memory_hints: Default::default(),
                    experimental_features: wgpu::ExperimentalFeatures::default(),
                    trace: Default::default(),
                })
                .await
                .map_err(|_| HeadlessError::Device)?;
            Ok(Self { device, queue })
        })
    }

    /// 创建 `STORAGE | COPY_DST | COPY_SRC` 缓冲区并上传数据
    /// （`queue.write_buffer`；`COPY_SRC` 供读回）。
    pub fn create_storage_buffer(&self, label: &str, data: &[u8]) -> wgpu::Buffer {
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: data.len() as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        self.queue.write_buffer(&buffer, 0, data);
        buffer
    }

    /// 读回缓冲区前 `size` 字节：staging（`MAP_READ | COPY_DST`）+
    /// `copy_buffer_to_buffer` + `map_async(MapMode::Read)` + `device.poll`。
    ///
    /// 调用方须保证 GPU 侧写入已随 `queue.submit` 提交（本方法内部不再提交）。
    pub fn read_back(&self, source: &wgpu::Buffer, size: u64) -> Result<Vec<u8>, ReadbackError> {
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("headless readback staging"),
            size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        encoder.copy_buffer_to_buffer(source, 0, &staging, 0, size);
        self.queue.submit([encoder.finish()]);

        let slice = staging.slice(..);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = tx.send(result);
        });
        // 等待 GPU 排空并把 map 完成回调派发到通道（无限期等待）。
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|_| ReadbackError::Poll)?;
        match rx.recv() {
            Ok(Ok(())) => {
                let view = slice.get_mapped_range().map_err(ReadbackError::Range)?;
                let bytes = view.to_vec();
                drop(view);
                staging.unmap();
                Ok(bytes)
            }
            Ok(Err(e)) => Err(ReadbackError::Async(e)),
            Err(_) => Err(ReadbackError::Channel),
        }
    }
}

/// 冒烟 WGSL：`data[i] = data[i] * 2 + 1`。
const WGSL_COMPUTE_DOUBLE_PLUS_ONE: &str = r#"
@group(0) @binding(0)
var<storage, read_write> data: array<u32>;

@compute @workgroup_size(4)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    data[id.x] = data[id.x] * 2u + 1u;
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    /// 基建冒烟测试：write_buffer 上传 → compute/storage 计算 → map_async
    /// 读回断言。证明 headless 设备、上传、compute 管线、读回全链路可用。
    ///
    /// 无物理 GPU 时打印可见的 skip 提示（环境受限，不静默通过）。
    #[test]
    fn compute_storage_roundtrip_smoke() {
        let ctx = match HeadlessContext::create() {
            Ok(ctx) => ctx,
            Err(e) => {
                eprintln!(
                    "[headless] 跳过 compute 冒烟测试：headless 设备不可用（{e:?}）——环境无物理 GPU，测试视为受限跳过"
                );
                return;
            }
        };

        let input: [u32; 4] = [1, 2, 3, 4];
        let buf = ctx.create_storage_buffer("smoke storage", bytemuck::bytes_of(&input));

        let shader = ctx
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("smoke compute shader"),
                source: wgpu::ShaderSource::Wgsl(WGSL_COMPUTE_DOUBLE_PLUS_ONE.into()),
            });
        let pipeline = ctx
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("smoke pipeline"),
                layout: None,
                module: &shader,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });
        let bind_group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("smoke bind group"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: buf.as_entire_binding(),
            }],
        });

        let mut encoder = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        {
            // wgpu 30 的 ComputePass 为 RAII：块作用域 drop 即自动结束 pass。
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("smoke pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        ctx.queue.submit([encoder.finish()]);

        let bytes = ctx.read_back(&buf, 16).expect("读回必须成功");
        let out: [u32; 4] = *bytemuck::from_bytes(&bytes);
        assert_eq!(out, [3, 5, 7, 9]);
    }
}
