//! Headless GPU 设备基建（`cfg(test)` 或 `test-support` feature）。
//!
//! 复用产品的无 surface 设备入口。`BOOTSTARP_GPU_BACKEND=vulkan` 时，
//! 测试与窗口使用相同的严格后端检查，不会为了通过回归而回退到 Metal。
//!
//! buffer 上传一律走 `queue.write_buffer`（不用 `create_buffer_init`，为 C3
//! 的 `STORAGE + COPY_DST` 用途铺垫）；读回走 staging buffer
//! （`COPY_DST | MAP_READ`）+ `copy_*_to_buffer` + `map_async`
//! （[`HeadlessContext::read_back`] 读 buffer，[`HeadlessContext::read_back_texture`]
//! 读纹理，如 GBuffer 附件逐像素断言）。
//!
//! **无物理 GPU 降级**：`create()` 返回 `Err` 时调用方测试打印 skip 原因并
//! `return`（环境受限，**不静默通过**、不 panic 整个测试套件）。

use bootstarp_render::{BootError, GraphicsOptions, OffscreenDevice};
use std::sync::mpsc;

#[derive(Debug)]
pub struct SubmitRejected(Box<str>);

impl std::fmt::Display for SubmitRejected {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: native wgpu submission was not accepted", self.0)
    }
}

impl std::error::Error for SubmitRejected {}

/// Native paths require a real receipt before waiting, publishing or reclaiming.
/// The WebGPU backend cannot provide these receipts.
fn submit_native(
    queue: &wgpu::Queue,
    commands: impl IntoIterator<Item = wgpu::CommandBuffer>,
    operation: &str,
) -> Result<wgpu::SubmissionIndex, SubmitRejected> {
    queue
        .submit(commands)
        .ok_or_else(|| SubmitRejected(operation.into()))
}

/// 读回错误。
///
/// 手动实现 `Debug`（而非 derive），使 `Async`/`Range` 字段在 dead code
/// 分析中被视为已读取，同时保留底层 wgpu 错误的上下文。
pub enum ReadbackError {
    /// 读回 copy 未获提交票据。
    Submit(SubmitRejected),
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
            ReadbackError::Submit(e) => f.debug_tuple("Submit").field(e).finish(),
            ReadbackError::Async(e) => f.debug_tuple("Async").field(e).finish(),
            ReadbackError::Range(e) => f.debug_tuple("Range").field(e).finish(),
            ReadbackError::Poll => f.write_str("Poll"),
            ReadbackError::Channel => f.write_str("Channel"),
        }
    }
}

/// Headless 设备上下文：只有 device + queue，无 surface。
pub struct HeadlessContext {
    pub info: wgpu::AdapterInfo,
    /// wgpu 设备。
    pub device: wgpu::Device,
    /// 命令队列（上传/提交用）。
    pub queue: wgpu::Queue,
}

impl HeadlessContext {
    /// 传回具体的设备或 feature 错误；要求真实 GPU 的验收用例不得跳过。
    pub fn create() -> Result<Self, BootError> {
        let gpu = pollster::block_on(OffscreenDevice::new(GraphicsOptions::default()))?;
        Ok(Self {
            info: gpu.adapter_info,
            device: gpu.device,
            queue: gpu.queue,
        })
    }

    #[track_caller]
    pub fn submit(
        &self,
        commands: impl IntoIterator<Item = wgpu::CommandBuffer>,
    ) -> wgpu::SubmissionIndex {
        submit_native(&self.queue, commands, "headless test").unwrap()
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
    /// 调用方须先提交源缓冲区的 GPU 写入；本方法只提交 copy 到 staging。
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
        let index = submit_native(&self.queue, [encoder.finish()], "headless buffer readback")
            .map_err(ReadbackError::Submit)?;

        let slice = staging.slice(..);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = tx.send(result);
        });
        // 等待本次 copy 并派发 map 完成回调。
        self.device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(index),
                timeout: None,
            })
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

    /// 从纹理读回原始像素（staging `MAP_READ | COPY_DST` +
    /// `copy_texture_to_buffer` + `map_async(MapMode::Read)` + `device.poll`）。
    ///
    /// - `size`：读回区域（本实现按单层处理，`depth_or_array_layers` 取 1）。
    /// - `bytes_per_pixel`：单像素字节数（Rgba8Unorm=4、Rgba16Float=8、
    ///   Depth32Float=4）。`bytes_per_row` 按 `wgpu::COPY_BYTES_PER_ROW_ALIGNMENT`
    ///   （256）向上对齐；返回值为逐行去 padding 的紧密字节（每行
    ///   `width * bytes_per_pixel` 字节），供逐像素断言。
    /// - 深度纹理（Depth32Float）同路径读回：`aspect: All` 已覆盖无
    ///   stencil 平面（本工作区深度格式均无 stencil）。
    ///
    /// 调用方须保证对 `texture` 的渲染/写入已随 `queue.submit` 提交；本方法
    /// 内部仅提交 copy 到 staging 的编码器。
    pub fn read_back_texture(
        &self,
        texture: &wgpu::Texture,
        size: wgpu::Extent3d,
        bytes_per_pixel: u64,
    ) -> Result<Vec<u8>, ReadbackError> {
        let bytes_per_row = size.width as u64 * bytes_per_pixel;
        // `bytes_per_row` 必须为 `COPY_BYTES_PER_ROW_ALIGNMENT`（256）的倍数：
        // 向上对齐（wgpu 30 的 `TexelCopyBufferLayout.bytes_per_row` 是
        // `Option<u32>`；纹理宽度受 GPU 限制，乘积远小于 u32::MAX，`as u32` 安全）。
        let align = u64::from(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let padded_bytes_per_row = bytes_per_row.div_ceil(align) * align;
        let buffer_size = padded_bytes_per_row * u64::from(size.height);

        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("headless readback texture staging"),
            size: buffer_size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bytes_per_row as u32),
                    rows_per_image: None,
                },
            },
            size,
        );
        let index = submit_native(&self.queue, [encoder.finish()], "headless texture readback")
            .map_err(ReadbackError::Submit)?;

        let slice = staging.slice(..);
        let (tx, rx) = mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = tx.send(result);
        });
        // 等待本次 copy 并派发 map 完成回调。
        self.device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(index),
                timeout: None,
            })
            .map_err(|_| ReadbackError::Poll)?;
        match rx.recv() {
            Ok(Ok(())) => {
                let view = slice.get_mapped_range().map_err(ReadbackError::Range)?;
                let mut bytes = Vec::with_capacity((bytes_per_row * size.height as u64) as usize);
                for row in 0..size.height {
                    let start = (row as u64 * padded_bytes_per_row) as usize;
                    bytes.extend_from_slice(&view[start..start + bytes_per_row as usize]);
                }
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
#[cfg(test)]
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
        ctx.submit([encoder.finish()]);

        let bytes = ctx.read_back(&buf, 16).expect("读回必须成功");
        let out: [u32; 4] = *bytemuck::from_bytes(&bytes);
        assert_eq!(out, [3, 5, 7, 9]);
    }

    #[test]
    fn native_submission_rejection_never_returns_previous_receipt() {
        let ctx = HeadlessContext::create().expect("required native GPU for submission rejection");
        ctx.submit([]);
        let src = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("intentionally mapped copy source"),
            size: 4,
            usage: wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: true,
        });
        let dst = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("rejected copy destination"),
            size: 4,
            usage: wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let mut enc = ctx.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(&src, 0, &dst, 0, Some(4));
        let submitted = submit_native(&ctx.queue, [enc.finish()], "mapped copy rejection");
        let error = pollster::block_on(scope.pop());
        assert!(
            matches!(&error, Some(wgpu::Error::Validation { .. })),
            "{error:?}"
        );
        assert!(
            submitted.is_err(),
            "a rejected copy cannot produce a ticket"
        );
        src.unmap();
    }
}
