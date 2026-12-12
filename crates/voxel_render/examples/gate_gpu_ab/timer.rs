//! 与产品 strict Vulkan 相同的硬件、features/limits/内存策略，仅追加 encoder timestamp。
//! 显式请求特性是因为产品 OffscreenDevice 只会请求 pass timestamp，不能借用 adapter。
use std::{sync::mpsc, time::Duration};

use super::Result;
use bootstarp_render::OffscreenDevice;

const TIMEOUT: Duration = Duration::from_secs(30);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Bracket {
    // 后两种仅用于复现被否决的标度探针；默认永远是 MarkerEnd。
    MarkerEnd,
    MarkerBegin,
    Encoder,
}

impl Bracket {
    pub fn name(self) -> &'static str {
        match self {
            Self::MarkerEnd => "preceding_clear_marker_end_to_following_clear_marker_end",
            Self::MarkerBegin => "preceding_clear_marker_end_to_following_clear_marker_begin",
            Self::Encoder => "encoder_timestamps_around_original_pass",
        }
    }
}

pub async fn device() -> Result<OffscreenDevice> {
    if !wgpu::Instance::enabled_backend_features().contains(wgpu::Backends::VULKAN) {
        return Err("wgpu built without Vulkan".into());
    }
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.backends = wgpu::Backends::VULKAN;
    let instance = wgpu::Instance::new(desc);
    let adapters = instance.enumerate_adapters(wgpu::Backends::VULKAN).await;
    let candidates: Vec<_> = adapters.iter().map(|a| a.get_info()).collect();
    let adapter = adapters
        .into_iter()
        .find(|a| {
            let i = a.get_info();
            i.backend == wgpu::Backend::Vulkan
                && i.vendor == 0x106b
                && i.name == "Apple M4"
                && i.driver == "MoltenVK"
                && matches!(
                    i.device_type,
                    wgpu::DeviceType::IntegratedGpu | wgpu::DeviceType::DiscreteGpu
                )
        })
        .ok_or_else(|| {
            format!("no physical Apple M4 Vulkan adapter; no fallback: {candidates:?}")
        })?;
    let adapter_info = adapter.get_info();
    let base = wgpu::Features::POLYGON_MODE_LINE | wgpu::Features::TIMESTAMP_QUERY;
    let supported = adapter.features();
    if !supported.contains(base) {
        return Err(format!(
            "missing required {:?} on {adapter_info:?}",
            base - supported
        )
        .into());
    }
    let features = base | (supported & wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS);
    let (device, queue) = adapter
        .request_device(&wgpu::DeviceDescriptor {
            required_features: features,
            required_limits: wgpu::Limits::default(),
            ..Default::default()
        })
        .await?;
    println!(
        "device adapter={adapter_info:?} features={:?} limits=wgpu_default",
        device.features()
    );
    Ok(OffscreenDevice {
        adapter_info,
        device,
        queue,
    })
}

pub fn wait(gpu: &OffscreenDevice, sub: wgpu::SubmissionIndex) -> Result<()> {
    gpu.device.poll(wgpu::PollType::Wait {
        submission_index: Some(sub),
        timeout: Some(TIMEOUT),
    })?;
    Ok(())
}

pub struct GpuTimer {
    pub period_ns: f64,
    bracket: Bracket,
    queries: wgpu::QuerySet,
    resolved: wgpu::Buffer,
    mapped: wgpu::Buffer,
    // 只用于 marker；两条场景路径仍按 1152×768 原生附件绘制。
    marker: Option<wgpu::TextureView>,
}

impl GpuTimer {
    pub fn new(gpu: &OffscreenDevice, bracket: Bracket) -> Result<Self> {
        let period_ns = f64::from(gpu.queue.get_timestamp_period());
        if !period_ns.is_finite() || period_ns <= 0. {
            return Err(format!("bad timestamp period: {period_ns}").into());
        }
        let d = &gpu.device;
        if bracket == Bracket::Encoder
            && !d
                .features()
                .contains(wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS)
        {
            return Err("adapter does not support encoder timestamp probe".into());
        }
        let queries = d.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("gate draw and empty brackets"),
            ty: wgpu::QueryType::Timestamp,
            count: 4,
        });
        let buffer = |label, usage| {
            d.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: 32,
                usage,
                mapped_at_creation: false,
            })
        };
        use wgpu::BufferUsages as B;
        let marker = (bracket != Bracket::Encoder).then(|| {
            d.create_texture(&wgpu::TextureDescriptor {
                label: Some("1px timestamp marker, never a scene target"),
                size: wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
                texture_binding_view_dimension: None,
            })
            .create_view(&Default::default())
        });
        Ok(Self {
            period_ns,
            bracket,
            queries,
            resolved: buffer("gate timestamp resolve", B::QUERY_RESOLVE | B::COPY_SRC),
            mapped: buffer("gate timestamp readback", B::COPY_DST | B::MAP_READ),
            marker,
        })
    }
    pub fn start(&self, enc: &mut wgpu::CommandEncoder, index: u32) {
        self.mark(enc, index, true);
    }
    pub fn end(&self, enc: &mut wgpu::CommandEncoder, index: u32) {
        self.mark(enc, index, false);
    }
    fn mark(&self, enc: &mut wgpu::CommandEncoder, index: u32, opening: bool) {
        if let Some(view) = &self.marker {
            // Clear + Store 是实际 GPU 工作，两端同构。正式口径前 end→后 end，含后
            // marker，不冒充纯 pass；后 begin 只用于复现驱动上的失败探针。
            let use_begin = !opening && self.bracket == Bracket::MarkerBegin;
            let _pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("gate executed timestamp marker"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(if opening {
                            wgpu::Color::BLACK
                        } else {
                            wgpu::Color::WHITE
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: Some(wgpu::RenderPassTimestampWrites {
                    query_set: &self.queries,
                    beginning_of_pass_write_index: use_begin.then_some(index),
                    end_of_pass_write_index: (!use_begin).then_some(index),
                }),
                occlusion_query_set: None,
                multiview_mask: None,
            });
        } else {
            enc.write_timestamp(&self.queries, index);
        }
    }
    pub fn read_after_producer(
        &self,
        gpu: &OffscreenDevice,
        producer: wgpu::SubmissionIndex,
    ) -> Result<[u64; 4]> {
        // MoltenVK：仅仅分成两个 encoder/submit 不够；先等待生产者真完成。
        wait(gpu, producer)?;
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        enc.resolve_query_set(&self.queries, 0..4, &self.resolved, 0);
        enc.copy_buffer_to_buffer(&self.resolved, 0, &self.mapped, 0, Some(32));
        let sub = gpu
            .queue
            .submit([enc.finish()])
            .ok_or("timestamp resolve submission failed")?;
        let (tx, rx) = mpsc::channel();
        self.mapped
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |r| {
                let _ = tx.send(r);
            });
        wait(gpu, sub)?;
        rx.recv_timeout(TIMEOUT)??;
        let map = self.mapped.slice(..).get_mapped_range()?;
        let ticks =
            std::array::from_fn(|i| u64::from_ne_bytes(map[8 * i..8 * i + 8].try_into().unwrap()));
        drop(map);
        self.mapped.unmap();
        Ok(ticks)
    }
}

pub fn validate(t: [u64; 4], previous: Option<[u64; 4]>) -> Result<()> {
    if t.contains(&0)
        || t.contains(&u64::MAX)
        || t[1] <= t[0]
        || t[2] < t[1]
        || t[3] < t[2]
        || previous.is_some_and(|p| t[0] <= p[3])
    {
        return Err(
            format!("invalid, unordered or stale GPU ticks: {t:?}; previous={previous:?}").into(),
        );
    }
    Ok(())
}
