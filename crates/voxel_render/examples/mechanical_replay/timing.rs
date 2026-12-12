use crate::Result;
use bootstarp_render::OffscreenDevice;
use std::{sync::mpsc, time::Duration};
const CHUNK: u32 = 64;
pub const MARKS: u32 = 7;
pub fn wait(g: &OffscreenDevice, i: wgpu::SubmissionIndex) -> Result<()> {
    g.device.poll(wgpu::PollType::Wait {
        submission_index: Some(i),
        timeout: Some(Duration::from_secs(120)),
    })?;
    Ok(())
}
pub fn read_buffer(
    g: &OffscreenDevice,
    b: &wgpu::Buffer,
    sub: wgpu::SubmissionIndex,
) -> Result<Vec<u8>> {
    let (tx, rx) = mpsc::channel();
    b.slice(..).map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    wait(g, sub)?;
    rx.recv_timeout(Duration::from_secs(20))??;
    let range = b.slice(..).get_mapped_range()?;
    let out = range.to_vec();
    drop(range);
    b.unmap();
    Ok(out)
}
pub struct Clock {
    sets: Vec<wgpu::QuerySet>,
    marker: wgpu::TextureView,
    frames: u32,
    pub period: f64,
}
impl Clock {
    pub fn new(g: &OffscreenDevice, frames: u32) -> Result<Self> {
        let d = &g.device;
        let period = f64::from(g.queue.get_timestamp_period());
        if !period.is_finite() || period <= 0. {
            return Err("invalid device timestamp period".into());
        }
        let sets = (0..frames.div_ceil(CHUNK))
            .map(|i| {
                d.create_query_set(&wgpu::QuerySetDescriptor {
                    label: Some("unique marker slots; defer resolve until producer complete"),
                    ty: wgpu::QueryType::Timestamp,
                    count: (frames - i * CHUNK).min(CHUNK) * MARKS,
                })
            })
            .collect();
        let marker = d
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("executed timestamp marker"),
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
            .create_view(&Default::default());
        Ok(Self {
            sets,
            marker,
            frames,
            period,
        })
    }
    pub fn mark(&self, e: &mut wgpu::CommandEncoder, i: u32, m: u32) {
        let _p = e.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("end of 1x1 clear/store marker"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &self.marker,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(if m % 2 == 1 {
                        wgpu::Color::WHITE
                    } else {
                        wgpu::Color::BLACK
                    }),
                    store: wgpu::StoreOp::Store,
                },
            })],
            timestamp_writes: Some(wgpu::RenderPassTimestampWrites {
                query_set: &self.sets[(i / CHUNK) as usize],
                beginning_of_pass_write_index: None,
                end_of_pass_write_index: Some(i % CHUNK * MARKS + m),
            }),
            ..Default::default()
        });
    }
    /// 主机已等最后一帧真实完成；接着独立提交 resolve，避免 MoltenVK 读取上次 ticks。
    pub fn collect(&self, g: &OffscreenDevice) -> Result<Vec<[u64; 7]>> {
        let mut out = Vec::with_capacity(self.frames as usize);
        let mut prev = 0;
        for (i, s) in self.sets.iter().enumerate() {
            let count = (self.frames - i as u32 * CHUNK).min(CHUNK) * MARKS;
            let size = u64::from(count) * 8;
            let buf = |usage| {
                g.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("timestamp batch"),
                    size,
                    usage,
                    mapped_at_creation: false,
                })
            };
            let a = buf(wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC);
            let b = buf(wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ);
            let mut e = g.device.create_command_encoder(&Default::default());
            e.resolve_query_set(s, 0..count, &a, 0);
            e.copy_buffer_to_buffer(&a, 0, &b, 0, size);
            let sub = g
                .queue
                .submit([e.finish()])
                .ok_or("timestamp batch resolve submission failed")?;
            let bytes = read_buffer(g, &b, sub)?;
            let (lines, tail) = bytes.as_chunks::<56>();
            if !tail.is_empty() {
                return Err("GPU 时间戳读回未按帧对齐".into());
            }
            for line in lines {
                let row: [u64; 7] = std::array::from_fn(|k| {
                    u64::from_le_bytes(line[k * 8..k * 8 + 8].try_into().unwrap())
                });
                if row[0] == 0
                    || row[6] == u64::MAX
                    || row[0] < prev
                    || row.windows(2).any(|v| v[1] < v[0])
                    || row[5] <= row[0]
                {
                    return Err(format!(
                        "无效或未完成的 GPU 时间戳 frame={} ticks={row:?} prev={prev}",
                        out.len()
                    )
                    .into());
                }
                prev = row[6];
                out.push(row);
            }
        }
        if out.len() != self.frames as usize {
            return Err("丢失 GPU 帧".into());
        }
        Ok(out)
    }
}
