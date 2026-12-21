use super::{Result, wait};
use bootstarp_render::{GraphicsOptions, OffscreenDevice, profile};

pub const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;

pub struct Harness {
    pub gpu: OffscreenDevice,
    texture: wgpu::Texture,
    pub(super) output: wgpu::TextureView,
}

impl Harness {
    pub fn new(width: u32, height: u32, gpu_timing: bool, readback: bool) -> Result<Self> {
        profile::start();
        let mut graphics = GraphicsOptions::default();
        if gpu_timing {
            graphics = graphics.with_optional_timestamp_queries();
        }
        let gpu = OffscreenDevice::new_blocking(graphics)?;
        if width.min(height) == 0
            || width.max(height) > gpu.device.limits().max_texture_dimension_2d
        {
            return Err("分辨率超出设备纹理范围".into());
        }
        let mut usage = wgpu::TextureUsages::RENDER_ATTACHMENT;
        if readback {
            usage |= wgpu::TextureUsages::COPY_SRC;
        }
        let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Benchmark offscreen"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: FORMAT,
            usage,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let output = texture.create_view(&Default::default());
        Ok(Self {
            gpu,
            texture,
            output,
        })
    }

    pub fn pixels(&self) -> Result<Vec<u8>> {
        if !self.texture.usage().contains(wgpu::TextureUsages::COPY_SRC) {
            return Err("benchmark target does not support readback".into());
        }
        let (d, q) = (&self.gpu.device, &self.gpu.queue);
        let row = self.texture.width() * 4;
        let padded = row.next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let size = u64::from(padded) * u64::from(self.texture.height());
        if size > d.limits().max_buffer_size {
            return Err("pixel readback exceeds device limit".into());
        }
        let buffer = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Benchmark pixel check"),
            size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = d.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            self.texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded),
                    rows_per_image: None,
                },
            },
            self.texture.size(),
        );
        let id = q
            .submit([encoder.finish()])
            .ok_or("benchmark readback submission failed")?;
        let (tx, rx) = std::sync::mpsc::channel();
        buffer.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        wait(d, id)?;
        rx.recv_timeout(std::time::Duration::from_secs(5))??;
        let data = buffer.slice(..).get_mapped_range()?;
        Ok(data
            .chunks_exact(padded as usize)
            .flat_map(|line| line[..row as usize].iter().copied())
            .collect())
    }
}
