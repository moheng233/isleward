use super::{BootError, GameResult};
use std::{sync::mpsc, time::Duration};
use voxel_render::gpu::GBuffer;

pub(super) struct PassTimes {
    queries: wgpu::QuerySet,
    resolved: wgpu::Buffer,
    readback: Readback,
    period_ns: f64,
}

#[derive(Clone, Copy)]
pub(super) struct PassSample {
    pub ticks: [u64; 4],
    pub ms: [f64; 2],
}

impl PassSample {
    fn decode(ticks: [u64; 4], period_ns: f64) -> Result<Self, BootError> {
        // No abs/wrapping subtraction, zero/unavailable timestamp, or synthetic CPU fallback.
        // Cross-pass counter ordering is not needed; each pair must be from one real pass.
        if !period_ns.is_finite()
            || period_ns <= 0.0
            || ticks.contains(&0)
            || ticks.contains(&u64::MAX)
            || ticks[1] < ticks[0]
            || ticks[3] < ticks[2]
        {
            return Err(BootError::Generic(format!(
                "invalid GPU pass timestamps: ticks={ticks:?}, period_ns={period_ns}"
            )));
        }
        let ms = [
            (ticks[1] - ticks[0]) as f64 * period_ns * 1e-6,
            (ticks[3] - ticks[2]) as f64 * period_ns * 1e-6,
        ];
        Ok(Self { ticks, ms })
    }
}

impl PassTimes {
    pub(super) fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Option<Self> {
        if !device.features().contains(wgpu::Features::TIMESTAMP_QUERY) {
            return None;
        }
        Some(Self {
            queries: device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("D1 benchmark timestamp queries"),
                ty: wgpu::QueryType::Timestamp,
                count: 4,
            }),
            resolved: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("D1 benchmark timestamp resolve"),
                size: 32,
                usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }),
            readback: Readback::new(device, 32, "D1 benchmark timestamp readback"),
            period_ns: f64::from(queue.get_timestamp_period()),
        })
    }

    pub(super) fn writes(&self, start: u32) -> wgpu::RenderPassTimestampWrites<'_> {
        wgpu::RenderPassTimestampWrites {
            query_set: &self.queries,
            beginning_of_pass_write_index: Some(start),
            end_of_pass_write_index: Some(start + 1),
        }
    }

    /// Only call after the submission producing all four queries **completed**.
    /// A later encoder alone need not have observed MoltenVK's end-of-encoder counters.
    /// This extra submit/wait is instrumentation, never part of the throughput path.
    pub(super) fn collect_after_completion(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        remaining: Duration,
    ) -> Result<PassSample, BootError> {
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("read completed GPU pass timestamps"),
        });
        encoder.resolve_query_set(&self.queries, 0..4, &self.resolved, 0);
        encoder.copy_buffer_to_buffer(&self.resolved, 0, &self.readback.buffer, 0, Some(32));
        let submission = queue
            .submit([encoder.finish()])
            .ok_or_else(|| BootError::Generic("GPU timestamp readback submission failed".into()))?;
        let mapping = self.readback.map();
        wait(device, submission, remaining)?;
        let ticks = self.readback.read(mapping, |bytes| {
            std::array::from_fn(|i| {
                u64::from_ne_bytes(bytes[8 * i..8 * (i + 1)].try_into().unwrap())
            })
        })?;
        PassSample::decode(ticks, self.period_ns)
    }

    pub(super) fn period_ns(&self) -> f64 {
        self.period_ns
    }
}

pub(super) struct Pixel(Readback);

impl Pixel {
    pub(super) fn new(device: &wgpu::Device) -> Self {
        Self(Readback::new(
            device,
            4,
            "D1 benchmark G-buffer material readback",
        ))
    }

    pub(super) fn encode_readback(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        target: &GBuffer,
        [x, y]: [u32; 2],
    ) {
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: target.color_textures()[0],
                mip_level: 0,
                origin: wgpu::Origin3d { x, y, z: 0 },
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &self.0.buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: None,
                    rows_per_image: None,
                },
            },
            wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
        );
    }

    pub(super) fn map(&self) -> MapResult {
        self.0.map()
    }

    pub(super) fn material(&self, result: MapResult) -> Result<u8, BootError> {
        self.0.read(result, |bytes| bytes[3])
    }
}

type MapResult = mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>;

struct Readback {
    buffer: wgpu::Buffer,
}

impl Readback {
    fn new(device: &wgpu::Device, size: u64, label: &'static str) -> Self {
        Self {
            buffer: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
        }
    }

    fn map(&self) -> MapResult {
        let (tx, rx) = mpsc::channel();
        self.buffer
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                let _ = tx.send(result);
            });
        rx
    }

    fn read<T>(&self, result: MapResult, decode: impl FnOnce(&[u8]) -> T) -> Result<T, BootError> {
        result
            .try_recv()
            .map_err(|error| {
                BootError::Generic(format!("GPU readback callback not delivered: {error}"))
            })?
            .map_err(|error| BootError::Generic(format!("GPU readback mapping failed: {error}")))?;
        let bytes =
            self.buffer.slice(..).get_mapped_range().map_err(|error| {
                BootError::Generic(format!("GPU readback range failed: {error}"))
            })?;
        let value = decode(&bytes);
        drop(bytes);
        self.buffer.unmap();
        Ok(value)
    }
}

pub(super) fn wait(
    device: &wgpu::Device,
    submission_index: wgpu::SubmissionIndex,
    remaining: Duration,
) -> GameResult {
    if remaining.is_zero() {
        return Err(BootError::Generic(
            "GPU benchmark timeout before completion poll".into(),
        ));
    }
    device
        .poll(wgpu::PollType::Wait {
            submission_index: Some(submission_index),
            timeout: Some(remaining),
        })
        .map_err(|error| {
            BootError::Generic(format!("GPU benchmark completion poll failed: {error}"))
        })?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pass_deltas_keep_clock_units_and_reject_unavailable_or_reversed_ticks() {
        let sample = PassSample::decode([100, 2100, 2200, 7200], 2.0).unwrap();
        assert_eq!(sample.ticks, [100, 2100, 2200, 7200]);
        assert_eq!(sample.ms, [0.004, 0.01]);
        assert!(PassSample::decode([3, 2, 3, 4], 1.).is_err());
        assert!(PassSample::decode([1, 2, 4, 3], 1.).is_err());
        assert!(PassSample::decode([1, 2, 3, 0], 1.).is_err());
        assert!(PassSample::decode([1, 2, 3, u64::MAX], 1.).is_err());
        assert!(PassSample::decode([1, 2, 3, 4], f64::NAN).is_err());
    }
}
