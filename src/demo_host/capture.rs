//! GS0.1 的 Resolve 目标、SDR 窗口适配与仅用于视觉模式的关键帧采集。

use std::{
    error::Error,
    ffi::OsStr,
    fmt,
    fs::{self, File, OpenOptions},
    io::{self, BufWriter, Write},
    path::{Path, PathBuf},
    pin::pin,
    sync::{
        atomic::{AtomicU64, Ordering},
        mpsc,
    },
    task::{Context, Poll, Waker},
    time::Duration,
};

pub(super) const WIDTH: u32 = 2560;
pub(super) const HEIGHT: u32 = 1440;
pub(super) const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;
/// 无损 P6 sRGB 变体；不是正式 FLIP 的 PNG 输入。
pub(super) const EXTENSION: &str = "ppm";
/// 8 × 14,745,600 B = 112.5 MiB staging（不含后端内部资源）。
pub(super) const MAX_PENDING_FRAMES: usize = 8;

const SIZE: wgpu::Extent3d = wgpu::Extent3d {
    width: WIDTH,
    height: HEIGHT,
    depth_or_array_layers: 1,
};
const LAYOUT: ReadbackLayout = ReadbackLayout::new(WIDTH, HEIGHT);
const MAP_TIMEOUT: Duration = Duration::from_secs(10);

pub(super) struct CaptureTarget {
    texture: wgpu::Texture,
    view: wgpu::TextureView,
}

impl CaptureTarget {
    pub(super) fn new(device: &wgpu::Device) -> Self {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("GS0.1 fixed sRGB resolve target"),
            size: SIZE,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: Some(wgpu::TextureViewDimension::D2),
        });
        let view = texture.create_view(&Default::default());
        Self { texture, view }
    }

    pub(super) fn view(&self) -> &wgpu::TextureView {
        &self.view
    }
}

const BLIT_WGSL: &str = r#"
@group(0) @binding(0) var source: texture_2d<f32>;
@group(0) @binding(1) var linear_sampler: sampler;

struct VertexOut {
    @builtin(position) position: vec4f,
    @location(0) uv: vec2f,
}

@vertex fn vs_main(@builtin(vertex_index) index: u32) -> VertexOut {
    let uv = vec2f(f32(index & 1u), f32(index >> 1u));
    return VertexOut(vec4f(uv * vec2f(2.0, -2.0) + vec2f(-1.0, 1.0), 0.0, 1.0), uv);
}

@fragment fn fs_srgb_view(input: VertexOut) -> @location(0) vec4f {
    return vec4f(textureSample(source, linear_sampler, input.uv).rgb, 1.0);
}

@fragment fn fs_unorm_view(input: VertexOut) -> @location(0) vec4f {
    let rgb = textureSample(source, linear_sampler, input.uv).rgb;
    let high = 1.055 * pow(rgb, vec3f(1.0 / 2.4)) - vec3f(0.055);
    let encoded = select(12.92 * rgb, high, rgb > vec3f(0.0031308));
    return vec4f(encoded, 1.0);
}
"#;

pub(super) struct SurfaceBlit {
    pipeline: wgpu::RenderPipeline,
    bind: wgpu::BindGroup,
}

impl SurfaceBlit {
    /// 对接 GraphicsContext 的 `SurfaceColorSpace::Auto` SDR 输出。
    pub(super) fn new(
        device: &wgpu::Device,
        target: &CaptureTarget,
        surface_format: wgpu::TextureFormat,
    ) -> Result<Self, String> {
        // Auto 在 FP16 surface 上可能选择线性 scRGB，而不是 sRGB；仅凭格式无法判定。
        if surface_format == wgpu::TextureFormat::Rgba16Float {
            return Err(
                "GS0.1 SDR blit does not assume a transfer function for an Auto FP16 surface"
                    .into(),
            );
        }
        // 源 sRGB view 在过滤前解码；sRGB attachment 写入时编码，其他 SDR view 手动编码。
        let entry_point = if surface_format.has_srgb_suffix() {
            "fs_srgb_view"
        } else {
            "fs_unorm_view"
        };
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("GS0.1 SDR letterbox blit"),
            source: wgpu::ShaderSource::Wgsl(BLIT_WGSL.into()),
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("GS0.1 SDR letterbox blit"),
            layout: None,
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleStrip,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some(entry_point),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: surface_format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            multiview_mask: None,
            cache: None,
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("GS0.1 linear blit sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("GS0.1 fixed blit source"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(target.view()),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&sampler),
                },
            ],
        });
        Ok(Self { pipeline, bind })
    }

    pub(super) fn encode(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        surface_view: &wgpu::TextureView,
        width: u32,
        height: u32,
        timestamp_writes: Option<wgpu::RenderPassTimestampWrites<'_>>,
    ) {
        let Some([x, y, w, h]) = fitted_viewport(width, height) else {
            return;
        };
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("GS0.1 SDR letterbox blit"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: surface_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            occlusion_query_set: None,
            timestamp_writes,
            multiview_mask: None,
        });
        pass.set_viewport(x, y, w, h, 0.0, 1.0);
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind, &[]);
        pass.draw(0..4, 0..1);
    }
}

fn fitted_viewport(width: u32, height: u32) -> Option<[f32; 4]> {
    if width == 0 || height == 0 {
        return None;
    }
    let (width, height) = (f64::from(width), f64::from(height));
    let aspect = f64::from(WIDTH) / f64::from(HEIGHT);
    let w = width.min(height * aspect);
    let h = height.min(width / aspect);
    Some([
        ((width - w) * 0.5) as f32,
        ((height - h) * 0.5) as f32,
        w as f32,
        h as f32,
    ])
}

#[derive(Clone, Copy)]
struct ReadbackLayout {
    width: u32,
    height: u32,
    pitch: u32,
}

impl ReadbackLayout {
    const fn new(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            pitch: (width * 4).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT),
        }
    }

    fn byte_len(self) -> usize {
        self.pitch as usize * self.height as usize
    }
}

#[derive(Debug)]
pub(super) struct CaptureError {
    output: PathBuf,
    stage: &'static str,
    source: Box<dyn Error + Send + Sync>,
}

impl CaptureError {
    fn at(
        output: &Path,
        stage: &'static str,
        source: impl Into<Box<dyn Error + Send + Sync>>,
    ) -> Self {
        Self {
            output: output.to_owned(),
            stage,
            source: source.into(),
        }
    }
}

impl fmt::Display for CaptureError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} ({}): {}",
            self.output.display(),
            self.stage,
            self.source
        )
    }
}

impl Error for CaptureError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        Some(self.source.as_ref())
    }
}

pub(super) struct FrameReadbacks {
    pending: Vec<FrameReadback>,
}

struct FrameReadback {
    output: PathBuf,
    staging: wgpu::Buffer,
    submission: wgpu::SubmissionIndex,
}

impl FrameReadbacks {
    pub(super) fn new() -> Self {
        Self {
            pending: Vec::new(),
        }
    }

    pub(super) fn is_full(&self) -> bool {
        self.pending.len() >= MAX_PENDING_FRAMES
    }

    /// 仅在视觉模式的选中帧调用：本帧 Resolve 已提交，且同队列尚未开始下一帧。
    /// 单独提交一次 copy；不映射、不等待 GPU、不访问文件系统。
    pub(super) fn enqueue(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        target: &CaptureTarget,
        output: PathBuf,
    ) -> Result<(), CaptureError> {
        let enqueue_error = |why: &'static str| CaptureError::at(&output, "enqueue", why);
        if self.is_full() {
            return Err(enqueue_error("too many pending keyframes"));
        }
        if output.extension() != Some(OsStr::new(EXTENSION)) {
            return Err(enqueue_error("capture output must end in .ppm"));
        }
        if self.pending.iter().any(|frame| frame.output == output) {
            return Err(enqueue_error("duplicate keyframe output path"));
        }

        let oom = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let internal = device.push_error_scope(wgpu::ErrorFilter::Internal);
        let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("GS0.1 keyframe RGBA8 readback"),
            size: LAYOUT.byte_len() as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("GS0.1 keyframe copy"),
        });
        encoder.copy_texture_to_buffer(
            target.texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(LAYOUT.pitch),
                    rows_per_image: Some(HEIGHT),
                },
            },
            SIZE,
        );
        let submission = queue.submit([encoder.finish()]);
        // Native wgpu-core 的 error scope 立即就绪。这里不调用 Device::poll 或等 fence。
        let mut cx = Context::from_waker(Waker::noop());
        for status in [
            pin!(validation.pop()).poll(&mut cx),
            pin!(internal.pop()).poll(&mut cx),
            pin!(oom.pop()).poll(&mut cx),
        ] {
            match status {
                Poll::Ready(None) => {}
                Poll::Ready(Some(error)) => {
                    return Err(CaptureError::at(&output, "GPU copy", error));
                }
                Poll::Pending => {
                    return Err(enqueue_error("native GPU error scope did not resolve"));
                }
            }
        }
        let submission = submission.ok_or_else(|| enqueue_error("GPU copy was not submitted"))?;
        self.pending.push(FrameReadback {
            output,
            staging,
            submission,
        });
        Ok(())
    }

    /// 同步阻塞，只在一批视觉回放采样结束后调用。首错停止，已成功发布的帧保留。
    pub(super) fn finish_sync(self, device: &wgpu::Device) -> Result<(), CaptureError> {
        for frame in self.pending {
            frame.write_sync(device)?;
        }
        Ok(())
    }
}

impl FrameReadback {
    fn write_sync(self, device: &wgpu::Device) -> Result<(), CaptureError> {
        let Self {
            output,
            staging,
            submission,
        } = self;
        let slice = staging.slice(..);
        let (tx, rx) = mpsc::sync_channel(1);
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = tx.try_send(result);
        });
        device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(submission),
                timeout: Some(MAP_TIMEOUT),
            })
            .map_err(|e| CaptureError::at(&output, "wait for GPU copy", e))?;
        // Native Wait 会执行本次提交的 map 回调；没有回调即错误，不再另开无界等待。
        rx.try_recv()
            .map_err(|e| CaptureError::at(&output, "receive GPU map result", e))?
            .map_err(|e| CaptureError::at(&output, "map GPU staging buffer", e))?;
        let pixels = slice
            .get_mapped_range()
            .map_err(|e| CaptureError::at(&output, "read mapped GPU bytes", e))?;
        let written = write_new(&output, |writer| write_ppm(writer, LAYOUT, &pixels))
            .map_err(|e| CaptureError::at(&output, "write new P6 frame", e));
        drop(pixels);
        staging.unmap();
        written
    }
}

fn write_ppm(writer: &mut impl Write, layout: ReadbackLayout, pixels: &[u8]) -> io::Result<()> {
    if pixels.len() != layout.byte_len() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "unexpected mapped RGBA8 size",
        ));
    }
    write!(
        writer,
        "P6\n# RGB8 sRGB (before OS color management)\n{} {}\n255\n",
        layout.width, layout.height
    )?;
    let width = layout.width as usize;
    let mut rgb_row = vec![0; width * 3];
    for src in pixels.chunks_exact(layout.pitch as usize) {
        let (rgba, _) = src[..width * 4].as_chunks::<4>();
        let (rgb, _) = rgb_row.as_chunks_mut::<3>();
        for (&[r, g, b, _], dst) in rgba.iter().zip(rgb) {
            *dst = [r, g, b];
        }
        writer.write_all(&rgb_row)?;
    }
    Ok(())
}

struct TempOutput(PathBuf);

impl Drop for TempOutput {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

fn temp_output(parent: &Path) -> io::Result<(TempOutput, File)> {
    static NEXT_TEMP: AtomicU64 = AtomicU64::new(0);
    for _ in 0..32 {
        let serial = NEXT_TEMP.fetch_add(1, Ordering::Relaxed);
        let path = parent.join(format!(".gs01-capture-{}-{serial}.tmp", std::process::id()));
        match OpenOptions::new().write(true).create_new(true).open(&path) {
            Ok(file) => return Ok((TempOutput(path), file)),
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(error) => return Err(error),
        }
    }
    Err(io::Error::new(
        io::ErrorKind::AlreadyExists,
        "no unused temporary capture path",
    ))
}

fn write_new(
    path: &Path,
    write: impl FnOnce(&mut BufWriter<File>) -> io::Result<()>,
) -> io::Result<()> {
    let (temp, file) = temp_output(path.parent().unwrap_or_else(|| Path::new(".")))?;
    let mut writer = BufWriter::with_capacity(64 * 1024, file);
    write(&mut writer)?;
    writer.flush()?;
    writer.get_ref().sync_all()?;
    drop(writer);
    // 同目录 hard_link 只发布完整文件，也不会覆盖并发创建的目的地；不支持则报错。
    fs::hard_link(&temp.0, path)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gs01_staging_layout_matches_wgpu_pitch_and_budget() {
        assert_eq!(LAYOUT.pitch, 10_240);
        assert_eq!(LAYOUT.byte_len(), 14_745_600);
        assert_eq!(ReadbackLayout::new(65, 2).pitch, 512);
        assert_eq!(MAX_PENDING_FRAMES * LAYOUT.byte_len(), 117_964_800);
    }

    #[test]
    fn ppm_preserves_top_down_srgb_bytes_and_ignores_alpha_and_row_padding() {
        let layout = ReadbackLayout::new(2, 2);
        let mut pixels = vec![0xD4; layout.byte_len()];
        pixels[..8].copy_from_slice(&[10, 32, 128, 99, 33, 34, 35, 71]);
        let row2 = layout.pitch as usize;
        pixels[row2..row2 + 8].copy_from_slice(&[25, 124, 255, 4, 121, 7, 69, 255]);
        let mut out = Vec::new();
        write_ppm(&mut out, layout, &pixels).unwrap();
        let header = b"P6\n# RGB8 sRGB (before OS color management)\n2 2\n255\n";
        assert_eq!(&out[..header.len()], header);
        assert_eq!(
            &out[header.len()..],
            &[10, 32, 128, 33, 34, 35, 25, 124, 255, 121, 7, 69]
        );
    }

    #[test]
    fn ppm_rejects_truncated_mapping_before_writing() {
        let layout = ReadbackLayout::new(2, 2);
        let mut out = Vec::new();
        let err = write_ppm(&mut out, layout, &[0; 8]).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert!(out.is_empty());
    }

    #[test]
    fn viewport_centers_without_stretching_in_both_axes() {
        assert_eq!(fitted_viewport(1280, 720), Some([0.0, 0.0, 1280.0, 720.0]));
        assert_eq!(fitted_viewport(1280, 800), Some([0.0, 40.0, 1280.0, 720.0]));
        assert_eq!(
            fitted_viewport(1920, 900),
            Some([160.0, 0.0, 1600.0, 900.0])
        );
        assert_eq!(fitted_viewport(0, 800), None);
        assert_eq!(fitted_viewport(1280, 0), None);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn blit_shader_validates_without_a_gpu() {
        use wgpu::naga;

        let shader = naga::front::wgsl::parse_str(BLIT_WGSL)
            .unwrap_or_else(|error| panic!("{}", error.emit_to_string(BLIT_WGSL)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        )
        .validate(&shader)
        .unwrap();
        let entries: Vec<_> = shader
            .entry_points
            .iter()
            .map(|entry| entry.name.as_str())
            .collect();
        assert_eq!(entries, ["vs_main", "fs_srgb_view", "fs_unorm_view"]);
    }

    #[test]
    fn publication_preserves_existing_frames_and_drops_partial_temporary_files() {
        struct TestDir(PathBuf);
        impl Drop for TestDir {
            fn drop(&mut self) {
                let _ = fs::remove_dir_all(&self.0);
            }
        }
        let path =
            std::env::temp_dir().join(format!("isleward-capture-test-{}", std::process::id()));
        fs::create_dir(&path).unwrap();
        let dir = TestDir(path);
        let saved = dir.0.join("saved.ppm");
        let failed = dir.0.join("failed.ppm");
        let raced = dir.0.join("raced.ppm");

        write_new(&saved, |writer| writer.write_all(b"original")).unwrap();
        let err = write_new(&saved, |writer| writer.write_all(b"replacement")).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::AlreadyExists);
        assert_eq!(fs::read(&saved).unwrap(), b"original");

        let err = write_new(&failed, |writer| {
            writer.write_all(b"partial")?;
            Err(io::Error::other("injected raster write failure"))
        })
        .unwrap_err();
        assert_eq!(err.to_string(), "injected raster write failure");
        assert!(!failed.exists());

        let err = write_new(&raced, |writer| {
            writer.write_all(b"capture")?;
            fs::write(&raced, b"other publisher")
        })
        .unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::AlreadyExists);
        assert_eq!(fs::read(&raced).unwrap(), b"other publisher");
        assert_eq!(fs::read_dir(&dir.0).unwrap().count(), 2);
    }
}
