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

pub const WIDTH: u32 = 2560;
pub const HEIGHT: u32 = 1440;
pub const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;
/// 无损 P6 sRGB 变体；不是正式 FLIP 的 PNG 输入。
pub const EXTENSION: &str = "ppm";
/// 8 × 14,745,600 B = 112.5 MiB staging（不含后端内部资源）。
pub const MAX_PENDING_FRAMES: usize = 8;

const SIZE: wgpu::Extent3d = wgpu::Extent3d {
    width: WIDTH,
    height: HEIGHT,
    depth_or_array_layers: 1,
};
const LAYOUT: ReadbackLayout = ReadbackLayout::new(WIDTH, HEIGHT);
const MAP_TIMEOUT: Duration = Duration::from_secs(10);

pub struct CaptureTarget {
    texture: wgpu::Texture,
    view: wgpu::TextureView,
}

impl CaptureTarget {
    pub fn new(device: &wgpu::Device) -> Self {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("fixed sRGB resolve target"),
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

    pub fn view(&self) -> &wgpu::TextureView {
        &self.view
    }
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
pub struct CaptureError {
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

pub fn wait_for(
    device: &wgpu::Device,
    submission: wgpu::SubmissionIndex,
    timeout: Duration,
) -> Result<(), String> {
    device
        .poll(wgpu::PollType::Wait {
            submission_index: Some(submission),
            timeout: Some(timeout),
        })
        .map_err(|error| format!("GPU submission completion: {error}"))?;
    Ok(())
}

#[derive(Default)]
pub struct FrameReadbacks {
    pending: Vec<FrameReadback>,
}

struct FrameReadback {
    output: PathBuf,
    staging: wgpu::Buffer,
    submission: wgpu::SubmissionIndex,
}

impl FrameReadbacks {
    pub fn is_full(&self) -> bool {
        self.pending.len() >= MAX_PENDING_FRAMES
    }

    /// 仅在视觉模式的选中帧调用：本帧 Resolve 已提交，且同队列尚未开始下一帧。
    /// 单独提交一次 copy；不映射、不等待 GPU、不访问文件系统。
    pub fn enqueue(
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
            label: Some("keyframe RGBA8 readback"),
            size: LAYOUT.byte_len() as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("keyframe copy"),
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
    pub fn finish_sync(self, device: &wgpu::Device) -> Result<(), CaptureError> {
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
        let path = parent.join(format!(
            ".isleward-capture-{}-{serial}.tmp",
            std::process::id()
        ));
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
    fn staging_layout_matches_wgpu_pitch_and_budget() {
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
