//! Exact little-endian GPU audit readback. No copy is in a timed interval.
use super::{B, Error, Frame, Result};

#[derive(Debug, PartialEq, Eq)]
pub struct DrawList {
    pub header: [u32; 16],
    pub entries: Vec<[u32; 2]>,
}

#[derive(Debug, PartialEq, Eq)]
pub struct FrameImage {
    pub width: u32,
    pub height: u32,
    pub vis: Vec<u32>,
    /// Exact IEEE D32 bits (including screen clear).
    pub depth: Vec<u32>,
    pub resolved: Vec<u32>,
    /// Integer XYZ in entity-local voxel coordinates; W = raw + path << 16.
    pub source: Option<Vec<[i32; 4]>>,
}

fn mapped<T>(
    dev: &wgpu::Device,
    b: &wgpu::Buffer,
    index: wgpu::SubmissionIndex,
    f: impl FnOnce(&[u8]) -> T,
) -> Result<T> {
    let (tx, rx) = std::sync::mpsc::sync_channel(1);
    let r = b.slice(..);
    r.map_async(wgpu::MapMode::Read, move |s| {
        let _ = tx.send(s);
    });
    dev.poll(wgpu::PollType::Wait {
        submission_index: Some(index),
        timeout: None,
    })
    .map_err(|e| Error::new(e.to_string()))?;
    rx.recv()
        .map_err(|e| Error::new(e.to_string()))?
        .map_err(|e| Error::new(e.to_string()))?;
    let v = r
        .get_mapped_range()
        .map_err(|e| Error::new(e.to_string()))?;
    let out = f(&v);
    drop(v);
    b.unmap();
    Ok(out)
}

fn words(bytes: &[u8]) -> impl Iterator<Item = u32> + '_ {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| u32::from_le_bytes(*b))
}

pub(super) fn read_buffer(
    dev: &wgpu::Device,
    q: &wgpu::Queue,
    from: &wgpu::Buffer,
    size: u64,
) -> Result<Vec<u32>> {
    let b = super::buffer(
        dev,
        "E2 copied debug words",
        size,
        B::COPY_DST | B::MAP_READ,
    );
    let mut e = dev.create_command_encoder(&Default::default());
    e.copy_buffer_to_buffer(from, 0, &b, 0, size);
    let index = crate::gpu::submit_native(q, [e.finish()], "E2 debug word readback")?;
    mapped(dev, &b, index, |v| words(v).collect())
}

pub(super) fn validate_header(frame: &Frame<'_>, raw: &[u32]) -> Result<[u32; 16]> {
    let header: [u32; 16] = raw[..16].try_into().unwrap();
    if header[8] != 0
        || header[9] > frame.cap
        || header[1].checked_add(header[5]) != Some(header[9])
        || header[0] != frame.nvert
        || header[4] != frame.nvert
        || [header[2], header[3], header[6], header[7]] != [0; 4]
    {
        return Err(Error::new(format!(
            "invalid frame prefix/capacity: cap={} header={header:?}",
            frame.cap
        )));
    }
    Ok(header)
}

pub(super) fn list(frame: &Frame<'_>, q: &wgpu::Queue) -> Result<DrawList> {
    let raw = read_buffer(&frame.r.device, q, &frame.list, frame.list.size())?;
    let header = validate_header(frame, &raw)?;
    let entries = raw[16..16 + 2 * header[9] as usize]
        .as_chunks::<2>()
        .0
        .to_vec();
    Ok(DrawList { header, entries })
}

pub(super) fn image(frame: &Frame<'_>, q: &wgpu::Queue) -> Result<FrameImage> {
    let d = &frame.r.device;
    let (width, height) = (frame.camera.width, frame.camera.height);
    let extent = wgpu::Extent3d {
        width,
        height,
        depth_or_array_layers: 1,
    };
    let pitch = (width * 4).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
    let pitch_xyz = (width * 16).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
    let page = u64::from(pitch) * u64::from(height);
    let stage_len = 3 * page
        + if frame.source.is_some() {
            u64::from(pitch_xyz) * u64::from(height)
        } else {
            0
        };
    let b = super::buffer(
        d,
        "E2 V+D32+M and optional source readback",
        stage_len,
        B::COPY_DST | B::MAP_READ,
    );
    let mut e = d.create_command_encoder(&Default::default());
    let mut copy = |tex: &wgpu::Texture, at: u64, row: u32, aspect: wgpu::TextureAspect| {
        e.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &b,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: at,
                    bytes_per_row: Some(row),
                    rows_per_image: None,
                },
            },
            extent,
        );
    };
    copy(&frame.vis.texture, 0, pitch, wgpu::TextureAspect::All);
    copy(
        &frame.depth.texture,
        page,
        pitch,
        wgpu::TextureAspect::DepthOnly,
    );
    copy(
        &frame.resolved.texture,
        2 * page,
        pitch,
        wgpu::TextureAspect::All,
    );
    if let Some(s) = &frame.source {
        copy(&s.texture, 3 * page, pitch_xyz, wgpu::TextureAspect::All);
    }
    let index = crate::gpu::submit_native(q, [e.finish()], "E2 frame image readback")?;
    mapped(d, &b, index, |raw| {
        let extract = |start: u64, stride: u32, n: u32| {
            let take = (n * width) as usize;
            raw[start as usize..]
                .chunks_exact(stride as usize)
                .take(height as usize)
                .flat_map(move |r| words(&r[..take]))
        };
        let vis = extract(0, pitch, 4).collect();
        let depth = extract(page, pitch, 4).collect();
        let resolved = extract(2 * page, pitch, 4).collect();
        let source = frame.source.as_ref().map(|_| {
            let mut i = extract(3 * page, pitch_xyz, 16);
            let n = (width * height) as usize;
            (0..n)
                .map(|_| std::array::from_fn(|_| i.next().unwrap() as i32))
                .collect()
        });
        FrameImage {
            width,
            height,
            vis,
            depth,
            resolved,
            source,
        }
    })
}
