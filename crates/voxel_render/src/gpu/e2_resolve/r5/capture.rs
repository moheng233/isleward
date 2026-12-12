//! Cold audit capture. Image bits are exactly the frozen B R32/D32/M/source
//! interpretation. Never read or map in the benchmark producer path.

use super::super::{B, Camera, FrameImage, Target, buffer, init};
use super::{
    gpu, protocol as abi,
    runner::{ClassReadback, Directory, Result},
};
use std::time::Duration;

const TIMEOUT: Duration = Duration::from_secs(30);

pub(super) fn words(bytes: &[u8]) -> Vec<u32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|w| u32::from_le_bytes(*w))
        .collect()
}

pub(super) fn capture<T>(
    d: &wgpu::Device,
    q: &wgpu::Queue,
    size: u64,
    encode: impl FnOnce(&mut wgpu::CommandEncoder, &wgpu::Buffer) -> Result<()>,
    decode: impl FnOnce(&[u8]) -> T,
) -> Result<T> {
    if size == 0 || size % 4 != 0 || size > d.limits().max_buffer_size {
        return Err("R5 audit staging size".into());
    }
    let b = gpu::native(gpu::checked(d, || {
        buffer(d, "E2 R5 cold readback", size, B::COPY_DST | B::MAP_READ)
    }))?;
    let mut e = d.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("E2 R5 cold readback"),
    });
    encode(&mut e, &b)?;
    let sub = crate::gpu::submit_native(q, [e.finish()], "E2 R5 cold readback")?;
    submitted(d, &b, sub, decode)
}

pub(super) fn submitted<T>(
    d: &wgpu::Device,
    b: &wgpu::Buffer,
    sub: wgpu::SubmissionIndex,
    decode: impl FnOnce(&[u8]) -> T,
) -> Result<T> {
    let (tx, rx) = std::sync::mpsc::sync_channel(1);
    let slice = b.slice(..);
    slice.map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    d.poll(wgpu::PollType::Wait {
        submission_index: Some(sub),
        timeout: Some(TIMEOUT),
    })?;
    rx.recv_timeout(TIMEOUT)??;
    let mapped = slice.get_mapped_range()?;
    let result = decode(&mapped);
    drop(mapped);
    b.unmap();
    Ok(result)
}

pub(super) fn metadata(
    d: &wgpu::Device,
    q: &wgpu::Queue,
    l: abi::Layout,
    list: &wgpu::Buffer,
) -> Result<([u32; 16], Vec<u32>)> {
    let head = 4 * u64::from(abi::MAP_WORDS);
    let meta = 4 * u64::from(l.jobs_base() - l.class_base());
    capture(
        d,
        q,
        head + meta,
        |e, b| {
            e.copy_buffer_to_buffer(list, 0, b, 0, Some(head));
            e.copy_buffer_to_buffer(list, 4 * u64::from(l.class_base()), b, head, Some(meta));
            Ok(())
        },
        |x| {
            let (a, b) = x.split_at(head as usize);
            (words(a).try_into().expect("fixed cull head"), words(b))
        },
    )
}

pub(super) fn directory(
    d: &wgpu::Device,
    q: &wgpu::Queue,
    l: abi::Layout,
    list: &wgpu::Buffer,
    draw_args: &wgpu::Buffer,
) -> Result<Directory> {
    let (h, m) = metadata(d, q, l, list)?;
    let count = h[abi::CULL_TOTAL];
    if h[abi::CULL_STATUS] != 0
        || h[abi::CULL_NEXT_ENTITY] != l.entities()
        || h[abi::BATCH_STATUS_WORD] != 0
        || count > l.ordinal_capacity()
        || m[abi::CLASS_ENTITIES as usize] != l.entities()
    {
        return Err(format!("R5 rejected cull directory: {h:?}").into());
    }
    let ends = abi::Ranges::from_ends(
        l,
        &m[abi::CLASS_HEADER_WORDS as usize..]
            .chunks_exact(abi::ENTITY_WORDS as usize)
            .map(|record| record[0])
            .collect::<Vec<_>>(),
    )?;
    if ends.total() != count {
        return Err("R5 published primitive sum mismatch".into());
    }
    let mapsz = 8 * u64::from(count);
    let (entries, draws) = capture(
        d,
        q,
        mapsz + draw_args.size(),
        |e, b| {
            if mapsz != 0 {
                e.copy_buffer_to_buffer(list, 64, b, 0, Some(mapsz));
            }
            e.copy_buffer_to_buffer(draw_args, 0, b, mapsz, Some(draw_args.size()));
            Ok(())
        },
        |x| {
            let (a, b) = x.split_at(mapsz as usize);
            let entries = words(a).as_chunks::<2>().0.to_vec();
            let draws = words(b).as_chunks::<4>().0.to_vec();
            (entries, draws)
        },
    )?;
    let mut prior = 0;
    for (&end, &draw) in ends.ends().iter().zip(&draws) {
        if draw != [30, end - prior, 0, 0] {
            return Err("R5 draw words disagree with entity span".into());
        }
        prior = end;
    }
    Ok(Directory {
        ends,
        draws,
        entries,
    })
}

pub(super) fn classification(
    d: &wgpu::Device,
    q: &wgpu::Queue,
    l: abi::Layout,
    list: &wgpu::Buffer,
    args: &wgpu::Buffer,
) -> Result<ClassReadback> {
    let (header, mut tail) = metadata(d, q, l, list)?;
    let size = if tail[abi::CLASS_STATUS as usize] == 0 {
        let n = tail[abi::CLASS_TOTAL as usize];
        if n > l.job_capacity() {
            return Err("R5 class live jobs exceed binding".into());
        }
        4 * u64::from(n)
    } else {
        0
    };
    let commands = capture(
        d,
        q,
        size + args.size(),
        |e, b| {
            if size != 0 {
                e.copy_buffer_to_buffer(list, 4 * u64::from(l.jobs_base()), b, 0, Some(size));
            }
            e.copy_buffer_to_buffer(args, 0, b, size, Some(args.size()));
            Ok(())
        },
        |x| {
            let (a, b) = x.split_at(size as usize);
            tail.extend(words(a));
            words(b)
        },
    )?;
    Ok(ClassReadback {
        header,
        tail,
        args: commands,
    })
}

fn extent(c: Camera) -> wgpu::Extent3d {
    wgpu::Extent3d {
        width: c.width,
        height: c.height,
        depth_or_array_layers: 1,
    }
}
fn tex(t: &Target, aspect: wgpu::TextureAspect) -> wgpu::TexelCopyTextureInfo<'_> {
    wgpu::TexelCopyTextureInfo {
        texture: &t.texture,
        mip_level: 0,
        origin: wgpu::Origin3d::ZERO,
        aspect,
    }
}
fn row_pitch(w: u32, bytes: u32) -> u32 {
    (w * bytes).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT)
}
fn texels(b: &wgpu::Buffer, offset: u64, pitch: u32) -> wgpu::TexelCopyBufferInfo<'_> {
    wgpu::TexelCopyBufferInfo {
        buffer: b,
        layout: wgpu::TexelCopyBufferLayout {
            offset,
            bytes_per_row: Some(pitch),
            rows_per_image: None,
        },
    }
}

/// Independent inputs of the texture marker. This never reads the marker sink.
pub(super) fn terminal_texture(
    d: &wgpu::Device,
    q: &wgpu::Queue,
    c: Camera,
    t: &Target,
) -> Result<[u32; 6]> {
    let (x, y) = (c.width / 2, c.height / 2);
    if y < 8 || x + 8 >= c.width {
        return Err("R5 terminal texture stencil outside extent".into());
    }
    let points = [
        (x, y),
        (x / 2, y / 2),
        (x + x / 2, y + y / 2),
        (x + 8, y - 8),
    ];
    let raw = capture(
        d,
        q,
        16,
        |e, out| {
            for (i, (x, y)) in points.into_iter().enumerate() {
                let mut source = tex(t, wgpu::TextureAspect::All);
                source.origin = wgpu::Origin3d { x, y, z: 0 };
                e.copy_texture_to_buffer(
                    source,
                    wgpu::TexelCopyBufferInfo {
                        buffer: out,
                        layout: wgpu::TexelCopyBufferLayout {
                            offset: 4 * i as u64,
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
            Ok(())
        },
        words,
    )?;
    Ok([raw[0], raw[1], raw[2], raw[3], 0, 0])
}

pub(super) fn terminal_directory(
    d: &wgpu::Device,
    q: &wgpu::Queue,
    l: abi::Layout,
    list: &wgpu::Buffer,
    classification: bool,
) -> Result<[u32; 6]> {
    let (header, class) = metadata(d, q, l, list)?;
    let (count, status, bound) = if classification {
        (
            class[abi::CLASS_TOTAL as usize],
            class[abi::CLASS_STATUS as usize],
            l.job_capacity(),
        )
    } else {
        (
            header[abi::CULL_TOTAL],
            header[abi::CULL_STATUS],
            l.ordinal_capacity(),
        )
    };
    let mut witness = [count, status, header[abi::BATCH_STATUS_WORD], 0, 0, 0];
    if count > bound {
        return Err("R5 terminal metadata count outside capacity".into());
    }
    if count != 0 {
        let indices = if classification {
            let a = l.jobs_base();
            [a, a + count / 2, a + count - 1]
        } else {
            let a = abi::MAP_WORDS;
            [a, a + count, a + 2 * count - 1]
        };
        let taps = capture(
            d,
            q,
            12,
            |e, out| {
                for (i, word) in indices.into_iter().enumerate() {
                    e.copy_buffer_to_buffer(list, 4 * u64::from(word), out, 4 * i as u64, Some(4));
                }
                Ok(())
            },
            words,
        )?;
        witness[3..].copy_from_slice(&taps);
    }
    Ok(witness)
}

pub(super) fn image(
    d: &wgpu::Device,
    q: &wgpu::Queue,
    c: Camera,
    [vis, depth, out]: [&Target; 3],
    source: Option<&Target>,
) -> Result<FrameImage> {
    use wgpu::TextureAspect::{All, DepthOnly};
    let pitch = row_pitch(c.width, 4);
    let pitch_xyz = row_pitch(c.width, 16);
    let page = u64::from(pitch) * u64::from(c.height);
    let bytes = 3 * page
        + if source.is_some() {
            u64::from(pitch_xyz) * u64::from(c.height)
        } else {
            0
        };
    capture(
        d,
        q,
        bytes,
        |e, b| {
            for (i, (t, aspect)) in [(vis, All), (depth, DepthOnly), (out, All)]
                .into_iter()
                .enumerate()
            {
                e.copy_texture_to_buffer(
                    tex(t, aspect),
                    texels(b, page * i as u64, pitch),
                    extent(c),
                );
            }
            if let Some(t) = source {
                e.copy_texture_to_buffer(tex(t, All), texels(b, 3 * page, pitch_xyz), extent(c));
            }
            Ok(())
        },
        |raw| {
            let extract = |start: u64, stride: u32, n: u32| {
                raw[start as usize..]
                    .chunks_exact(stride as usize)
                    .take(c.height as usize)
                    .flat_map(move |row| {
                        row[..(n * c.width) as usize]
                            .as_chunks::<4>()
                            .0
                            .iter()
                            .map(|w| u32::from_le_bytes(*w))
                    })
            };
            let source = source.map(|_| {
                let mut entries = extract(3 * page, pitch_xyz, 16);
                (0..(c.width * c.height))
                    .map(|_| {
                        std::array::from_fn(|_| entries.next().expect("bounded R5 source") as i32)
                    })
                    .collect()
            });
            FrameImage {
                width: c.width,
                height: c.height,
                vis: extract(0, pitch, 4).collect(),
                depth: extract(page, pitch, 4).collect(),
                resolved: extract(2 * page, pitch, 4).collect(),
                source,
            }
        },
    )
}

pub(super) fn write_probe(
    d: &wgpu::Device,
    e: &mut wgpu::CommandEncoder,
    c: Camera,
    v: &Target,
    words: &[u32],
) -> Result<()> {
    if words.len() != (c.width * c.height) as usize {
        return Err("R5 probe V dimensions".into());
    }
    let stride = row_pitch(c.width, 4) as usize;
    let len = stride
        .checked_mul(c.height as usize)
        .ok_or("R5 probe V size")?;
    if len as u64 > d.limits().max_buffer_size {
        return Err("R5 probe staging exceeds max buffer".into());
    }
    let mut raw = Vec::new();
    raw.try_reserve_exact(len)?;
    raw.resize(len, 0);
    for (row, pixels) in raw
        .chunks_exact_mut(stride)
        .zip(words.chunks_exact(c.width as usize))
    {
        for (at, id) in row.chunks_exact_mut(4).zip(pixels) {
            at.copy_from_slice(&id.to_le_bytes());
        }
    }
    let b = gpu::native(gpu::checked(d, || {
        init(d, "E2 R5 probe visibility upload", &raw, B::COPY_SRC)
    }))?;
    e.copy_buffer_to_texture(
        texels(&b, 0, stride as u32),
        tex(v, wgpu::TextureAspect::All),
        extent(c),
    );
    Ok(())
}
