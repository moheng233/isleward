//! 仅在计时外读取每个实际附件；同时检查全图像素标识、法线半浮点位和硬件深度位。
use super::{
    Result,
    fixture::{H, W},
    frame::Target,
    timer,
};
use bootstarp_render::OffscreenDevice;
use std::{sync::mpsc, time::Duration};

pub struct Pixels {
    pub ids: Vec<[i32; 4]>,
    normals: Vec<[u8; 8]>,
    depths: Vec<[u8; 4]>,
}

fn mapped(
    g: &OffscreenDevice,
    b: &wgpu::Buffer,
    submitted: wgpu::SubmissionIndex,
) -> Result<Vec<u8>> {
    let (tx, rx) = mpsc::channel();
    b.slice(..).map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    timer::wait(g, submitted)?;
    rx.recv_timeout(Duration::from_secs(30))??;
    let bytes = b.slice(..).get_mapped_range()?.to_vec();
    b.unmap();
    Ok(bytes)
}

fn staging(g: &OffscreenDevice, size: u64) -> wgpu::Buffer {
    g.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("gate RCA verification readback (not timed)"),
        size,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    })
}

pub fn counter_words(g: &OffscreenDevice, input: &wgpu::Buffer) -> Result<Vec<u32>> {
    let b = staging(g, input.size());
    let mut enc = g.device.create_command_encoder(&Default::default());
    enc.copy_buffer_to_buffer(input, 0, &b, 0, Some(input.size()));
    let sub = g
        .queue
        .submit([enc.finish()])
        .ok_or("RCA counter readback submission failed")?;
    Ok(mapped(g, &b, sub)?
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(u32::from_le_bytes)
        .collect())
}

fn texture(g: &OffscreenDevice, t: &wgpu::Texture, stride: u32) -> Result<Vec<u8>> {
    assert_eq!((t.width(), t.height()), (W, H));
    let row = W * stride;
    assert!(row.is_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT));
    let b = staging(g, u64::from(row) * u64::from(H));
    let mut enc = g.device.create_command_encoder(&Default::default());
    enc.copy_texture_to_buffer(
        t.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &b,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(row),
                rows_per_image: Some(H),
            },
        },
        t.size(),
    );
    let sub = g
        .queue
        .submit([enc.finish()])
        .ok_or("RCA attachment readback submission failed")?;
    mapped(g, &b, sub)
}

pub fn pixels(g: &OffscreenDevice, t: &Target) -> Result<Pixels> {
    let (id, normal, flags, z) = t.textures();
    let ids = if let Some(flags) = flags {
        let b = texture(g, id, 4)?;
        let c = texture(g, flags, 4)?;
        let mut out = Vec::with_capacity((W * H) as usize);
        for (&p, &tag) in b.as_chunks::<4>().0.iter().zip(c.as_chunks::<4>().0) {
            let [face, valid, x, y] = tag;
            if x != 0 || y != 0 || !matches!(valid, 0 | 255) {
                return Err("compact spare bits or valid marker corrupted".into());
            }
            if valid == 0 {
                if p != [0; 4] || face != 0 {
                    return Err("invalid compact background".into());
                }
                out.push([0; 4]);
            } else {
                out.push([
                    i32::from(p[0]) - 128,
                    i32::from(p[1]) - 128,
                    i32::from(p[2]) - 128,
                    0x10000 | (i32::from(p[3]) << 8) | i32::from(face),
                ]);
            }
        }
        out
    } else {
        texture(g, id, 16)?
            .as_chunks::<16>()
            .0
            .iter()
            .map(|p| {
                std::array::from_fn(|j| i32::from_le_bytes(p[j * 4..j * 4 + 4].try_into().unwrap()))
            })
            .collect()
    };
    let depths = texture(g, z, 4)?.as_chunks::<4>().0.to_vec();
    for (id, d) in ids.iter().zip(&depths) {
        let z = f32::from_le_bytes(*d);
        if !z.is_finite() || !(0.0..=1.0).contains(&z) || ((id[3] & 0x10000) != 0) != (z > 0.) {
            return Err(format!("invalid hit/depth record: {id:?}, z={z}").into());
        }
    }
    Ok(Pixels {
        ids,
        normals: texture(g, normal, 8)?.as_chunks::<8>().0.to_vec(),
        depths,
    })
}

pub fn compare(mode: &str, state: &str, r: &Pixels, x: &Pixels) -> bool {
    let n = (W * H) as usize;
    assert_eq!(r.ids.len(), n);
    assert_eq!(x.ids.len(), n);
    let (mut hits, mut reference_hits, mut shared, mut absent, mut extra) = (0, 0, 0, 0, 0);
    let (mut id_diff, mut voxel_diff, mut mat_diff, mut face_diff, mut normal_diff, mut depth_diff) =
        (0, 0, 0, 0, 0, 0);
    for i in 0..n {
        let a = r.ids[i];
        let b = x.ids[i];
        let ac = a[3] != 0;
        let bc = b[3] != 0;
        hits += usize::from(bc);
        reference_hits += usize::from(ac);
        shared += usize::from(ac && bc);
        absent += usize::from(ac && !bc);
        extra += usize::from(!ac && bc);
        id_diff += usize::from(a != b);
        if ac && bc {
            voxel_diff += usize::from(a[..3] != b[..3]);
            mat_diff += usize::from((a[3] & 0xff00) != (b[3] & 0xff00));
            face_diff += usize::from((a[3] & 15) != (b[3] & 15));
        }
        normal_diff += usize::from(r.normals[i] != x.normals[i]);
        depth_diff += usize::from(r.depths[i] != x.depths[i]);
    }
    let exact = id_diff == 0 && normal_diff == 0 && depth_diff == 0;
    println!(
        "verify mode={mode} state={state} reference=native_tree_draw pixels={n} hits={hits} reference_hits={reference_hits} shared={shared} absent={absent} extra={extra} id_diff={id_diff} voxel_diff={voxel_diff} mat_diff={mat_diff} face_diff={face_diff} normal_diff={normal_diff} depth_diff={depth_diff} exact={exact}"
    );
    exact
}
