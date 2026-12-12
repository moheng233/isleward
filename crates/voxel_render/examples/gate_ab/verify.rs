//! 计时前读回一次真正的附件，核对基准画的是原预览，不把校验/PNG 解码算入任何帧。
use std::{error::Error, path::Path, sync::mpsc, time::Duration};

use bootstarp_render::OffscreenDevice;

pub fn check(
    gpu: &OffscreenDevice,
    id: &wgpu::Texture,
    depth: &wgpu::Texture,
    mesh: bool,
    open: bool,
) -> Result<(), Box<dyn Error>> {
    use super::fixture::{H, W};
    let extent = id.size();
    assert_eq!(
        (extent.width, extent.height, extent.depth_or_array_layers),
        (W, H, 1)
    );
    assert_eq!(depth.size(), extent);
    assert_eq!(depth.format(), wgpu::TextureFormat::Depth32Float);
    let id_bytes = if mesh {
        assert_eq!(id.format(), wgpu::TextureFormat::Rgba8Unorm);
        4
    } else {
        assert_eq!(id.format(), wgpu::TextureFormat::Rgba32Sint);
        16
    };
    let mut enc = gpu.device.create_command_encoder(&Default::default());
    let buffers = [(id, id_bytes), (depth, 4)].map(|(texture, stride)| {
        let pitch = W * stride;
        assert!(pitch.is_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT));
        let out = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gate benchmark correctness only"),
            size: u64::from(pitch) * u64::from(H),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        enc.copy_texture_to_buffer(
            texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &out,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(pitch),
                    rows_per_image: Some(H),
                },
            },
            extent,
        );
        out
    });
    let sub = gpu
        .queue
        .submit([enc.finish()])
        .ok_or("gate attachment readback submission failed")?;
    let (tx, rx) = mpsc::channel();
    for b in &buffers {
        let tx = tx.clone();
        b.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
    }
    gpu.device.poll(wgpu::PollType::Wait {
        submission_index: Some(sub),
        timeout: Some(Duration::from_secs(30)),
    })?;
    for _ in &buffers {
        rx.recv_timeout(Duration::from_secs(5))??;
    }
    let ids = buffers[0].slice(..).get_mapped_range()?;
    let depths = buffers[1].slice(..).get_mapped_range()?;
    let reference = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../reports/tree64-visual-20261209/frames/")
        .join(if open {
            "open-labels.png"
        } else {
            "closed-labels.png"
        });
    let reference = image::open(reference)?.into_rgb8();
    assert_eq!(reference.dimensions(), (W, H));
    assert_eq!(depths.len(), (W * H * 4) as usize);
    assert_eq!(ids.len(), (W * H * id_bytes) as usize);
    let (mut absent, mut extra, mut material_diff, mut face_diff) =
        (0usize, 0usize, 0usize, 0usize);
    let (mut hits, mut expected, mut both) = (0usize, 0usize, 0usize);
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for (i, (z, r)) in depths
        .as_chunks::<4>()
        .0
        .iter()
        .zip(reference.as_raw().as_chunks::<3>().0)
        .enumerate()
    {
        let z = f32::from_le_bytes(*z);
        assert!(z.is_finite() && (0.0..=1.0).contains(&z));
        let covered = z > 0.;
        let expected_cover = r[2] != 0;
        assert!(matches!(r[2], 0 | 255));
        if expected_cover {
            assert!(
                (1..=7).contains(&r[0]) && (16..=224).contains(&r[1]) && r[1].is_multiple_of(16)
            );
        } else {
            assert_eq!(*r, [0; 3]);
        }
        let (mat, face) = if mesh {
            (ids[4 * i + 3], None)
        } else {
            let j = 16 * i + 12;
            let tag = i32::from_le_bytes(ids[j..j + 4].try_into()?);
            assert_eq!(covered, tag != 0);
            if covered {
                assert!(tag & 0x10000 != 0 && tag & !0x1ff0f == 0 && tag & 15 < 14);
            }
            (((tag >> 8) & 255) as u8, Some((1 + (tag & 15) as u8) * 16))
        };
        if covered {
            assert!((1..=7).contains(&mat));
        }
        hits += usize::from(covered);
        expected += usize::from(expected_cover);
        absent += usize::from(!covered && expected_cover);
        extra += usize::from(covered && !expected_cover);
        if covered && expected_cover {
            both += 1;
            material_diff += usize::from(mat != r[0]);
            face_diff += usize::from(face.is_some_and(|f| f != r[1]));
        }
        h = (h ^ u64::from(if covered { mat } else { 0 })).wrapping_mul(0x100_0000_01b3);
    }
    assert_eq!(expected, if open { 350_335 } else { 386_191 });
    println!(
        "verify path={} state={} pixels={} hits={hits} reference_hits={expected} shared={both} absent={absent} extra={extra} material_diff={material_diff} face_diff={} coverage_material_fnv={h:016x}",
        if mesh { "mesh" } else { "tree" },
        if open { "open" } else { "closed" },
        W * H,
        if mesh {
            "na".into()
        } else {
            face_diff.to_string()
        }
    );
    if mesh {
        // 只验 workload 身份；不改动原有三方像素正确性门槛。
        assert!(
            (absent + extra) * 200 <= expected && material_diff * 200 <= both,
            "MeshCell 画面偏离基准输入"
        );
    } else {
        assert_eq!(
            (absent, extra, material_diff, face_diff),
            (0, 0, 0, 0),
            "树与原始 Vulkan 标签图不符"
        );
    }
    drop((ids, depths));
    for b in buffers {
        b.unmap();
    }
    Ok(())
}
