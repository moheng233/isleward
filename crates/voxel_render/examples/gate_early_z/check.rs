//! 全图无损读回；fixed 的真实命中深度从颜色反解，另验只读 D32，不能自证。
use super::{
    Result,
    fixture::{H, W},
    host::Target,
    timer,
};
use bootstarp_render::OffscreenDevice;
use std::{
    fs::{self, OpenOptions},
    io::Write,
    path::Path,
    sync::mpsc,
    time::Duration,
};

pub struct Pixels {
    pub id: Vec<[i32; 4]>,
    normal: Vec<[u8; 8]>,
    pub depth: Vec<u32>,
}

fn staging(g: &OffscreenDevice, size: u64) -> wgpu::Buffer {
    g.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("early-Z off-clock readback"),
        size,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    })
}
fn mapped(g: &OffscreenDevice, b: &wgpu::Buffer, s: wgpu::SubmissionIndex) -> Result<Vec<u8>> {
    let (tx, rx) = mpsc::channel();
    b.slice(..).map_async(wgpu::MapMode::Read, move |v| {
        let _ = tx.send(v);
    });
    timer::wait(g, s)?;
    rx.recv_timeout(Duration::from_secs(30))??;
    let bytes = b.slice(..).get_mapped_range()?.to_vec();
    b.unmap();
    Ok(bytes)
}
fn tex(g: &OffscreenDevice, t: &wgpu::Texture, stride: u32) -> Result<Vec<u8>> {
    let row = W * stride;
    assert_eq!((t.width(), t.height()), (W, H));
    assert!(row.is_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT));
    let b = staging(g, u64::from(row) * u64::from(H));
    let mut e = g.device.create_command_encoder(&Default::default());
    e.copy_texture_to_buffer(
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
        .submit([e.finish()])
        .ok_or("early-Z attachment readback submission failed")?;
    mapped(g, &b, sub)
}
pub fn depth(g: &OffscreenDevice, t: &Target) -> Result<Vec<u32>> {
    Ok(tex(g, t.textures()[2], 4)?
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(u32::from_le_bytes)
        .collect())
}
pub fn pixels(g: &OffscreenDevice, t: &Target) -> Result<Pixels> {
    let [id, n, _] = t.textures();
    let id = tex(g, id, 16)?
        .as_chunks::<16>()
        .0
        .iter()
        .map(|p| {
            std::array::from_fn(|i| i32::from_le_bytes(p[4 * i..4 * i + 4].try_into().unwrap()))
        })
        .collect();
    Ok(Pixels {
        id,
        normal: tex(g, n, 8)?.as_chunks::<8>().0.to_vec(),
        depth: depth(g, t)?,
    })
}
pub fn words(g: &OffscreenDevice, b: &wgpu::Buffer) -> Result<Vec<u32>> {
    let stage = staging(g, b.size());
    let mut e = g.device.create_command_encoder(&Default::default());
    e.copy_buffer_to_buffer(b, 0, &stage, 0, Some(b.size()));
    let sub = g
        .queue
        .submit([e.finish()])
        .ok_or("early-Z counter readback submission failed")?;
    Ok(mapped(g, &stage, sub)?
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(u32::from_le_bytes)
        .collect())
}
pub fn dump(p: &Pixels, state: &str, dir: &Path) -> Result<()> {
    fs::create_dir_all(dir)?;
    let out = |name: &str, bytes: Vec<u8>| -> Result<()> {
        let file = dir.join(format!("{state}-{name}"));
        let mut f = OpenOptions::new().write(true).create_new(true).open(file)?;
        f.write_all(&bytes)?;
        f.sync_all()?;
        Ok(())
    };
    out(
        "depth.f32le",
        p.depth.iter().copied().flat_map(u32::to_le_bytes).collect(),
    )?;
    out(
        "id.i32le",
        p.id.iter()
            .flatten()
            .copied()
            .flat_map(i32::to_le_bytes)
            .collect(),
    )?;
    println!(
        "dump state={state} source=native_tree_draw layout=row_major_top_left width={W} height={H} id_record=i32lex4 depth_record=f32le bytes_id={} bytes_depth={}",
        p.id.len() * 16,
        p.depth.len() * 4
    );
    Ok(())
}

/// 固定功能对照的 RGBA 原始位：xy，自带 valid 的 z/tag，FS *实际* 求出的 D32。
fn unpack(p: [i32; 4]) -> Result<([i32; 4], u32)> {
    if p == [0; 4] {
        return Ok(([0; 4], 0));
    }
    let [x, y, zt, zbits] = p;
    let u = zt.cast_unsigned();
    let tag = u & 0x1ffff;
    let z = u >> 17;
    if tag & 0x10000 == 0 || tag & !0x1ff0f != 0 || tag & 15 > 13 || z > 255 {
        return Err(format!("invalid fixed packed ID: {p:?}").into());
    }
    let zf = f32::from_bits(zbits.cast_unsigned());
    if !zf.is_finite() || !(0. < zf && zf <= 1.) {
        return Err(format!("invalid fixed FS depth: {p:?}").into());
    }
    Ok(([x, y, z as i32 - 128, tag as i32], zbits.cast_unsigned()))
}

pub fn verify(
    prefix: &str,
    mode: &str,
    state: &str,
    reference: &Pixels,
    got: &Pixels,
    seed: Option<&[u32]>,
) -> Result<()> {
    let n = (W * H) as usize;
    let fixed = mode.starts_with("fixed-");
    let solid = mode.contains("solid");
    let (
        mut hits,
        mut ref_hits,
        mut absent,
        mut extra,
        mut id_diff,
        mut normal_diff,
        mut depth_diff,
        mut seed_diff,
        mut bad_solid,
        mut depth_nonzero,
    ) = (0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    assert_eq!((reference.id.len(), got.id.len()), (n, n));
    if fixed {
        assert_eq!(seed.map(<[u32]>::len), Some(n));
    }
    for i in 0..n {
        let raw = got.id[i];
        let (id, computed) = if fixed {
            unpack(raw)?
        } else {
            (raw, got.depth[i])
        };
        let a = reference.id[i][3] != 0;
        let b = id[3] != 0;
        hits += usize::from(b);
        ref_hits += usize::from(a);
        absent += usize::from(a && !b);
        extra += usize::from(!a && b);
        id_diff += usize::from(id != reference.id[i]);
        normal_diff += usize::from(got.normal[i] != reference.normal[i]);
        depth_diff += usize::from(computed != reference.depth[i]);
        depth_nonzero += usize::from(got.depth[i] != 0);
        if fixed {
            seed_diff += usize::from(got.depth[i] != seed.unwrap()[i]);
        }
        if solid {
            bad_solid += usize::from(
                raw != [0; 4] || got.normal[i] != [0; 8] || got.depth[i] != 1f32.to_bits(),
            );
        }
    }
    let exact = id_diff == 0 && normal_diff == 0 && depth_diff == 0;
    let ok = seed_diff == 0 && if solid { bad_solid == 0 } else { exact };
    println!(
        "{prefix} mode={mode} state={state} reference=native_tree_draw pixels={n} hits={hits} stored_pixels={hits} reference_hits={ref_hits} absent={absent} extra={extra} id_diff={id_diff} normal_diff={normal_diff} depth_diff={depth_diff} frag_depth_diff={} hardware_depth_seed_diff={} depth_nonzero={depth_nonzero} solid_bad_pixels={bad_solid} exact={exact} expected_contract={} contract_ok={ok}",
        if fixed {
            depth_diff.to_string()
        } else {
            "na".into()
        },
        if fixed {
            seed_diff.to_string()
        } else {
            "na".into()
        },
        if solid {
            "empty_colors_and_d32_one"
        } else if fixed {
            "decoded_true_hit_and_d32_unchanged"
        } else {
            "identical_three_attachments"
        }
    );
    if !ok {
        return Err(format!("{mode} {state}: failed pixel contract; refusing measurement").into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn fixed_record_is_lossless_at_signed_z_limits() {
        for z in [-128, 0, 127] {
            let tag = 0x1070d;
            let d = 0.0123f32.to_bits();
            assert_eq!(
                unpack([-3, 22, ((z + 128) << 17) | tag, d.cast_signed()]).unwrap(),
                ([-3, 22, z, tag], d)
            );
        }
        assert!(unpack([0, 0, 4, 1]).is_err());
    }
}
