//! 严格 Vulkan 离屏预览；不改变游戏路径和冻结的三方对照。参数为尚不存在的输出目录。
use std::{collections::BTreeSet, error::Error, path::Path, sync::mpsc, time::Duration};

use bootstarp_render::{GraphicsOptions, OffscreenDevice};
use glam::{DVec3, IVec3, Vec3};
use image::{Rgb, RgbImage};
use voxel::ModelVersion;
use voxel_render::{
    gpu::tree64::{DiagnosticTarget, TreeArena, TreeDraw, TreeImage, TreeView},
    scene::{BuildConfig, METERS_PER_VOXEL},
};

#[allow(dead_code)]
#[path = "tree64_preview/fixture.rs"]
mod fixture;
use fixture::*;

// 这个夹具没有边长大于 4 的均质终端；调用方用真实树代理计数核对此条件。
fn brick_instances(source: &ModelVersion) -> Vec<[i32; 4]> {
    let mut coords = BTreeSet::new();
    let bb = source.aabb().unwrap();
    for z in bb.min.z..=bb.max.z {
        for y in bb.min.y..=bb.max.y {
            for x in bb.min.x..=bb.max.x {
                let p = IVec3::new(x, y, z);
                if !source.symbol_at(p).is_air() {
                    coords.insert([x.div_euclid(4), y.div_euclid(4), z.div_euclid(4)]);
                }
            }
        }
    }
    coords
        .into_iter()
        .map(|[x, y, z]| [x * 4, y * 4, z * 4, 32 + (x + 2 * y + 3 * z).rem_euclid(5)])
        .collect()
}

#[derive(Clone, Copy, Default, PartialEq)]
struct Hit {
    pos: [i32; 3],
    tag: i32,
    n: Vec3,
    z: f32,
}

// W=1152，各个附件的行字节数均按 WebGPU 的 256 B 对齐；一起提交，一次等待。
fn render(
    g: &OffscreenDevice,
    pipeline: &TreeDraw,
    arena: &mut TreeArena,
    view: &TreeView,
    src: &ModelVersion,
    name: &str,
) -> (Vec<Hit>, usize) {
    let image = TreeImage::compile(src, &BuildConfig::default(), CAP).unwrap();
    let stats = image.stats();
    let resident = arena.upload(&g.queue, &image).unwrap();
    let target = DiagnosticTarget::new(&g.device, W, H).unwrap();
    let mut enc = g.device.create_command_encoder(&Default::default());
    pipeline
        .encode(&g.device, &mut enc, &resident, view, &target)
        .unwrap();
    let hits = read_hits(g, enc, &target);
    let proxies = (stats.bytes.proxy / 8) as usize;
    println!(
        "view={name} revision={} occupied={} proxies={proxies} hits={} size={W}x{H} node_bytes={} brick_bytes={}",
        src.version(),
        src.occupied_voxels(),
        hits.iter().filter(|h| h.tag != 0).count(),
        stats.bytes.node,
        stats.bytes.brick
    );
    (hits, proxies)
}

fn read_hits(
    g: &OffscreenDevice,
    mut enc: wgpu::CommandEncoder,
    target: &DiagnosticTarget,
) -> Vec<Hit> {
    let mut buffers = Vec::new();
    for (tex, bpp) in target.textures().into_iter().zip([16, 8, 4]) {
        let row = W * bpp;
        assert!(row.is_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT));
        let b = g.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tree preview readback"),
            size: u64::from(row) * u64::from(H),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        enc.copy_texture_to_buffer(
            tex.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &b,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(row),
                    rows_per_image: Some(H),
                },
            },
            tex.size(),
        );
        buffers.push(b);
    }
    let idx = g
        .queue
        .submit([enc.finish()])
        .expect("tree preview readback submission failed");
    let (tx, rx) = mpsc::channel();
    for b in &buffers {
        let tx = tx.clone();
        b.slice(..)
            .map_async(wgpu::MapMode::Read, move |r| tx.send(r).unwrap());
    }
    g.device
        .poll(wgpu::PollType::Wait {
            submission_index: Some(idx),
            timeout: Some(Duration::from_secs(30)),
        })
        .unwrap();
    for _ in &buffers {
        rx.recv_timeout(Duration::from_secs(5)).unwrap().unwrap();
    }
    let maps: Vec<_> = buffers
        .iter()
        .map(|b| b.slice(..).get_mapped_range().unwrap())
        .collect();
    let mut hits = Vec::with_capacity((W * H) as usize);
    for ((id, n), d) in maps[0]
        .as_chunks::<16>()
        .0
        .iter()
        .zip(maps[1].as_chunks::<8>().0)
        .zip(maps[2].as_chunks::<4>().0)
    {
        let v: [i32; 4] =
            std::array::from_fn(|i| i32::from_le_bytes(id[4 * i..4 * i + 4].try_into().unwrap()));
        let z = f32::from_le_bytes(*d);
        let decode = |i: usize| {
            let h = u16::from_le_bytes([n[i * 2], n[i * 2 + 1]]);
            let exp = i32::from((h >> 10) & 31);
            let mant = f32::from(h & 1023);
            let mag = if exp == 0 {
                mant * 2f32.powi(-24)
            } else {
                (1. + mant / 1024.) * 2f32.powi(exp - 15)
            };
            if h >> 15 == 0 { mag } else { -mag }
        };
        let normal = Vec3::new(decode(0), decode(1), decode(2));
        assert!(z.is_finite() && (0.0..=1.0).contains(&z));
        if v[3] == 0 {
            assert!(z == 0. && normal == Vec3::ZERO);
        } else {
            assert!(v[3] & 0x10000 != 0 && z > 0. && (normal.length() - 1.).abs() < 0.001);
        }
        hits.push(Hit {
            pos: [v[0], v[1], v[2]],
            tag: v[3],
            n: normal,
            z,
        });
    }
    drop(maps);
    for b in buffers {
        b.unmap();
    }
    hits
}

// 直接光栅化同一相机的每个 4³ 代理（无片元 DDA、形状裁剪或邻面剔除）。
// 这里输出的是覆盖并集与最近盒面，不是体素表面，也不是每像素总工作量。
fn proxy_coverage(
    g: &OffscreenDevice,
    instances: &[[i32; 4]],
    eye: DVec3,
    aim: DVec3,
    fov: f64,
) -> Vec<Hit> {
    use glam::{DMat4, DVec4};
    use wgpu::util::DeviceExt;
    let (near, far) = (0.025, 2048.0);
    let focal = 1. / (fov / 2.).tan();
    let projection = DMat4::from_cols(
        DVec4::X * (focal / (f64::from(W) / f64::from(H))),
        DVec4::Y * focal,
        DVec4::new(0., 0., near / (far - near), -1.),
        DVec4::Z * (near * far / (far - near)),
    );
    let v = glam::dcamera::rh::view::look_at_mat4(DVec3::ZERO, (aim - eye).normalize(), DVec3::Z);
    let clip = (projection * v * DMat4::from_scale(DVec3::splat(METERS_PER_VOXEL)))
        .as_mat4()
        .to_cols_array();
    let floor = eye.floor();
    let mut frame = Vec::from(bytemuck::cast_slice::<f32, u8>(&clip));
    frame.extend_from_slice(bytemuck::cast_slice(&floor.as_ivec3().extend(0).to_array()));
    frame.extend_from_slice(bytemuck::cast_slice(
        &(eye - floor).as_vec3().extend(0.).to_array(),
    ));
    let buf = |label, bytes: &[u8], usage| {
        g.device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytes,
                usage,
            })
    };
    let f = buf("preview camera", &frame, wgpu::BufferUsages::UNIFORM);
    let boxes = buf(
        "preview brick bounds",
        bytemuck::cast_slice(instances),
        wgpu::BufferUsages::STORAGE,
    );
    let module = g.device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("preview: box faces only"),
        source: wgpu::ShaderSource::Wgsl(include_str!("tree64_preview/proxy.wgsl").into()),
    });
    let target = DiagnosticTarget::new(&g.device, W, H).unwrap();
    let [id, normal, depth] = target.textures();
    let targets = [id.format(), normal.format()].map(|format| {
        Some(wgpu::ColorTargetState {
            format,
            blend: None,
            write_mask: wgpu::ColorWrites::ALL,
        })
    });
    let pipe = g
        .device
        .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("raw proxy coverage"),
            layout: None,
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            primitive: Default::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: depth.format(),
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Greater),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs"),
                targets: &targets,
                compilation_options: Default::default(),
            }),
            multiview_mask: None,
            cache: None,
        });
    let group = g.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("raw proxy"),
        layout: &pipe.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: f.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: boxes.as_entire_binding(),
            },
        ],
    });
    let views = [id, normal, depth].map(|t| t.create_view(&Default::default()));
    let colors = [&views[0], &views[1]].map(|view| {
        Some(wgpu::RenderPassColorAttachment {
            view,
            resolve_target: None,
            depth_slice: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                store: wgpu::StoreOp::Store,
            },
        })
    });
    let mut enc = g.device.create_command_encoder(&Default::default());
    {
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("raw boxes"),
            color_attachments: &colors,
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &views[2],
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(0.),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            occlusion_query_set: None,
            timestamp_writes: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&pipe);
        pass.set_bind_group(0, &group, &[]);
        pass.draw(0..36, 0..instances.len().try_into().unwrap());
    }
    read_hits(g, enc, &target)
}

fn color(mat: u8) -> [u8; 3] {
    match mat {
        IRON => [63, 82, 93],
        DECK => [110, 139, 147],
        TEAL => [72, 160, 156],
        IVORY => [243, 228, 194],
        GOLD => [251, 181, 80],
        AMBER => [181, 105, 57],
        SIGNAL => [149, 244, 210],
        32 => [110, 178, 193],
        33 => [133, 197, 201],
        34 => [87, 161, 182],
        35 => [119, 181, 182],
        36 => [145, 203, 200],
        _ => unreachable!(),
    }
}

fn shade(hits: &[Hit]) -> RgbImage {
    let light = Vec3::new(-0.36, -0.60, 1.0).normalize();
    RgbImage::from_fn(W, H, |x, y| {
        let i = (y * W + x) as usize;
        let h = hits[i];
        let rgb = if h.tag == 0 {
            let u = (x as f32 / W as f32 - 0.48) * 1.5;
            let v = y as f32 / H as f32 - 0.48;
            let f = (1. - (u * u + v * v) * 1.4).clamp(0., 1.);
            Vec3::new(17., 28., 40.) + Vec3::new(13., 19., 20.) * f
        } else {
            let mat = ((h.tag >> 8) & 255) as u8;
            let mut gain = if mat == SIGNAL {
                1.0
            } else {
                0.57 + 0.49 * h.n.dot(light).max(0.)
            };
            // 只从读回的深度/法线/材质导出细轮廓；不生成新命中或烘入阴影。
            let neighbor = |xx: u32, yy: u32| hits[(yy * W + xx) as usize];
            for o in [
                neighbor(x.saturating_sub(1), y),
                neighbor(x, y.saturating_sub(1)),
            ] {
                if o.tag == 0 || (o.z - h.z).abs() > 0.00075 || h.n.dot(o.n) < 0.80 {
                    gain *= 0.78;
                    break;
                }
                if h.tag >> 8 != o.tag >> 8 {
                    gain *= 0.90;
                    break;
                }
            }
            let tint = Vec3::from_array(color(mat).map(f32::from));
            tint * gain
        };
        Rgb(rgb.to_array().map(|c| c.round().clamp(0., 255.) as u8))
    })
}

fn main() -> Result<(), Box<dyn Error>> {
    let dir = std::env::args_os().nth(1).ok_or("请传入一个新输出目录")?;
    let dir = Path::new(&dir);
    std::fs::create_dir(dir)?;
    let g = OffscreenDevice::new_blocking(GraphicsOptions::strict_vulkan())?;
    assert_eq!(g.adapter_info.backend, wgpu::Backend::Vulkan);
    assert_ne!(g.adapter_info.device_type, wgpu::DeviceType::Cpu);
    println!(
        "backend={:?} device={} driver={} {}",
        g.adapter_info.backend,
        g.adapter_info.name,
        g.adapter_info.driver,
        g.adapter_info.driver_info
    );
    let (eye, aim, fov) = (eye_grid(), aim_grid(), fov_y());
    let view = tree_view();
    let pipeline = TreeDraw::new(&g.device);
    let mut arena = TreeArena::new(&g.device, CAP).unwrap();
    let mut model = gate();
    let before = model.snapshot();
    remove_panel(&mut model);
    let after = model.snapshot();
    assert_eq!(before.occupied_voxels() - after.occupied_voxels(), 120);
    let boxes = brick_instances(&after);
    let (a, _) = render(&g, &pipeline, &mut arena, &view, &before, "closed");
    let (b, n) = render(&g, &pipeline, &mut arena, &view, &after, "open");
    assert_eq!(n, boxes.len(), "这个夹具的每个终端代理都必须对应一个 4³ 砖");
    let c = proxy_coverage(&g, &boxes, eye, aim, fov);
    println!(
        "view=raw-boxes proxies={n} hits={}",
        c.iter().filter(|h| h.tag != 0).count()
    );
    let mut edited = 0;
    let mut air_in_boxes = 0;
    for ((ha, hb), hc) in a.iter().zip(&b).zip(&c) {
        if ha != hb {
            edited += 1;
            assert!(
                ha.tag != 0
                    && (-7..=7).contains(&ha.pos[0])
                    && ha.pos[1] == 1
                    && (1..=8).contains(&ha.pos[2]),
                "编辑改变了非闸板像素"
            );
        }
        assert!(hb.tag == 0 || hc.tag != 0, "包络漏掉实际表面");
        if hc.tag != 0 && hb.tag == 0 {
            air_in_boxes += 1;
        }
    }
    assert!(edited > 0 && air_in_boxes > 0);
    println!(
        "same_camera=true removed_voxels=120 edited_bricks=12 changed_pixels={edited} envelope_only_pixels={air_in_boxes}"
    );
    for (name, hits) in [("closed", &a), ("open", &b), ("proxy", &c)] {
        shade(hits).save(dir.join(format!("{name}.png")))?;
        let labels = RgbImage::from_fn(W, H, |x, y| {
            let tag = hits[(y * W + x) as usize].tag;
            Rgb(if tag == 0 {
                [0; 3]
            } else {
                [(tag >> 8) as u8, 16 * ((tag & 15) as u8 + 1), 255]
            })
        });
        labels.save(dir.join(format!("{name}-labels.png")))?;
    }
    Ok(())
}
