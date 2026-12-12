//! 产品真帧作 oracle；派生帧使用相同冻结编译器、上传器、相机和 GPU ABI。
use super::{Result, WGSL, check, counters, counts, fixture, mask, next, tight, timer, variants};
use bootstarp_render::{OffscreenDevice, scene::RigidPose};
use glam::{DVec3, IVec3};
use voxel::ModelVersion;
use voxel_render::{
    gpu::{GBuffer, tree64 as product},
    scene::{BuildConfig, METERS_PER_VOXEL},
};
use wgpu::util::DeviceExt;

// 在独立示例包内原样编译，避免为测量修改产品可见性、序列化方法或着色器源码。
#[path = "../../src/gpu/tree64/image.rs"]
mod image;
use image::{ArenaBytes, ArenaKind, TreeError, TreeImage};
#[allow(dead_code)]
mod draw {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/gpu/tree64/draw.rs"
    ));

    impl ResidentTree {
        pub(super) fn proxy_count(&self) -> u32 {
            self.proxy_count
        }

        /// 与冻结 TreeDraw::encode 的 Uniform 组装逐项相同。每个变体也为每帧实际
        /// 创建 uniform/bind group；仅条目 4 是受测的可选差异，不能优化成缓存组。
        pub(super) fn bind(
            &self,
            d: &wgpu::Device,
            pipeline: &wgpu::RenderPipeline,
            c: &TreeView,
            aux: Option<&wgpu::Buffer>,
        ) -> crate::Result<wgpu::BindGroup> {
            let eye = c.pose.inverse_point(c.eye) / METERS_PER_VOXEL;
            let floor = eye.floor();
            if !eye.is_finite()
                || floor.min_element() < f64::from(i32::MIN)
                || floor.max_element() > f64::from(i32::MAX)
                || self.sector_bounds.is_some_and(|(lo, hi)| {
                    (lo - floor).abs().max((hi - floor).abs()).max_element() >= (1 << 23) as f64
                })
            {
                return Err("derived frame coordinate range".into());
            }
            let clip = c.world_vp
                * DMat4::from_quat(c.pose.rotation())
                * DMat4::from_scale(DVec3::splat(METERS_PER_VOXEL));
            let mut ray_basis = c.ray_basis.map(|v| v.as_vec3().extend(0.).to_array());
            ray_basis[0][3] = c.focal_px as f32;
            ray_basis[1][3] = (NEAR / (METERS_PER_VOXEL * c.focal_px)) as f32;
            let u = Uniform {
                clip: clip.as_mat4().to_cols_array_2d(),
                ray_basis,
                anchor: floor.as_ivec3().extend(0).to_array(),
                eye_frac: (eye - floor).as_vec3().extend(NEAR as f32).to_array(),
                screen: [c.size[0], c.size[1], self.root_count, 0],
                bases: self.bases,
            };
            let frame = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("RCA per-frame camera-relative uniform"),
                contents: bytemuck::bytes_of(&u),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let entries: [_; 5] = std::array::from_fn(|i| wgpu::BindGroupEntry {
                binding: i as u32,
                resource: match i {
                    0 => &frame,
                    1..=3 => &self.buffers[i - 1],
                    _ => aux.unwrap_or(&frame),
                }
                .as_entire_binding(),
            });
            Ok(d.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("RCA per-frame snapshot"),
                layout: &pipeline.get_bind_group_layout(0),
                entries: &entries[..if aux.is_some() { 5 } else { 4 }],
            }))
        }
    }
}

pub enum Target {
    Full(Box<product::DiagnosticTarget>),
    Compact(Box<GBuffer>),
}
impl Target {
    pub fn new(g: &OffscreenDevice, compact: bool) -> Result<Self> {
        if compact {
            Ok(Self::Compact(Box::new(GBuffer::new(
                &g.device,
                fixture::W,
                fixture::H,
            ))))
        } else {
            Ok(Self::Full(Box::new(
                product::DiagnosticTarget::new(&g.device, fixture::W, fixture::H)
                    .map_err(|e| format!("diagnostic target: {e:?}"))?,
            )))
        }
    }
    /// ID/normal/[compact flags]/depth；20B 使用真实 GBuffer 及其原格式。
    pub fn textures(
        &self,
    ) -> (
        &wgpu::Texture,
        &wgpu::Texture,
        Option<&wgpu::Texture>,
        &wgpu::Texture,
    ) {
        match self {
            Self::Full(t) => {
                let [id, n, d] = t.textures();
                (id, n, None, d)
            }
            Self::Compact(t) => {
                let [id, n, c] = t.color_textures();
                (id, n, Some(c), t.depth_view().texture())
            }
        }
    }
}

pub trait Render {
    fn encode(&self, g: &OffscreenDevice, e: &mut wgpu::CommandEncoder, t: &Target) -> Result<()>;
    fn counters(&self) -> Option<&wgpu::Buffer> {
        None
    }
}

pub struct Native {
    draw: product::TreeDraw,
    resident: product::ResidentTree,
    camera: product::TreeView,
}
impl Native {
    pub fn new(g: &OffscreenDevice, source: &ModelVersion) -> Result<Self> {
        let image = product::TreeImage::compile(source, &BuildConfig::default(), fixture::CAP)
            .map_err(|e| format!("native compile: {e:?}"))?;
        let s = image.stats();
        assert_eq!(s.revision, source.version());
        let mut arena = product::TreeArena::new(&g.device, fixture::CAP)
            .map_err(|e| format!("native arena: {e:?}"))?;
        let resident = arena
            .upload(&g.queue, &image)
            .map_err(|e| format!("native upload: {e:?}"))?;
        let sub = g
            .queue
            .submit([])
            .ok_or("native upload submission failed")?;
        timer::wait(g, sub)?;
        println!(
            "reference_geometry source=native_tree_draw revision={} sectors={} branch_nodes={} uniform_nodes={} mixed_bricks={} proxies={} node_bytes={} brick_bytes={} proxy_bytes={}",
            s.revision,
            s.sectors,
            s.branch_nodes,
            s.uniform_nodes,
            s.mixed_bricks,
            s.uniform_nodes + s.mixed_bricks,
            s.bytes.node,
            s.bytes.brick,
            s.bytes.proxy
        );
        Ok(Self {
            draw: product::TreeDraw::new(&g.device),
            resident,
            camera: fixture::tree_view(),
        })
    }
}
impl Render for Native {
    fn encode(&self, g: &OffscreenDevice, e: &mut wgpu::CommandEncoder, t: &Target) -> Result<()> {
        let Target::Full(t) = t else {
            return Err("native requires original target".into());
        };
        self.draw
            .encode(&g.device, e, &self.resident, &self.camera, t)
            .map_err(|e| format!("product TreeDraw::encode: {e:?}").into())
    }
}

fn patch(s: &str, from: &str, to: &str) -> String {
    assert_eq!(
        s.matches(from).count(),
        1,
        "frozen WGSL anchor changed: {from}"
    );
    s.replacen(from, to, 1)
}

fn shader(mode: &str) -> String {
    let s = match mode {
        "full" | "cull" => WGSL.to_owned(),
        "counts" => counters::shader(WGSL),
        "counts-tight" => counters::shader(&tight::shader(WGSL)),
        "tight" => tight::shader(WGSL),
        "tight-lookup-fast" => tight::shader(&variants::shader("lookup-fast", WGSL)),
        "dda-next" => next::shader(WGSL),
        "tight-lookup-fast-next" => {
            next::shader(&tight::shader(&variants::shader("lookup-fast", WGSL)))
        }
        "face-mask" => mask::shader(WGSL),
        "tight-mask" => tight::shader(&mask::shader(WGSL)),
        "compact" => {
            let s = patch(
                WGSL,
                "@location(0) id: vec4i, @location(1) normal: vec4f, @builtin(frag_depth)",
                "@location(0) coords_material: vec4f, @location(1) normal: vec4f, @location(2) face_valid: vec4f, @builtin(frag_depth)",
            );
            patch(
                &s,
                "return Output(vec4i(hit.voxel,i32(tag)),vec4f(normalize(hit.normal),0.),q.z/q.w);",
                "return Output(vec4f(vec3f(hit.voxel+vec3i(128)),f32((tag>>8u)&255u))/255.,vec4f(normalize(hit.normal),0.),vec4f(f32(tag&15u)/255.,1.,0.,0.),q.z/q.w);",
            )
        }
        "winner" => {
            let s = patch(
                WGSL,
                "const BRANCH = 0u;",
                "@group(0) @binding(4) var<storage,read> winner_leaf_plus_one: array<u32>;\nconst BRANCH = 0u;",
            );
            patch(
                &s,
                "if front==(in.back!=0u) { discard; }",
                "if front==(in.back!=0u) { discard; }\n    let idx=u32(in.position.x)+f.screen.x*u32(in.position.y);\n    if winner_leaf_plus_one[idx]!=in.leaf+1u { discard; }",
            )
        }
        _ => variants::shader(mode, WGSL),
    };
    // 只有 tight 家族按协议改变代理顶点位置；FS 消融不能偷换覆盖负载。
    if !mode.contains("tight") {
        fn vertex(s: &str) -> &str {
            s.split_once("@vertex fn vs(")
                .unwrap()
                .1
                .split_once("\n}")
                .unwrap()
                .0
        }
        assert_eq!(vertex(&s), vertex(WGSL));
    }
    s
}

fn child(img: &TreeImage, id: u32, slot: u32) -> Result<u32> {
    let n = img.nodes[id as usize];
    let bit = 1u64 << slot;
    let mask = n.mask();
    if n.kind != image::BRANCH || mask & bit == 0 {
        return Err(format!("nonexistent Tree64 child {id}:{slot}").into());
    }
    Ok(n.base + (mask & (bit - 1)).count_ones())
}

/// 直接解析相同 TreeImage 的有符号 sector 和 64 路紧排子表；支持各种尺寸的 Uniform。
fn winner_codes(img: &TreeImage, reference: &check::Pixels) -> Result<Vec<u32>> {
    use std::collections::HashMap;
    let mut lut = HashMap::new();
    let mut out = Vec::with_capacity(reference.ids.len());
    for &[x, y, z, tag] in &reference.ids {
        if tag == 0 {
            out.push(0);
            continue;
        }
        let p = [x, y, z];
        if let Some(&code) = lut.get(&p) {
            out.push(code);
            continue;
        }
        let sector = p.map(|v| v >> 8);
        let k = img
            .roots
            .binary_search_by_key(&sector, |r| [r[0], r[1], r[2]])
            .map_err(|_| "winning pixel sector not in frozen image")?;
        let mut id = img.roots[k][3].cast_unsigned();
        let slot = |shift: u32| {
            let [x, y, z] = p.map(|v| (v >> shift).cast_unsigned() & 3);
            x + 4 * y + 16 * z
        };
        for shift in [6, 4, 2] {
            if img.nodes[id as usize].kind != image::BRANCH {
                break;
            }
            id = child(img, id, slot(shift))?;
        }
        let n = img.nodes[id as usize];
        let symbol = if n.kind == image::UNIFORM {
            n.base
        } else if n.kind == image::BRICK {
            let b = 1u64 << slot(0);
            if n.mask() & b == 0 {
                return Err("native pixel resolved to an empty brick slot".into());
            }
            img.bricks[(n.base + (n.mask() & (b - 1)).count_ones()) as usize]
        } else {
            return Err("winning coordinate did not reach a leaf".into());
        };
        if symbol >> 5 != ((tag as u32 >> 8) & 255) {
            return Err("winner leaf symbol disagrees with native GPU material".into());
        }
        let code = id.checked_add(1).ok_or("winner id overflow")?;
        lut.insert(p, code);
        out.push(code);
    }
    Ok(out)
}

/// cull=Back 只适用于本相机下所有代理均在近面前，此条件对每一真实 leaf 独立检查。
fn cull_gate(img: &TreeImage) -> Result<()> {
    let eye = fixture::eye_grid();
    let forward = (fixture::aim_grid() - eye).normalize();
    let mut minimum = f64::INFINITY;
    for &[dir, path] in &img.proxies {
        let r = img.roots[dir as usize];
        let mut id = r[3].cast_unsigned();
        let mut edge = 256;
        let mut origin = IVec3::new(r[0], r[1], r[2]) * 256;
        for level in 0..3 {
            if img.nodes[id as usize].kind != image::BRANCH {
                break;
            }
            let s = (path >> (6 * level)) & 63;
            edge /= 4;
            origin += IVec3::new((s & 3) as i32, ((s >> 2) & 3) as i32, (s >> 4) as i32) * edge;
            id = child(img, id, s)?;
        }
        let nearest = forward.dot(origin.as_dvec3() - eye)
            + f64::from(edge) * forward.min(DVec3::ZERO).element_sum();
        minimum = minimum.min(nearest * METERS_PER_VOXEL);
    }
    if minimum <= 0.025 + 1e-5 {
        return Err(format!(
            "fixed-camera backface cull not applicable: min proxy forward={minimum} m"
        )
        .into());
    }
    println!(
        "cull_gate camera=fixed_gate near_m=0.025 min_proxy_forward_m={minimum:.9} proxies_crossing_near=0"
    );
    Ok(())
}

pub struct Probe {
    pipeline: wgpu::RenderPipeline,
    resident: draw::ResidentTree,
    camera: draw::TreeView,
    aux: Option<wgpu::Buffer>,
    count: bool,
}
impl Probe {
    pub fn new(
        g: &OffscreenDevice,
        source: &ModelVersion,
        mode: &str,
        reference: &check::Pixels,
    ) -> Result<Self> {
        let c = fixture::CAP;
        let cap = ArenaBytes {
            node: c.node,
            brick: c.brick,
            proxy: c.proxy,
        };
        let img = TreeImage::compile(source, &BuildConfig::default(), cap)
            .map_err(|e| format!("frozen image compile: {e:?}"))?;
        let s = img.stats();
        assert_eq!(s.revision, source.version());
        if mode == "cull" {
            cull_gate(&img)?;
        }
        if mode == "compact" {
            let a = source.aabb().ok_or("empty compact source")?;
            if a.min.min_element() < -128 || a.max.max_element() > 127 {
                return Err(format!("compact coords out of [-128,127]: {a:?}").into());
            }
        }
        let count = counts(mode);
        let words = match mode {
            "counts" | "counts-tight" => vec![0; counters::WORDS],
            "winner" => winner_codes(&img, reference)?,
            "lookup" | "lookup-fast" => variants::aux(mode, source),
            "tight-lookup-fast" | "tight-lookup-fast-next" => variants::aux("lookup-fast", source),
            "face-mask" | "tight-mask" => mask::aux(source),
            _ => Vec::new(),
        };
        let aux_bytes = words.len() * 4;
        let aux = (!words.is_empty()).then(|| {
            g.device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("RCA binding4 outside measurement"),
                    contents: bytemuck::cast_slice(&words),
                    usage: wgpu::BufferUsages::STORAGE
                        | if count {
                            wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC
                        } else {
                            wgpu::BufferUsages::empty()
                        },
                })
        });
        let mut arena =
            draw::TreeArena::new(&g.device, cap).map_err(|e| format!("frozen arena: {e:?}"))?;
        let resident = arena
            .upload(&g.queue, &img)
            .map_err(|e| format!("frozen upload: {e:?}"))?;
        let sub = g
            .queue
            .submit([])
            .ok_or("frozen upload submission failed")?;
        timer::wait(g, sub)?;
        assert_eq!(arena.high_water(), s.bytes);
        let proxies = resident.proxy_count();
        assert_eq!(proxies, s.uniform_nodes + s.mixed_bricks);
        println!(
            "geometry mode={mode} revision={} sectors={} branch_nodes={} uniform_nodes={} mixed_bricks={} proxies={proxies} draws=1 submitted_triangles={} node_bytes={} brick_bytes={} proxy_bytes={} aux_bytes={aux_bytes} aux_source_revision={} winner_source={}",
            s.revision,
            s.sectors,
            s.branch_nodes,
            s.uniform_nodes,
            s.mixed_bricks,
            proxies * 12,
            s.bytes.node,
            s.bytes.brick,
            s.bytes.proxy,
            s.revision,
            if mode == "winner" {
                "native_tree_draw_per_pixel_id_to_frozen_leaf_plus_one_unpriced"
            } else {
                "none"
            }
        );
        let camera = draw::TreeView::perspective(
            RigidPose::default(),
            fixture::eye_grid() * METERS_PER_VOXEL,
            fixture::aim_grid() - fixture::eye_grid(),
            DVec3::Z,
            fixture::fov_y(),
            fixture::W,
            fixture::H,
        )
        .map_err(|e| format!("frozen camera: {e:?}"))?;
        let pipeline = pipeline(&g.device, &shader(mode), mode, aux.is_some());
        Ok(Self {
            pipeline,
            resident,
            camera,
            aux,
            count,
        })
    }
}

fn pipeline(d: &wgpu::Device, src: &str, mode: &str, aux: bool) -> wgpu::RenderPipeline {
    use wgpu::{ShaderStages as S, TextureFormat as F};
    let shader = d.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(mode),
        source: wgpu::ShaderSource::Wgsl(src.into()),
    });
    let entries: [_; 5] = std::array::from_fn(|i| wgpu::BindGroupLayoutEntry {
        binding: i as u32,
        visibility: match i {
            0 | 1 => S::VERTEX_FRAGMENT,
            3 => S::VERTEX,
            _ => S::FRAGMENT,
        },
        ty: wgpu::BindingType::Buffer {
            ty: if i == 0 {
                wgpu::BufferBindingType::Uniform
            } else {
                wgpu::BufferBindingType::Storage {
                    read_only: !(i == 4 && counts(mode)),
                }
            },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    });
    let group = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("RCA frozen tree bindings"),
        entries: &entries[..if aux { 5 } else { 4 }],
    });
    let layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("RCA explicit layout"),
        bind_group_layouts: &[Some(&group)],
        immediate_size: 0,
    });
    let compact = mode == "compact";
    let targets = [
        if compact {
            F::Rgba8Unorm
        } else {
            F::Rgba32Sint
        },
        F::Rgba16Float,
        F::Rgba8Unorm,
    ]
    .map(|format| {
        Some(wgpu::ColorTargetState {
            format,
            blend: None,
            write_mask: wgpu::ColorWrites::ALL,
        })
    });
    d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(mode),
        layout: Some(&layout),
        vertex: wgpu::VertexState {
            module: &shader,
            entry_point: Some("vs"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        primitive: wgpu::PrimitiveState {
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: (mode == "cull").then_some(wgpu::Face::Back),
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: F::Depth32Float,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::Greater),
            stencil: Default::default(),
            bias: Default::default(),
        }),
        multisample: Default::default(),
        fragment: Some(wgpu::FragmentState {
            module: &shader,
            entry_point: Some("fs"),
            compilation_options: Default::default(),
            targets: &targets[..if compact { 3 } else { 2 }],
        }),
        multiview_mask: None,
        cache: None,
    })
}

impl Render for Probe {
    fn counters(&self) -> Option<&wgpu::Buffer> {
        self.aux.as_ref().filter(|_| self.count)
    }
    fn encode(&self, g: &OffscreenDevice, e: &mut wgpu::CommandEncoder, t: &Target) -> Result<()> {
        let group =
            self.resident
                .bind(&g.device, &self.pipeline, &self.camera, self.aux.as_ref())?;
        let (id, n, flags, z) = t.textures();
        let [id, n, z] = [id, n, z].map(|v| v.create_view(&Default::default()));
        let flags = flags.map(|v| v.create_view(&Default::default()));
        let colors = [Some(&id), Some(&n), flags.as_ref()].map(|v| {
            v.map(|view| wgpu::RenderPassColorAttachment {
                view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            })
        });
        let mut p = e.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("RCA original brick draw workload"),
            color_attachments: &colors[..if flags.is_some() { 3 } else { 2 }],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &z,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(0.),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        p.set_pipeline(&self.pipeline);
        p.set_bind_group(0, &group, &[]);
        p.draw(0..36, 0..self.resident.proxy_count());
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn all_composed_pipelines_validate_and_have_the_expected_aux_binding() {
        for &mode in crate::MODES.iter().filter(|&&m| m != "native") {
            let text = super::shader(mode);
            let ir = naga::front::wgsl::parse_str(&text)
                .unwrap_or_else(|e| panic!("{mode}: {}", e.emit_to_string(&text)));
            naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::all(),
            )
            .validate(&ir)
            .unwrap_or_else(|e| panic!("{mode}: {e}"));
            let aux = ir
                .global_variables
                .iter()
                .any(|(_, v)| v.binding.is_some_and(|b| b.group == 0 && b.binding == 4));
            assert_eq!(
                aux,
                matches!(
                    mode,
                    "winner"
                        | "counts"
                        | "counts-tight"
                        | "lookup"
                        | "lookup-fast"
                        | "tight-lookup-fast"
                        | "tight-lookup-fast-next"
                        | "face-mask"
                        | "tight-mask"
                ),
                "{mode}"
            );
        }
    }
}
