use crate::{Camera, OverlayFrame, hud::MaskCursor, parts::GhostView, preview::Guides};
use bootstarp_render::{
    BootError, GameResult,
    profile::{GpuBatch, Pass},
};
use glam::DMat4;
use render_view::GBuffer;
use std::{fmt::Write, ops::Range, sync::OnceLock};
use voxel::{SHAPE_COUNT, Shape, ShapeKind, geometry_frame, geometry_kind};
use voxel_render::gpu::material;

pub(crate) type Item = [[f32; 4]; 4];

fn shader_source() -> &'static str {
    static SOURCE: OnceLock<String> = OnceLock::new();
    SOURCE.get_or_init(|| {
        // Metal rejects global constructors for arrays of structs containing matrices.
        let mut source = format!(
            "const CUBE = {}.;\nconst RAMP = {}.;\nconst OUTER = {}.;\nconst PLANES = array<vec4f,{}>(\n",
            ShapeKind::Cube as u8, ShapeKind::Ramp as u8, ShapeKind::OuterCorner as u8, 2 * SHAPE_COUNT
        );
        for shape in std::iter::once(Shape::Air).chain(Shape::solids()) {
            let kind = geometry_kind(shape) as u8;
            let [x, y, z] = geometry_frame(shape).axes();
            for axis in [x, y] {
                let [a, b, c] = std::array::from_fn(|i| axis[i] + z[i]);
                writeln!(source, "  vec4f({a},{b},{c},{kind}),").unwrap();
            }
        }
        source.push_str(");\n");
        material::append_shader(&mut source);
        source.push_str(include_str!("voxel.wgsl"));
        source.push_str(include_str!("overlay.wgsl"));
        source.push_str(include_str!("grid.wgsl"));
        source.push_str(include_str!("guides.wgsl"));
        source
    })
}

pub(crate) struct Overlay {
    grid: wgpu::RenderPipeline,
    grid_index: Option<u32>,
    world: wgpu::RenderPipeline,
    guides: Guides,
    hidden: wgpu::RenderPipeline,
    visible: wgpu::RenderPipeline,
    hud: wgpu::RenderPipeline,
    masks: Storage,
    cursor: MaskCursor,
    data: Vec<Item>,
    world_draws: Vec<(usize, Range<u32>)>,
    split: u32,
    instances: Vec<Storage>,
    layout: wgpu::BindGroupLayout,
}
struct Storage {
    buffer: wgpu::Buffer,
    bind: wgpu::BindGroup,
}

fn binding_limit(d: &wgpu::Device) -> u64 {
    let limits = d.limits();
    limits
        .max_storage_buffer_binding_size
        .min(limits.max_buffer_size)
}

// One parent matrix and the ordered animation descriptors precede each draw range.
fn world_pages(
    data: &[Item],
    start: usize,
    range: Range<u32>,
    capacity: usize,
    mut emit: impl FnMut(&[Item], Range<u32>),
) -> GameResult {
    let first = range.start as usize;
    let header = &data[start..first];
    if header.len() >= capacity {
        return Err(BootError::Generic(
            "too many simultaneous construction effects".into(),
        ));
    }
    let mut page = header.to_vec();
    for items in data[first..range.end as usize].chunks(capacity - header.len()) {
        page.truncate(header.len());
        page.extend(items.iter().copied().map(|mut item| {
            item[2][3] = 0.;
            if item[0][3] == 1. {
                item[3][3] -= start as f32;
            }
            item
        }));
        emit(&page, header.len() as u32..page.len() as u32);
    }
    Ok(())
}

impl Storage {
    fn new(d: &wgpu::Device, layout: &wgpu::BindGroupLayout, size: u64) -> Self {
        let label = Some("Voxel overlay storage");
        let buffer = d.create_buffer(&wgpu::BufferDescriptor {
            label,
            size,
            mapped_at_creation: false,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let bind = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label,
            layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: buffer.as_entire_binding(),
            }],
        });
        Self { buffer, bind }
    }
    fn write(
        &mut self,
        d: &wgpu::Device,
        q: &wgpu::Queue,
        layout: &wgpu::BindGroupLayout,
        bytes: &[u8],
        mut start: usize,
    ) {
        if self.buffer.size() < bytes.len() as u64 {
            let size = (bytes.len().next_power_of_two() as u64).min(binding_limit(d));
            *self = Self::new(d, layout, size);
            start = 0;
        }
        if start < bytes.len() {
            q.write_buffer(&self.buffer, start as u64, &bytes[start..]);
        }
    }

    fn write_items(
        &mut self,
        d: &wgpu::Device,
        q: &wgpu::Queue,
        layout: &wgpu::BindGroupLayout,
        items: &[Item],
    ) {
        let bytes: Vec<_> = items
            .iter()
            .flatten()
            .flatten()
            .flat_map(|f| f.to_ne_bytes())
            .collect();
        self.write(d, q, layout, &bytes, 0);
    }
}
impl Overlay {
    pub fn new(d: &wgpu::Device, format: wgpu::TextureFormat) -> Self {
        let label = Some("Voxel overlay");
        let shader = d.create_shader_module(wgpu::ShaderModuleDescriptor {
            label,
            source: wgpu::ShaderSource::Wgsl(shader_source().into()),
        });
        let layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label,
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let material_layout = material::layout(d);
        let pipeline = |vs, fs, depth, cull_mode| {
            let groups = [Some(&layout), Some(&layout), Some(&material_layout)];
            let pl = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label,
                bind_group_layouts: if vs == "hud_vs" {
                    &groups
                } else {
                    &groups[..1]
                },
                immediate_size: 0,
            });
            d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label,
                layout: Some(&pl),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some(vs),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                primitive: wgpu::PrimitiveState {
                    cull_mode,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: Some(false),
                    depth_compare: Some(depth),
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: Default::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some(fs),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format,
                        blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            })
        };
        use wgpu::CompareFunction::{Always, GreaterEqual, Less};
        Self {
            grid: pipeline("grid_vs", "grid_fs", GreaterEqual, None),
            grid_index: None,
            world: pipeline("world_vs", "world_fs", GreaterEqual, Some(wgpu::Face::Back)),
            hud: pipeline("hud_vs", "hud_fs", Always, None),
            guides: Guides::default(),
            hidden: pipeline("guide_vs", "hidden_fs", Less, None),
            visible: pipeline("guide_vs", "visible_fs", GreaterEqual, None),
            masks: Storage::new(d, &layout, 64 * 1024),
            cursor: MaskCursor::default(),
            data: Vec::new(),
            world_draws: Vec::new(),
            split: 0,
            instances: vec![Storage::new(d, &layout, 256 * 1024)],
            layout,
        }
    }
    pub fn upload(
        &mut self,
        d: &wgpu::Device,
        q: &wgpu::Queue,
        camera: &Camera,
        projection: DMat4,
        overlays: OverlayFrame<'_>,
    ) -> GameResult {
        self.data.clear();
        self.world_draws.clear();
        self.grid_index = overlays.grid.map(|grid| {
            let index = self.data.len() as u32;
            self.data
                .push(grid.encode(camera.position, projection, camera.height));
            index
        });
        let capacity = (binding_limit(d) as usize / size_of::<Item>()).min(1 << 24);
        let mut next = 1;
        let mut upload = |data: &mut Vec<Item>, start, range: Range<u32>| -> GameResult {
            if range.is_empty() {
                data.truncate(start);
            } else if data.len() <= capacity / 2 {
                self.world_draws.push((0, range));
            } else {
                world_pages(data, start, range, capacity, |page, draw| {
                    if next == self.instances.len() {
                        self.instances.push(Storage::new(
                            d,
                            &self.layout,
                            size_of_val(page) as u64,
                        ));
                    }
                    self.instances[next].write_items(d, q, &self.layout, page);
                    self.world_draws.push((next, draw));
                    next += 1;
                })?;
                data.truncate(start);
            }
            Ok(())
        };
        for preview in overlays.previews {
            let start = self.data.len();
            let range = preview.encode(camera.position, projection, &mut self.data);
            upload(&mut self.data, start, range)?;
        }
        if let Some(part) = &overlays.part {
            for page in part.shell_pages(capacity) {
                let start = self.data.len();
                let range = page.encode(camera.position, projection, &mut self.data);
                upload(&mut self.data, start, range)?;
            }
        }
        self.instances.truncate(next);
        self.guides = overlays.part.map_or_else(Guides::default, |part| {
            part.encode(
                camera.position,
                projection,
                [camera.width, camera.height],
                &mut self.data,
            )
        });
        self.split = self.data.len() as u32;
        if let Some(hud) = overlays.hud {
            hud.encode(&mut self.data)?;
            if let Some(text) = hud.text {
                let (masks, dirty_from) = self.cursor.advance(text);
                self.masks.write(d, q, &self.layout, masks, dirty_from);
            }
        }
        if self.data.len() > capacity {
            return Err(BootError::Generic(
                "overlay guides exceed storage binding".into(),
            ));
        }
        self.instances[0].write_items(d, q, &self.layout, &self.data);
        Ok(())
    }
    pub fn draw(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        view: &wgpu::TextureView,
        g: &GBuffer,
        materials: &wgpu::BindGroup,
        ghost: Option<&GhostView>,
        gpu: &mut GpuBatch,
    ) {
        let end = self.data.len() as u32;
        if self.grid_index.is_none()
            && ghost.is_none()
            && self.world_draws.is_empty()
            && self.guides.is_empty()
            && end == self.split
        {
            return;
        }
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("Voxel overlays"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: g.depth_view(),
                depth_ops: None,
                stencil_ops: None,
            }),
            occlusion_query_set: None,
            timestamp_writes: gpu.render(Pass::Overlay),
            multiview_mask: None,
        });
        if let Some(index) = self.grid_index {
            pass.set_pipeline(&self.grid);
            pass.set_bind_group(0, &self.instances[0].bind, &[]);
            pass.draw(0..6, index..index + 1);
        }
        if let Some(ghost) = ghost {
            ghost.composite(&mut pass);
        }
        pass.set_pipeline(&self.world);
        for (page, range) in &self.world_draws {
            pass.set_bind_group(0, &self.instances[*page].bind, &[]);
            pass.draw(0..36, range.clone());
        }
        pass.set_bind_group(0, &self.instances[0].bind, &[]);
        if !self.guides.is_empty() {
            for pipeline in [&self.hidden, &self.visible] {
                pass.set_pipeline(pipeline);
                if !self.guides.cells.is_empty() {
                    pass.draw(0..36, self.guides.cells.clone());
                }
                if !self.guides.frames.is_empty() {
                    pass.draw(0..72, self.guides.frames.clone());
                }
            }
            if !self.guides.marker.is_empty() {
                for pipeline in [&self.hidden, &self.visible] {
                    pass.set_pipeline(pipeline);
                    pass.draw(0..6, self.guides.marker.clone());
                }
            }
        }
        if end > self.split {
            pass.set_pipeline(&self.hud);
            pass.set_bind_group(1, &self.masks.bind, &[]);
            pass.set_bind_group(2, materials, &[]);
            pass.draw(0..6, self.split..end);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn oversized_preview_rebases_matrix_and_effects_without_losing_cells() {
        let mut data = vec![[[0.; 4]; 4]; 7];
        data[4][0][0] = 7.;
        data[5][2][1] = 0.3;
        data[6][2][1] = 0.8;
        for i in 0..11 {
            let animated = i < 7;
            let mut item = [[0.; 4]; 4];
            item[0] = [i as f32, 0., 0., if animated { 1. } else { 2. }];
            item[2][3] = 4.;
            item[3] = [
                257.,
                1.,
                0.,
                if animated {
                    if i < 3 { 5. } else { 6. }
                } else {
                    0.
                },
            ];
            data.push(item);
        }
        let mut count = 0;
        world_pages(&data, 4, 7..18, 7, |page, draw| {
            assert!(page.len() <= 7);
            for i in draw {
                let item = page[i as usize];
                assert_eq!(item[0][0], count as f32);
                assert_eq!(page[item[2][3] as usize], data[4]);
                assert_eq!(item[3][..3], [257., 1., 0.]);
                if count < 7 {
                    assert_eq!(
                        page[item[3][3] as usize],
                        data[if count < 3 { 5 } else { 6 }]
                    );
                } else {
                    assert_eq!(item[3][3], 0.);
                }
                count += 1;
            }
        })
        .unwrap();
        assert_eq!(count, 11);
    }
}
