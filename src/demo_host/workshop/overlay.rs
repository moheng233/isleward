//! A depth-read-only world pass and a screen-space pass share an instance buffer.
use super::*;
use std::collections::HashMap;
pub(super) type Item = [[f32; 4]; 4];
pub(super) struct Instances {
    data: Vec<Item>,
    first: u32,
    split: u32,
}

// Each xyz lane holds the -/+ neighbour shapes (two exact bytes in an f32).
// Only exchange inputs: the GPU decides whether and where faces touch.
fn link_ghosts(data: &mut [Item], cells: &HashMap<IVec3, usize>) {
    for (&cell, &index) in cells {
        for (axis, step) in [IVec3::X, IVec3::Y, IVec3::Z].into_iter().enumerate() {
            if let Some(&other) = cells.get(&(cell + step)) {
                data[index][3][axis] += data[other][1][3] * 256.;
                data[other][3][axis] += data[index][1][3];
            }
        }
    }
}

pub(super) fn instances(host: &Workshop, preview: Option<Region>, hud: Vec<Item>) -> Instances {
    let cam = &host.camera;
    let mut data = vec![cam.view_projection().unwrap().as_mat4().to_cols_array_2d()];
    let mut ghosts = HashMap::new();
    let bounds = |r: Region, color: [f32; 3], shape: u8, mode: f32, phase: f32| {
        let p = (r.lo.as_dvec3() / 8. - cam.position).as_vec3();
        [
            p.extend(mode).to_array(),
            r.size().as_vec3().extend(shape as f32).to_array(),
            [color[0], color[1], color[2], phase],
            [0.; 4],
        ]
    };
    // [camera][one effect descriptor per modification][coverage][brush][HUD].
    // The descriptors are not drawn. Sparse coverage references its descriptor,
    // never an independent timer, brush material, or live model lookup.
    let effects: Vec<_> = host
        .agenda
        .active()
        .filter_map(|tx| tx.animation(host.tick))
        .collect();
    let first = (1 + effects.len()) as u32;
    data.resize(first as usize, [[0.; 4]; 4]);
    for (i, a) in effects.iter().enumerate() {
        let region = Region {
            lo: a.min,
            hi: a.max,
        };
        let (tint, phase) = match a.action {
            Action::Place => ([0.04, 0.73, 1.], a.progress),
            Action::Dismantle => ([1., 0.37, 0.02], 1. - a.progress),
            Action::Destroy => ([1., 0.03, 0.01], a.flash),
        };
        let mut descriptor = bounds(region, tint, 1, 1., phase);
        descriptor[3][0] = f32::from(a.action == Action::Destroy);
        data[i + 1] = descriptor;
        let shape = |change: &crate::demo::gs0::placement::Change| {
            if change.after.is_air() {
                change.before.shape()
            } else {
                change.after.shape()
            }
        };
        // Only collapse a proven solid box. Neighbour clipping still applies
        // between distinct orders and between live stamps and brush previews.
        let single_box = effects.len() == 1
            && preview.is_none_or(|p| {
                host.brush.tool != Tool::Place
                    || (p.lo.cmpge(region.lo).all() && p.hi.cmple(region.hi).all())
                    || (p.lo - region.hi).max_element() > 1
                    || (region.lo - p.hi).max_element() > 1
            })
            && region.volume() as usize == a.changes.len()
            && a.changes.iter().all(|c| shape(c) == 1);
        if single_box {
            let mut item = bounds(region, [0.; 3], 1, 1., 0.);
            item[3][3] = (i + 1) as f32;
            data.push(item);
        } else {
            for change in a.changes {
                let cell = change.cell;
                ghosts.insert(cell, data.len());
                let mut item = bounds(
                    Region { lo: cell, hi: cell },
                    [0.; 3],
                    shape(change),
                    1.,
                    0.,
                );
                item[3][3] = (i + 1) as f32;
                data.push(item);
            }
        }
    }
    if let Some(area) = preview {
        let place = host.brush.tool == Tool::Place;
        let color = if area.volume() > brush::MAX_CELLS {
            [1., 0.03, 0.02]
        } else if place {
            [0.02, 0.86, 1.]
        } else {
            [1., 0.22, 0.045]
        };
        if place && area.volume() <= brush::MAX_CELLS {
            for cell in area
                .cells()
                .filter(|&c| host.agenda.model.symbol_at(c).is_air() && !host.agenda.reserved(c))
            {
                ghosts.insert(cell, data.len());
                data.push(bounds(
                    Region { lo: cell, hi: cell },
                    MATERIALS[host.brush.material].2,
                    host.brush.symbol().shape(),
                    2.,
                    0.,
                ));
            }
        }
        data.push(bounds(area, color, 1, 3., 0.));
    }
    link_ghosts(&mut data, &ghosts);
    let split = data.len() as u32;
    data.extend(hud);
    Instances { data, first, split }
}

pub(super) struct Overlay {
    world: wgpu::RenderPipeline,
    hud: wgpu::RenderPipeline,
    buffer: wgpu::Buffer,
    bind: wgpu::BindGroup,
    layout: wgpu::BindGroupLayout,
}
impl Overlay {
    fn storage(
        d: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        size: u64,
    ) -> (wgpu::Buffer, wgpu::BindGroup) {
        let label = Some("Workshop instances");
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
        (buffer, bind)
    }
    pub fn new(d: &wgpu::Device, format: wgpu::TextureFormat) -> Self {
        let label = Some("Workshop overlay");
        let shader = d.create_shader_module(wgpu::ShaderModuleDescriptor {
            label,
            source: wgpu::ShaderSource::Wgsl(include_str!("overlay.wgsl").into()),
        });
        let layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label,
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let pl = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label,
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = |vs, fs, world: bool| {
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
                    cull_mode: world.then_some(wgpu::Face::Back),
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: Some(false),
                    depth_compare: Some(if world {
                        wgpu::CompareFunction::GreaterEqual
                    } else {
                        wgpu::CompareFunction::Always
                    }),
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
        let (buffer, bind) = Self::storage(d, &layout, 256 * 1024);
        Self {
            world: pipeline("world_vs", "world_fs", true),
            hud: pipeline("hud_vs", "hud_fs", false),
            layout,
            buffer,
            bind,
        }
    }
    pub fn draw(
        &mut self,
        d: &wgpu::Device,
        q: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        view: &wgpu::TextureView,
        g: &GBuffer,
        instances: Instances,
    ) {
        let Instances { data, first, split } = instances;
        let bytes: Vec<_> = data
            .iter()
            .flatten()
            .flatten()
            .flat_map(|f| f.to_ne_bytes())
            .collect();
        if self.buffer.size() < bytes.len() as u64 {
            (self.buffer, self.bind) =
                Self::storage(d, &self.layout, bytes.len().next_power_of_two() as u64);
        }
        q.write_buffer(&self.buffer, 0, &bytes);
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("Workshop selection"),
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
            timestamp_writes: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&self.world);
        pass.set_bind_group(0, &self.bind, &[]);
        if split > first {
            pass.draw(0..36, first..split);
        }
        pass.set_pipeline(&self.hud);
        pass.draw(0..6, split..data.len() as u32);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn neighbours_are_reciprocal_and_keep_missing_and_partial_shapes() {
        let mut data = vec![[[0.; 4]; 4]; 8];
        let p = IVec3::new(-1, -32, 7);
        let mut cells = HashMap::from([(p, 1)]);
        data[1][1][3] = 1.;
        for (i, step) in [IVec3::X, IVec3::Y, IVec3::Z].into_iter().enumerate() {
            cells.insert(p - step, 2 + i);
            cells.insert(p + step, 5 + i);
            data[2 + i][1][3] = 1.;
            data[5 + i][1][3] = (23 + i) as f32;
        }
        link_ghosts(&mut data, &cells);
        for i in 0..3 {
            assert_eq!(data[1][3][i], 1. + 256. * (23 + i) as f32);
            assert_eq!(data[2 + i][3][i], 256.);
            assert_eq!(data[5 + i][3][i], 1.);
            assert_eq!(data[2 + i][3][(i + 1) % 3], 0.);
        }
    }
}
