use super::{Model, Orbit, wgpu};
use bootstarp_render::model::ModelInstance;
use std::collections::HashMap;
use wgpu::{Extent3d, TextureUsages as Usage, TextureView};

pub(super) fn attachment(
    device: &wgpu::Device,
    size: Extent3d,
    format: wgpu::TextureFormat,
    usage: Usage,
) -> TextureView {
    device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some("bootstarp_ui.model"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: Usage::RENDER_ATTACHMENT | usage,
            view_formats: &[],
            texture_binding_view_dimension: None,
        })
        .create_view(&Default::default())
}

pub(super) struct Draw<'a> {
    pub camera: &'a ModelInstance,
    pub orbit: Orbit,
    pub color: &'a TextureView,
}

#[derive(Default)]
pub(super) struct Targets(HashMap<Extent3d, Target>);

struct Target {
    depth: TextureView,
    sheet: Option<TextureView>,
    used: bool,
}

impl Targets {
    pub fn trim(&mut self) {
        self.0.retain(|_, target| std::mem::take(&mut target.used));
    }

    pub fn encode(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        size: Extent3d,
        mut draws: &[Draw<'_>],
    ) {
        // 限制临时附件的面积，避免大预览或高 DPI 放大峰值显存。
        let limit = device.limits().max_texture_dimension_2d.min(2048);
        let capacity = limit / size.width.max(size.height);
        while !draws.is_empty() {
            let side = match (draws.len(), capacity) {
                (16.., 4..) => 4,
                (4.., 2..) => 2,
                _ => 1,
            };
            let (cells, rest) = draws.split_at((side * side) as usize);
            draws = rest;
            let extent = Extent3d {
                width: size.width * side,
                height: size.height * side,
                ..size
            };
            let target = self.0.entry(extent).or_insert_with(|| Target {
                depth: attachment(device, extent, Model::DEPTH, Usage::empty()),
                sheet: None,
                used: true,
            });
            target.used = true;
            let color = if side == 1 {
                cells[0].color
            } else {
                target.sheet.get_or_insert_with(|| {
                    attachment(device, extent, Model::COLOR, Usage::COPY_SRC)
                })
            };
            encode_cells(queue, encoder, size, color, &target.depth, side, cells);
        }
    }
}

fn encode_cells(
    queue: &wgpu::Queue,
    encoder: &mut wgpu::CommandEncoder,
    size: Extent3d,
    color: &TextureView,
    depth: &TextureView,
    side: u32,
    cells: &[Draw<'_>],
) {
    let origin = |i: usize| wgpu::Origin3d {
        x: (i as u32 % side) * size.width,
        y: (i as u32 / side) * size.height,
        z: 0,
    };
    let aspect = f64::from(size.width) / f64::from(size.height);
    {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("bootstarp_ui.model"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: color,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: depth,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(0.),
                    store: wgpu::StoreOp::Discard,
                }),
                stencil_ops: None,
            }),
            ..Default::default()
        });
        for (i, cell) in cells.iter().enumerate() {
            if side > 1 {
                let wgpu::Origin3d { x, y, .. } = origin(i);
                pass.set_viewport(
                    x as f32,
                    y as f32,
                    size.width as f32,
                    size.height as f32,
                    0.,
                    1.,
                );
                pass.set_scissor_rect(x, y, size.width, size.height);
            }
            cell.camera.draw(queue, &mut pass, cell.orbit, aspect);
        }
    }
    // 每格独立持有成图，单格更新或淘汰无需重画整张图集。
    if side > 1 {
        for (i, cell) in cells.iter().enumerate() {
            let mut src = color.texture().as_image_copy();
            src.origin = origin(i);
            encoder.copy_texture_to_texture(src, cell.color.texture().as_image_copy(), size);
        }
    }
}
