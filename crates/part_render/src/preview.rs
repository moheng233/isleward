use crate::{
    GBUFFER_FORMAT_DEPTH, Instance, Instances, Mesh, PieceEncoding, PieceTransform, Target,
    create_pipeline, draw_mesh, palette_layout, upload,
};

pub struct PreviewPipeline {
    pipeline: wgpu::RenderPipeline,
    palette: Option<(PieceEncoding, wgpu::BindGroupLayout)>,
}

impl PreviewPipeline {
    pub const COLOR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
    pub const DEPTH_FORMAT: wgpu::TextureFormat = GBUFFER_FORMAT_DEPTH;

    pub fn new(
        device: &wgpu::Device,
        parent_layout: &wgpu::BindGroupLayout,
        encoding: Option<PieceEncoding>,
    ) -> Option<Self> {
        Self::create(device, parent_layout, encoding, Target::Preview)
    }

    fn create(
        device: &wgpu::Device,
        parent_layout: &wgpu::BindGroupLayout,
        encoding: Option<PieceEncoding>,
        target: Target,
    ) -> Option<Self> {
        if encoding.is_some() && !Instances::supports_segmented(device) {
            return None;
        }
        let palette = encoding.map(|encoding| (encoding, palette_layout(device, encoding)));
        let mut layouts = vec![Some(parent_layout)];
        if let Some((_, layout)) = &palette {
            layouts.push(Some(layout));
        }
        let pipeline = create_pipeline(device, &layouts, encoding, &target);
        Some(Self { pipeline, palette })
    }

    pub fn instances(
        &self,
        device: &wgpu::Device,
        instance: &Instance,
        pieces: Option<(u32, &[PieceTransform])>,
    ) -> Result<Instances, String> {
        self.upload(device, std::slice::from_ref(instance), pieces)
    }

    pub fn upload(
        &self,
        device: &wgpu::Device,
        data: &[Instance],
        pieces: Option<(u32, &[PieceTransform])>,
    ) -> Result<Instances, String> {
        match (&self.palette, pieces) {
            (None, None) => Instances::new(device, data),
            (Some((encoding, layout)), Some((count, pieces))) => {
                Instances::segmented_with_layout(device, data, count, pieces, *encoding, || layout)
            }
            _ => Err("preview palette does not match the part pipeline".into()),
        }
    }

    pub fn draw(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        parent: &wgpu::BindGroup,
        mesh: &Mesh,
        instances: &Instances,
    ) {
        pass.set_pipeline(&self.pipeline);
        draw_mesh(pass, parent, mesh, instances);
    }
}

#[repr(C)]
#[derive(Clone, Copy, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Scan {
    mode: f32,
    value: f32,
    base: f32,
    inverse_height: f32,
}

impl Scan {
    pub fn sweep(base: f32, height: f32, progress: f32, installing: bool) -> Self {
        Self {
            mode: if installing { 0. } else { 1. },
            value: if installing { progress } else { 1. - progress },
            base,
            inverse_height: height.recip(),
        }
    }

    pub fn flash(intensity: f32) -> Self {
        Self {
            mode: 2.,
            value: intensity,
            base: 0.,
            inverse_height: 1.,
        }
    }
}

pub struct ScanBatch {
    geometry: Instances,
    effects: wgpu::Buffer,
}

impl ScanBatch {
    pub fn update(&self, queue: &wgpu::Queue, scans: &[Scan]) {
        assert_eq!(scans.len(), self.geometry.count as usize);
        queue.write_buffer(&self.effects, 0, bytemuck::cast_slice(scans));
    }
}

pub struct ScanPipeline(PreviewPipeline);

impl ScanPipeline {
    pub fn new(
        device: &wgpu::Device,
        parent_layout: &wgpu::BindGroupLayout,
        encoding: Option<PieceEncoding>,
    ) -> Result<Self, String> {
        let limits = device.limits();
        if limits.max_vertex_buffers < 3
            || limits.max_vertex_attributes < 7
            || limits.max_bind_groups_plus_vertex_buffers < 4 + u32::from(encoding.is_some())
        {
            return Err("device limits do not support the part scan stream".into());
        }
        PreviewPipeline::create(device, parent_layout, encoding, Target::Scan)
            .map(Self)
            .ok_or_else(|| "device limits do not support segmented part scans".into())
    }

    pub fn batch(
        &self,
        device: &wgpu::Device,
        instances: &[Instance],
        pieces: Option<(u32, &[PieceTransform])>,
        scans: &[Scan],
    ) -> Result<ScanBatch, String> {
        if instances.is_empty() || scans.len() != instances.len() {
            return Err("part scan count does not match instances".into());
        }
        let geometry = self.0.upload(device, instances, pieces)?;
        let effects = upload(
            device,
            "Part scans",
            scans,
            wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        );
        Ok(ScanBatch { geometry, effects })
    }

    pub fn draw(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        parent: &wgpu::BindGroup,
        mesh: &Mesh,
        batch: &ScanBatch,
    ) {
        pass.set_vertex_buffer(2, batch.effects.slice(..));
        self.0.draw(pass, parent, mesh, &batch.geometry);
    }
}
