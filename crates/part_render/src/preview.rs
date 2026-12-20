use crate::{
    GBUFFER_FORMAT_DEPTH, Instance, Instances, Mesh, PieceEncoding, PieceTransform, Target,
    create_pipeline, draw_mesh, palette_layout,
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
        if encoding.is_some() && !Instances::supports_segmented(device) {
            return None;
        }
        let palette = encoding.map(|encoding| (encoding, palette_layout(device, encoding)));
        let mut layouts = vec![Some(parent_layout)];
        if let Some((_, layout)) = &palette {
            layouts.push(Some(layout));
        }
        let pipeline = create_pipeline(device, &layouts, encoding, Target::Preview);
        Some(Self { pipeline, palette })
    }

    pub fn instances(
        &self,
        device: &wgpu::Device,
        instance: &Instance,
        pieces: Option<(u32, &[PieceTransform])>,
    ) -> Result<Instances, String> {
        let data = std::slice::from_ref(instance);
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
