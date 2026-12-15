//! Exercise the same view offscreen: cold build, edit, unchanged frame, removal.
#[path = "common/render.rs"]
mod render;
use bootstarp_render::{GameResult, GraphicsOptions, OffscreenDevice};
use voxel::{I3, Shape, Symbol, VoxelModel};
use voxel_render::camera::Camera;
/// 确定性 LCG（与 voxel 测试同款，免 rand 依赖）。
struct Rng(u32);
impl Rng {
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        self.0
    }
}

fn sym(shape: u8, material: u8) -> Symbol {
    Symbol::from_geometry(shape, material)
}
fn main() -> GameResult {
    bootstarp_render::profile::start();
    let gpu = OffscreenDevice::new_blocking(GraphicsOptions::default())?;
    let (d, q) = (&gpu.device, &gpu.queue);
    let camera = Camera::new(glam::DVec3::ZERO);
    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let output = d
        .create_texture(&wgpu::TextureDescriptor {
            label: Some("Model example"),
            size: wgpu::Extent3d {
                width: camera.width,
                height: camera.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            texture_binding_view_dimension: None,
            view_formats: &[],
        })
        .create_view(&Default::default());
    let mut r = render::Renderer::new(d, format, &camera)?;
    let mut draw = |model: &VoxelModel| -> GameResult<_> {
        r.prepare(d, q, &camera, model)?;
        r.draw(d, q, &camera, &output)?;
        bootstarp_render::profile::frame();
        Ok(r.scene.stats())
    };
    let mut rng = Rng(0x5EED);
    let mut model = VoxelModel::empty();
    // ---- v1：铺一块地面 + 几棵树（确定性强随机） ----
    {
        let mut e = model.begin_edit();
        for x in -40..40 {
            for y in -40..40 {
                if x * x + y * y <= 40 * 40 {
                    e.set(I3::new(x, y, 0), sym(1, 1)).unwrap();
                    e.set(I3::new(x, y, 1), sym(1, 1)).unwrap();
                }
            }
        }
        for _ in 0..6 {
            let tx = (rng.next() % 60) as i32 - 30;
            let ty = (rng.next() % 60) as i32 - 30;
            for dz in 0..6 {
                e.set(I3::new(tx, ty, 2 + dz), sym(1, 5)).unwrap();
            }
            // 树冠：斜坡形状演示（面存在性来自 SHAPES.faces）。
            e.set(I3::new(tx, ty, 8), sym(5, 7)).unwrap(); // RampUpYNeg
            e.set(I3::new(tx + 1, ty, 8), sym(9, 7)).unwrap(); // RampDownYNeg
            e.set(
                I3::new(tx, ty + 1, 8),
                sym(Shape::InnerCornerPosYSpin3.as_u8(), 255),
            )
            .unwrap();
        }
        e.publish();
    }
    let first = draw(&model)?;
    assert!(first.quads > 0 && first.slopes > 0);
    // ---- v2：删除一个方块 + 修改材质 + 加一个远距方块（跨区块） ----
    {
        let mut e = model.begin_edit();
        e.set(I3::new(0, 0, 0), Symbol::AIR).unwrap();
        e.set(I3::new(5, 5, 1), sym(1, 2)).unwrap();
        e.set(I3::new(500, 0, 0), sym(1, 3)).unwrap();
        e.publish();
    }
    let edited = draw(&model)?;
    assert!(edited.compiled_chunks > first.compiled_chunks && edited.pages > first.pages);
    let same = draw(&model)?;
    assert_eq!(same.compiled_chunks, edited.compiled_chunks);
    // ---- 删光（销槽）→ 增量清空 ----
    {
        let mut e = model.begin_edit();
        e.clear_block(I3::new(15, 0, 0)).unwrap(); // 整块清空
        e.set(I3::new(500, 0, 0), Symbol::AIR).unwrap();
        e.publish();
    }
    let last = draw(&model)?;
    assert_eq!(last.pages, first.pages);
    r.finish(d, q);
    d.poll(wgpu::PollType::wait_indefinitely())
        .map_err(|e| bootstarp_render::BootError::Generic(e.to_string()))?;
    println!(
        "model_demo: cold/edit/noop/removal passed, {} pages, {} quads, SSAO={}",
        last.pages, last.quads, r.view.ao_enabled
    );
    Ok(())
}
