use std::sync::Arc;

use bootstarp_render::scene::{LogicalEntityId, RenderHandle, RigidPose};
use glam::{DVec3, IVec3};
use voxel::ModelVersion;

use super::{
    super::{DiagnosticTarget, ResidentTree, TreeDraw, TreeView},
    reference::{Sample, classify},
};
use crate::{
    gpu::{GBuffer, scene::SceneRenderer, test_support::headless::HeadlessContext},
    scene::{BuildConfig, VoxelScene},
};

/// The original CPU MeshCell builder → original GPU residency → original rect
/// + template pipelines. No B artifacts, converted triangles or fake GBuffer.
pub(super) struct MeshFrame {
    scene: VoxelScene,
    entity: RenderHandle,
    renderer: SceneRenderer,
}

impl MeshFrame {
    pub fn new(ctx: &HeadlessContext, snapshot: &Arc<ModelVersion>, config: BuildConfig) -> Self {
        let mut scene = VoxelScene::default();
        scene.set_build_config(config).unwrap();
        let entity = scene
            .register(LogicalEntityId(64), RigidPose::default())
            .unwrap();
        let request = scene
            .content_request(entity, Arc::clone(snapshot))
            .unwrap()
            .unwrap();
        assert_eq!(request.inputs.config(), config);
        for input in request.inputs.inputs() {
            assert!(Arc::ptr_eq(input.snapshot(), snapshot));
        }
        let mesh = scene.build(&request).unwrap();
        assert_eq!(mesh.revision, snapshot.version());
        scene.publish(mesh).unwrap();
        Self {
            scene,
            entity,
            renderer: SceneRenderer::new(&ctx.device),
        }
    }

    pub fn read(
        &mut self,
        ctx: &HeadlessContext,
        cam: &TreeView,
        size: [u32; 2],
    ) -> Vec<Option<Sample>> {
        self.scene
            .instances
            .update_pose(self.entity, cam.pose)
            .unwrap();
        for _ in 0..8 {
            self.renderer
                .prepare(
                    &ctx.device,
                    &ctx.queue,
                    &self.scene,
                    &[self.entity],
                    cam.eye,
                    cam.world_vp,
                )
                .unwrap();
            assert_eq!(
                self.renderer.stats().blocked_entities,
                0,
                "MeshCell admission"
            );
            if self.renderer.stats().pending_entities == 0 {
                break;
            }
            ctx.queue.submit([]);
            self.renderer.after_submit(&ctx.queue);
            ctx.device
                .poll(wgpu::PollType::wait_indefinitely())
                .unwrap();
        }
        assert_eq!(
            self.renderer.stats().pending_entities,
            0,
            "MeshCell not resident"
        );
        let gb = GBuffer::new(&ctx.device, size[0], size[1]);
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        self.renderer.draw(&mut encoder, &gb);
        ctx.queue.submit([encoder.finish()]);
        self.renderer.after_submit(&ctx.queue);
        let albedo = ctx
            .read_back_texture(gb.color_textures()[0], gb.size(), 4)
            .unwrap();
        let normals = ctx
            .read_back_texture(gb.color_textures()[1], gb.size(), 8)
            .unwrap();
        let depths = ctx
            .read_back_texture(gb.depth_view().texture(), gb.size(), 4)
            .unwrap();
        (0..albedo.len() / 4)
            .map(|i| {
                let depth = read_depth(&depths, i);
                let world = read_normal(&normals, i);
                if depth == 0. {
                    assert_eq!(world, DVec3::ZERO);
                    return None;
                }
                let local = cam.pose.rotation().conjugate() * world;
                Some(Sample {
                    depth,
                    material: albedo[4 * i + 3],
                    face: classify(local),
                    normal: local,
                    voxel: None,
                })
            })
            .collect()
    }
}

pub(super) fn read_tree(
    ctx: &HeadlessContext,
    pipeline: &TreeDraw,
    image: &ResidentTree,
    cam: &TreeView,
    size: [u32; 2],
) -> Vec<Option<Sample>> {
    let target = DiagnosticTarget::new(&ctx.device, size[0], size[1]).unwrap();
    let mut encoder = ctx.device.create_command_encoder(&Default::default());
    pipeline
        .encode(&ctx.device, &mut encoder, image, cam, &target)
        .unwrap();
    ctx.queue.submit([encoder.finish()]);
    let extent = target.id.size();
    let ids = ctx.read_back_texture(&target.id, extent, 16).unwrap();
    let normals = ctx.read_back_texture(&target.normal, extent, 8).unwrap();
    let depths = ctx.read_back_texture(&target.depth, extent, 4).unwrap();
    ids.as_chunks::<16>()
        .0
        .iter()
        .enumerate()
        .map(|(i, id)| {
            let [x, y, z, tag] = id
                .as_chunks::<4>()
                .0
                .try_into()
                .map(|v: &[[u8; 4]; 4]| v.map(i32::from_le_bytes))
                .unwrap();
            let depth = read_depth(&depths, i);
            let normal = read_normal(&normals, i);
            if tag == 0 {
                assert_eq!((depth, normal), (0., DVec3::ZERO));
                return None;
            }
            assert!(tag & 0x10000 != 0 && tag & !0x1ff0f == 0 && depth > 0.);
            Some(Sample {
                depth,
                material: ((tag >> 8) & 255) as u8,
                face: (tag & 15) as u8,
                normal,
                voxel: Some(IVec3::new(x, y, z)),
            })
        })
        .collect()
}

fn read_depth(bytes: &[u8], i: usize) -> f64 {
    let d = f32::from_le_bytes(bytes[4 * i..4 * i + 4].try_into().unwrap());
    assert!(d.is_finite() && (0.0..=1.0).contains(&d));
    f64::from(d)
}

fn read_normal(bytes: &[u8], i: usize) -> DVec3 {
    DVec3::from_array(std::array::from_fn(|j| {
        let k = i * 8 + 2 * j;
        let h = u16::from_le_bytes([bytes[k], bytes[k + 1]]);
        let s = if h >> 15 != 0 { -1. } else { 1. };
        let e = i32::from((h >> 10) & 31);
        let m = f64::from(h & 1023);
        assert_ne!(e, 31, "nonfinite normal attachment");
        if e == 0 {
            s * m * 2.0f64.powi(-24)
        } else {
            s * (1. + m / 1024.) * 2.0f64.powi(e - 15)
        }
    }))
}
