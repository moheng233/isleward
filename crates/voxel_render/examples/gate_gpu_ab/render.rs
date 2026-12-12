//! 两条产品绘制的薄包装；不提供替代 shader、材质、分辨率或轻量化 target。
use std::sync::Arc;

use super::{Result, SLOTS, fixture, timer};
use bootstarp_render::{
    OffscreenDevice,
    scene::{LogicalEntityId, RenderHandle, RigidPose},
};
use glam::{DMat4, DVec3};
use voxel::ModelVersion;
use voxel_render::{
    gpu::{
        GBuffer,
        scene::SceneRenderer,
        tree64::{DiagnosticTarget, ResidentTree, TreeArena, TreeDraw, TreeImage, TreeView},
    },
    scene::{BuildConfig, VoxelScene},
};

pub trait Path {
    fn prepare(&mut self, _gpu: &OffscreenDevice) -> Result<()> {
        Ok(())
    }
    fn encode(
        &self,
        gpu: &OffscreenDevice,
        enc: &mut wgpu::CommandEncoder,
        slot: usize,
    ) -> Result<()>;
    fn after_submit(&mut self, _queue: &wgpu::Queue) {}
    fn textures(&self, slot: usize) -> (&wgpu::Texture, &wgpu::Texture);
}

pub fn create(
    gpu: &OffscreenDevice,
    source: &Arc<ModelVersion>,
    mesh: bool,
) -> Result<Box<dyn Path>> {
    if mesh {
        Ok(Box::new(Mesh::new(gpu, source)?))
    } else {
        Ok(Box::new(Tree::new(gpu, source)?))
    }
}

struct Mesh {
    scene: VoxelScene,
    entity: RenderHandle,
    renderer: SceneRenderer,
    targets: [GBuffer; SLOTS],
    view: (DVec3, DMat4),
    visible: usize,
}
impl Mesh {
    fn new(gpu: &OffscreenDevice, source: &Arc<ModelVersion>) -> Result<Self> {
        let config = BuildConfig::default();
        let mut scene = VoxelScene::default();
        scene
            .set_build_config(config)
            .map_err(|e| format!("mesh config: {e:?}"))?;
        let entity = scene
            .register(LogicalEntityId(64), RigidPose::default())
            .map_err(|e| format!("mesh register: {e:?}"))?;
        let request = scene
            .content_request(entity, Arc::clone(source))
            .map_err(|e| format!("mesh content_request: {e:?}"))?
            .ok_or("mesh content_request missing")?;
        assert_eq!(request.inputs.config(), config);
        assert!(
            request
                .inputs
                .inputs()
                .all(|input| Arc::ptr_eq(input.snapshot(), source))
        );
        let mesh = scene
            .build(&request)
            .map_err(|e| format!("mesh build: {e:?}"))?;
        assert_eq!(mesh.revision, source.version());
        let handle = scene
            .publish(mesh)
            .map_err(|e| format!("mesh publish: {e:?}"))?;
        let view = fixture::mesh_camera();
        let mut renderer = SceneRenderer::new(&gpu.device);
        // 真实完成 flush → after_submit → wait → 下一次 prepare 的 residency 激活；
        // 绝不把只有 CPU publication 或第一轮 enqueue 的状态当成可绘制网格。
        let mut total_uploaded = 0;
        let mut activation_prepares = 0;
        loop {
            renderer
                .prepare(&gpu.device, &gpu.queue, &scene, &[entity], view.0, view.1)
                .map_err(|e| format!("mesh activation: {e:?}"))?;
            let stats = renderer.stats();
            activation_prepares += 1;
            total_uploaded += stats.uploaded_bytes_this_frame;
            if stats.blocked_entities != 0 || activation_prepares > 32 {
                return Err(format!(
                    "mesh activation stalled: {stats:?}; block={:?}",
                    renderer.last_block(entity)
                )
                .into());
            }
            let sub = gpu
                .queue
                .submit([])
                .ok_or("mesh upload submission failed")?;
            renderer.after_submit(&gpu.queue);
            timer::wait(gpu, sub)?;
            if stats.pending_entities == 0 {
                break;
            }
        }
        let stats = renderer.stats();
        let geometry = scene
            .geometry(handle)
            .ok_or("mesh geometry not published")?;
        let (mut rects, mut vertices, mut indices, mut draws) = (0, 0, 0, 0);
        for cell in geometry.cells.iter() {
            assert_eq!(
                renderer.active_cell_revision(entity, cell.cell),
                Some(source.version())
            );
            if renderer.cell_is_visible(entity, cell.cell) {
                rects += cell.rects.len();
                vertices += cell.template.vertices.len();
                indices += cell.template.indices.len();
                draws += usize::from(!cell.rects.is_empty())
                    + usize::from(!cell.template.indices.is_empty());
            }
        }
        assert!(draws > 0 && stats.visible_cells > 0 && total_uploaded > 0);
        assert_eq!(stats.active_cells, geometry.cells.len());
        println!(
            "geometry path=mesh cells={} visible_cells={} draws={draws} rectangles={rects} template_vertices={vertices} template_indices={indices} submitted_triangles={} active_geometry_bytes={} resident_uniform_bytes={} arena_capacity_bytes={} activation_upload_bytes={total_uploaded} activation_prepares={activation_prepares}",
            stats.active_cells,
            stats.visible_cells,
            rects * 2 + indices / 3,
            stats.active_bytes,
            stats.resident_uniform_bytes,
            stats.arena_bytes
        );
        Ok(Self {
            scene,
            entity,
            renderer,
            targets: std::array::from_fn(|_| GBuffer::new(&gpu.device, fixture::W, fixture::H)),
            view,
            visible: stats.visible_cells,
        })
    }
}
impl Path for Mesh {
    fn prepare(&mut self, gpu: &OffscreenDevice) -> Result<()> {
        self.renderer
            .prepare(
                &gpu.device,
                &gpu.queue,
                &self.scene,
                &[self.entity],
                self.view.0,
                self.view.1,
            )
            .map_err(|e| format!("mesh steady prepare: {e:?}"))?;
        let s = self.renderer.stats();
        if s.pending_entities != 0
            || s.blocked_entities != 0
            || s.visible_cells != self.visible
            || s.uploaded_bytes_this_frame != 0
            || s.uniform_bytes_this_frame != 0
        {
            return Err(format!("mesh is not in fixed-view steady state: {s:?}").into());
        }
        Ok(())
    }
    fn encode(
        &self,
        _gpu: &OffscreenDevice,
        enc: &mut wgpu::CommandEncoder,
        slot: usize,
    ) -> Result<()> {
        self.renderer.draw(enc, &self.targets[slot]);
        Ok(())
    }
    fn after_submit(&mut self, queue: &wgpu::Queue) {
        self.renderer.after_submit(queue);
    }
    fn textures(&self, slot: usize) -> (&wgpu::Texture, &wgpu::Texture) {
        let target = &self.targets[slot];
        (target.color_textures()[0], target.depth_view().texture())
    }
}

struct Tree {
    renderer: TreeDraw,
    resident: ResidentTree,
    targets: [DiagnosticTarget; SLOTS],
    camera: TreeView,
}
impl Tree {
    fn new(gpu: &OffscreenDevice, source: &Arc<ModelVersion>) -> Result<Self> {
        let image = TreeImage::compile(source, &BuildConfig::default(), fixture::CAP)
            .map_err(|e| format!("tree compile: {e:?}"))?;
        let s = image.stats();
        assert_eq!(s.revision, source.version());
        let mut arena =
            TreeArena::new(&gpu.device, fixture::CAP).map_err(|e| format!("tree arena: {e:?}"))?;
        let resident = arena
            .upload(&gpu.queue, &image)
            .map_err(|e| format!("tree upload: {e:?}"))?;
        let sub = gpu
            .queue
            .submit([])
            .ok_or("tree upload submission failed")?;
        timer::wait(gpu, sub)?;
        assert_eq!(arena.high_water(), s.bytes);
        let proxies = u64::from(s.uniform_nodes + s.mixed_bricks);
        assert_eq!(proxies * 8, s.bytes.proxy);
        assert!(proxies > 0);
        let cap = arena.capacity();
        println!(
            "geometry path=tree sectors={} branch_nodes={} uniform_nodes={} mixed_bricks={} proxies={proxies} draws=1 submitted_triangles={} node_bytes={} brick_bytes={} proxy_bytes={} active_geometry_bytes={} arena_capacity_bytes={}",
            s.sectors,
            s.branch_nodes,
            s.uniform_nodes,
            s.mixed_bricks,
            proxies * 12,
            s.bytes.node,
            s.bytes.brick,
            s.bytes.proxy,
            s.bytes.node + s.bytes.brick + s.bytes.proxy,
            cap.node + cap.brick + cap.proxy
        );
        let target = || {
            DiagnosticTarget::new(&gpu.device, fixture::W, fixture::H)
                .map_err(|e| format!("tree target: {e:?}"))
        };
        Ok(Self {
            renderer: TreeDraw::new(&gpu.device),
            resident,
            targets: [target()?, target()?],
            camera: fixture::tree_view(),
        })
    }
}
impl Path for Tree {
    fn encode(
        &self,
        gpu: &OffscreenDevice,
        enc: &mut wgpu::CommandEncoder,
        slot: usize,
    ) -> Result<()> {
        self.renderer
            .encode(
                &gpu.device,
                enc,
                &self.resident,
                &self.camera,
                &self.targets[slot],
            )
            .map_err(|e| format!("tree encode: {e:?}").into())
    }
    fn textures(&self, slot: usize) -> (&wgpu::Texture, &wgpu::Texture) {
        let [id, _, depth] = self.targets[slot].textures();
        (id, depth)
    }
}
