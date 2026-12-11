use std::{fmt, hint::black_box, mem::size_of, sync::Arc, time::Instant};

use bootstarp_render::scene::{LogicalEntityId, RenderHandle, RigidPose};
use voxel::{VoxelModel, surface_ir::RecordWords};
use voxel_render::{
    gpu::{abi::GpuTemplateVertex, entity_buffers::GpuMergeKey},
    scene::{
        BuildCancellation, CELL_EDGE, CellBatchTarget, CellBuildInput, CellBuildPlan,
        CellCommitGroup, CellCoord, CellInvalidation, CellMesher, CellStore, CommitGroupId,
        FullInvalidationReason, KernelStats, MeshArtifact, VoxelScene,
    },
};

use super::{Backend, Clocks, Measurement, Start};

pub(super) struct Mesh {
    scene: VoxelScene,
    entity: RenderHandle,
    // 仅比较地址、不解引用，不保留旧 Arc/Weak、更不延迟旧 Cell 的释放。
    previous: Vec<(CellCoord, *const MeshArtifact)>,
}

impl Default for Mesh {
    fn default() -> Self {
        let mut scene = VoxelScene::default();
        let entity = scene
            .register(LogicalEntityId(1), RigidPose::default())
            .unwrap();
        Self {
            scene,
            entity,
            previous: Vec::new(),
        }
    }
}

#[derive(Default)]
struct Counts {
    cells: usize,
    rects: usize,
    keys: usize,
    vertices: usize,
    indices: usize,
    payload: usize,
    capacity: usize,
}

impl Counts {
    fn add(&mut self, a: &MeshArtifact) {
        self.cells += 1;
        self.rects += a.rects.len();
        self.keys += a.keys.keys.len();
        self.vertices += a.template.vertices.len();
        self.indices += a.template.indices.len();
        assert!(a.template.indices.len().is_multiple_of(3));
        let memory = a.memory();
        self.payload += memory.payload_bytes;
        self.capacity += memory.owned_capacity_bytes;
    }

    // 与 gpu/scene/upload.rs::sizes 的四条 ABI 流一致；不含页内碎片、Uniform 或 GPU 工作。
    fn native(&self) -> usize {
        self.rects * size_of::<RecordWords>()
            + self.keys * size_of::<GpuMergeKey>()
            + self.vertices * size_of::<GpuTemplateVertex>()
            + self.indices * size_of::<u32>()
    }
}

pub(super) struct Detail {
    incremental: bool,
    built: Counts,
    active: Counts,
    retained: usize,
    kernel: KernelStats,
}

impl fmt::Display for Detail {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (a, b, k) = (&self.active, &self.built, self.kernel);
        write!(
            f,
            "method={} built_cells={} retained_cells={} active_cells={} built_rects={} \
            built_template_tri={} built_native_bytes={} rects={} template_tri={} draw_tri={} \
            keys={} template_vertices={} template_indices={} native_bytes={} artifact_payload_bytes={} \
            artifact_capacity_bytes={} sampled_symbols={} plane_passes={} contact_tests={} \
            visible_full_faces={} difference_tri={} non_axis_tri={}",
            if self.incremental {
                "dirty_epoch"
            } else {
                "full_epoch"
            },
            b.cells,
            self.retained,
            a.cells,
            b.rects,
            b.indices / 3,
            b.native(),
            a.rects,
            a.indices / 3,
            a.rects * 2 + a.indices / 3,
            a.keys,
            a.vertices,
            a.indices,
            a.native(),
            a.payload,
            a.capacity,
            k.sampled_symbols,
            k.plane_passes,
            k.contact_tests,
            k.visible_full_faces,
            k.difference_triangles,
            k.non_axis_triangles
        )
    }
}

fn accumulate(total: &mut KernelStats, k: KernelStats) {
    total.sampled_symbols += k.sampled_symbols;
    total.plane_passes += k.plane_passes;
    total.contact_tests += k.contact_tests;
    total.visible_full_faces += k.visible_full_faces;
    total.difference_triangles += k.difference_triangles;
    total.non_axis_triangles += k.non_axis_triangles;
    total.rectangles += k.rectangles;
}

impl Mesh {
    fn cells(&self) -> &CellStore {
        let handle = self
            .scene
            .instances
            .get(self.entity)
            .unwrap()
            .geometry
            .unwrap();
        &self.scene.geometry(handle).unwrap().cells
    }
}

impl Backend for Mesh {
    const NAME: &'static str = "mesh";
    type Detail = Detail;

    fn prepare(
        &mut self,
        model: &VoxelModel,
        from: Option<u64>,
        start: Start,
    ) -> Measurement<Detail> {
        let request = match from {
            None => self.scene.cell_input_batch(self.entity, model),
            Some(revision) => self
                .scene
                .cell_edit_input(self.entity, model, revision, 512),
        }
        .unwrap();
        let captured = Instant::now();
        let inputs: Vec<_> = request.inputs().map(CellBuildInput::into_local).collect();
        let localized = Instant::now();
        let plans: Vec<_> = inputs
            .iter()
            .map(|i| CellBuildPlan::for_input(i).unwrap())
            .collect();
        let planned = Instant::now();
        let mut kernel = KernelStats::default();
        let cancel = BuildCancellation::default();
        let artifacts: Vec<_> = inputs
            .iter()
            .zip(&plans)
            .map(|(input, plan)| {
                // 与前台串行 worker 一样，每 Cell 独占新 scratch；没有跨轮产物或 scratch 命中。
                let mut mesher = CellMesher::default();
                let artifact = mesher
                    .build_bounded(black_box(input), plan, &cancel)
                    .unwrap();
                accumulate(&mut kernel, mesher.stats());
                Arc::new(artifact)
            })
            .collect();
        black_box(&artifacts);
        let built = Instant::now();
        let target = CellBatchTarget::from(&request);
        let group = CellCommitGroup::from_frozen(
            CommitGroupId {
                entity: self.entity,
                sequence: model.version(),
            },
            target.clone(),
            artifacts,
            inputs.iter(),
        )
        .unwrap();
        let handle = self.scene.publish_commit_group(group, model).unwrap();
        self.scene.instances.record_build(self.entity).unwrap();
        self.scene.finish_cell_epoch(&target).unwrap();
        let ready = Instant::now();

        let invalidation_ok = match (from, request.invalidation()) {
            (None, CellInvalidation::Full(FullInvalidationReason::Initial)) => true,
            (Some(rev), CellInvalidation::Cells(_)) => {
                request.baseline().is_some_and(|b| b.revision == rev)
            }
            _ => false,
        };
        drop((inputs, plans, request, cancel));
        let released = Instant::now();

        assert!(invalidation_ok && !target.cells.is_empty());
        assert_eq!(target.revision, model.version());
        let geometry = self.scene.geometry(handle).unwrap();
        assert_eq!(geometry.revision, model.version());
        let mut active = Counts::default();
        for artifact in &geometry.cells {
            active.add(artifact);
        }
        let mut changed = Counts::default();
        for &cell in &target.cells {
            let artifact = self.scene.active_cell(self.entity, cell).unwrap();
            assert_eq!(artifact.identity().revision, model.version());
            changed.add(artifact);
        }
        let mut retained = 0;
        for &(cell, old_address) in &self.previous {
            let current = self.scene.active_cell(self.entity, cell).unwrap();
            let same = std::ptr::eq(old_address, Arc::as_ptr(current));
            if target.cells.contains(&cell) {
                // 新产物全部建好才进入安装；分配时旧产物均尚存活。
                assert!(!same && current.identity().revision == target.revision);
            } else {
                assert!(same && Some(current.identity().revision) == from);
                retained += 1;
            }
        }
        assert_eq!(from.is_some(), !self.previous.is_empty());
        self.previous = geometry
            .cells
            .iter()
            .map(|a| (a.cell, Arc::as_ptr(a)))
            .collect();
        assert!(active.rects > 0 && active.indices > 0 && changed.native() > 0);
        assert_eq!(kernel.rectangles, changed.rects);
        assert_eq!(
            kernel.difference_triangles + kernel.non_axis_triangles,
            changed.indices / 3
        );
        let edge = CELL_EDGE as usize;
        assert_eq!(
            kernel.sampled_symbols,
            (edge.pow(3) + 6 * edge.pow(2)) * changed.cells
        );
        assert_eq!(kernel.contact_tests, 6 * edge.pow(3) * changed.cells);

        Measurement {
            clocks: Clocks {
                start,
                captured,
                localized,
                planned,
                built,
                ready,
                released,
            },
            detail: Detail {
                incremental: from.is_some(),
                built: changed,
                active,
                retained,
                kernel,
            },
        }
    }

    fn check_open_against(&self, full_open: &Self) {
        let (hot, full) = (self.cells(), full_open.cells());
        assert_eq!(hot.len(), full.len());
        for cell in hot {
            let expected = full.lookup(cell.cell).unwrap();
            // 比较完整 CPU 几何；局部无变化者保留旧 revision，不能要求整体身份相等。
            assert!(
                cell.rects == expected.rects
                    && cell.template == expected.template
                    && cell.keys.keys == expected.keys.keys
                    && cell.bounds() == expected.bounds()
                    && cell.material_groups() == expected.material_groups()
                    && cell.clusters() == expected.clusters()
            );
        }
    }
}
