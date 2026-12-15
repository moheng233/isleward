//! GPU 表面编译器及其独立校验工具。

#[cfg(test)]
pub mod decode;
#[cfg(test)]
pub mod dirty;
#[cfg(test)]
pub mod edges;
pub mod halo;
pub mod material;
pub mod mesh;
#[cfg(test)]
pub mod pages;

#[cfg(test)]
mod mesh_tests;

#[cfg(test)]
mod tests {
    use super::{dirty, edges, material};
    use voxel::{I3, ModelVersion, Symbol, VoxelModel};

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn fragmented_batch_can_retry_after_retirement() {
        use super::pages::{PagePool, PageRequest, ReserveError, SubmissionKind};
        use crate::gpu::test_support::headless::HeadlessContext;
        let ctx = HeadlessContext::create().unwrap();
        let mut pool = PagePool::new(&ctx.device, &ctx.queue, &[6, 1], 2).unwrap();
        let pair = PageRequest { bank: 0, units: 2 };
        let mut live = pool
            .reserve(&[pair; 3])
            .unwrap()
            .submit(SubmissionKind::Upload, [], &mut vec![])
            .unwrap()
            .allocations;
        let mut sides = vec![live.remove(2), live.remove(0)];
        let retire = |pool: &mut PagePool, pages: &mut Vec<_>| {
            let submission = pool
                .reserve(&[])
                .unwrap()
                .submit(SubmissionKind::Frame, [], pages)
                .unwrap();
            ctx.device
                .poll(wgpu::PollType::Wait {
                    submission_index: Some(submission.ticket.index().clone()),
                    timeout: Some(std::time::Duration::from_secs(10)),
                })
                .unwrap();
            for _ in 0..2 {
                let _frame = pool
                    .reserve(&[])
                    .unwrap()
                    .submit(SubmissionKind::Frame, [], pages)
                    .unwrap();
            }
            pool.reclaim().unwrap()
        };
        assert_eq!(retire(&mut pool, &mut sides), 2);
        let usage = pool.bank_usage(0).unwrap();
        assert_eq!((usage.free_units, usage.largest_free_extent), (4, 2));
        let large = PageRequest { bank: 0, units: 4 };
        let batch = [PageRequest { bank: 1, units: 1 }, large];
        assert!(
            matches!(pool.reserve(&batch), Err(ReserveError::NoContiguousSpace(r)) if r == large)
        );
        assert_eq!(pool.bank_usage(1).unwrap().free_units, 1);
        assert_eq!(retire(&mut pool, &mut live), 1);
        let retry = pool.reserve(&batch).unwrap();
        assert_eq!(retry.extents().nth(1).unwrap().start, 0);
    }

    #[test]
    fn diagonal_node_needs_new_cuts_even_when_outside_face_neighbors() {
        use edges::{
            ChunkKey, ChunkUpdate, Domain, EdgeIndex, Input, Primitive, PrimitiveKey, Shape,
        };
        let domain = Domain { asset: 7, lod: 0 };
        // 两块只共用 y=z=16 的棱，新增单位面的两个端点落在旧长边内部。
        let quad = |source, dir, width| Input {
            local: 0,
            primitive: Primitive {
                source,
                shape: Shape::Quad {
                    dir,
                    width,
                    height: 1,
                },
            },
        };
        let long = ChunkUpdate {
            owner: ChunkKey {
                domain,
                at: [0, 1, 1],
            },
            primitives: &[quad([0, 15, 15], 5, 8)],
        };
        let added = ChunkUpdate {
            owner: ChunkKey {
                domain,
                at: [0, 2, 2],
            },
            primitives: &[quad([3, 16, 16], 4, 1)],
        };
        let candidates = dirty::affected(&[I3::new(0, 16, 16)]);
        assert!(!candidates.node16.contains(&[0, 0, 0]));
        let key = PrimitiveKey {
            owner: long.owner,
            local: 0,
        };
        let mut index = EdgeIndex::from_chunks(&[long]).unwrap();
        let update = index.replace_chunks(&[added]).unwrap();
        assert_eq!(update.masks_changed, [key]);
        assert!(update.dirty_owners.contains(&long.owner));
        let full = EdgeIndex::from_chunks(&[long, added]).unwrap();
        assert_eq!(index.triangulation(key), full.triangulation(key));
        assert_eq!(index.triangulation(key).unwrap().triangle_count(), 4);
    }

    #[test]
    fn boundary_repaint_keeps_old_snapshot_and_invalidates_uniform_color() {
        let mut model = VoxelModel::empty();
        let cells = [I3::new(-2, 1, 1), I3::new(-1, 1, 1)];
        let mut edit = model.begin_edit();
        for cell in cells {
            edit.set(cell, Symbol::from_geometry(1, 0)).unwrap();
        }
        edit.publish();
        let original = model.snapshot();
        let color = |snapshot: &ModelVersion, word| {
            material::recolor(word, cells.map(|cell| snapshot.symbol_at(cell)))
        };
        let word = color(&original, 123);
        assert_eq!(material::summary(word), Some(0));
        let mut edit = model.begin_edit();
        edit.set(cells[1], Symbol::from_geometry(1, 255)).unwrap();
        edit.publish();
        let mixed = model.snapshot();
        let delta = dirty::diff_bricks(&original, &mixed).unwrap();
        let affected = dirty::affected(&delta.changed_origins);
        assert_eq!(affected.changed_chunks, [[-1, 0, 0]]);
        assert!(affected.node16.contains(&[0, 0, 0]));
        let cleared = color(&mixed, word);
        assert_eq!(cleared, 123);
        let mut edit = model.begin_edit();
        edit.set(cells[0], Symbol::from_geometry(1, 255)).unwrap();
        edit.publish();
        assert_eq!(
            material::summary(color(&model.snapshot(), cleared)),
            Some(255)
        );
        assert_eq!(color(&original, cleared), word);
        assert_eq!(color(&mixed, word), cleared);
    }
}
