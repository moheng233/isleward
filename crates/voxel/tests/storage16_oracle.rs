//! 参照是旧模型里的实体局部坐标，不使用 storage16 的地址、编码及脏集工具。
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use voxel::storage16::{ChunkKind16, Entity16, LeafLayout, Snapshot16};
use voxel::{Aabb, I3, ModelVersion, Shape, Symbol, VoxelModel};

const ENTITY: Entity16 = Entity16 {
    id: 701,
    generation: 9,
};
const LAYOUTS: [LeafLayout; 2] = [LeafLayout::DenseBrickMajor, LeafLayout::SparseBricks];
const SOLID: Symbol = Symbol::new(Shape::Full as u8, 11);
const RECOLOR: Symbol = Symbol::new(Shape::Full as u8, 127);
const RAMP: Symbol = Symbol::new(Shape::RampDownYNeg as u8, 11);

#[derive(Clone, Copy)]
enum Op {
    Set(I3, Symbol),
    Fill(I3, I3, Symbol),
}

fn visit(lo: I3, hi: I3, mut f: impl FnMut(I3)) {
    for z in lo.z..=hi.z {
        for y in lo.y..=hi.y {
            for x in lo.x..=hi.x {
                f(I3::new(x, y, z));
            }
        }
    }
}

fn where16(p: I3) -> ([i32; 3], u64) {
    let c = p.to_array().map(|n| n.div_euclid(16));
    let [x, y, z] = p.to_array().map(|n| n.rem_euclid(16) / 4);
    (c, 1 << (x + 4 * y + 16 * z))
}

// 同一对旧快照比较净内容，不从工作区触碰集合推断 dirty。
fn masks(
    old: &ModelVersion,
    new: &ModelVersion,
    probes: &BTreeSet<[i32; 3]>,
) -> BTreeMap<[i32; 3], u64> {
    let mut expected = BTreeMap::new();
    for &p in probes {
        let p = I3::from_array(p);
        if old.symbol_at(p) != new.symbol_at(p) {
            let (chunk, bit) = where16(p);
            *expected.entry(chunk).or_default() |= bit;
        }
    }
    expected
}

struct Replay {
    legacy: VoxelModel,
    now: [Snapshot16; 2],
    history: Vec<(Arc<ModelVersion>, [Snapshot16; 2])>,
    probes: BTreeSet<[i32; 3]>,
}

impl Replay {
    fn new(legacy: VoxelModel) -> Self {
        let source = legacy.snapshot();
        Self {
            now: LAYOUTS.map(|l| Snapshot16::from_model(ENTITY, l, &source)),
            legacy,
            history: vec![],
            probes: BTreeSet::new(),
        }
    }

    fn step(&mut self, tx: u64, ops: &[Op]) -> BTreeMap<[i32; 3], u64> {
        let before = self.legacy.snapshot();
        let mut edit32 = self.legacy.begin_edit();
        let mut edits = self.now.each_ref().map(|s| s.begin_edit(tx));
        let mut touched = BTreeSet::new();
        for &op in ops {
            let (lo, hi, s) = match op {
                Op::Set(p, s) => {
                    edit32.set(p, s).unwrap();
                    for e in &mut edits {
                        e.set(p, s);
                    }
                    (p, p, s)
                }
                Op::Fill(lo, hi, s) => {
                    edit32.fill(lo, hi, s).unwrap();
                    for e in &mut edits {
                        e.fill(Aabb { min: lo, max: hi }, s);
                    }
                    (lo, hi, s)
                }
            };
            // 包括上一次写过且本次覆盖的值；检查事务读能看到私有工作区。
            for p in [lo, hi] {
                assert_eq!(edit32.get(p), s);
                for e in &edits {
                    assert_eq!(e.get(p), s, "事务 {tx} 内 {p:?}");
                }
            }
            visit(lo, hi, |p| {
                touched.insert(p.to_array());
            });
        }
        edit32.publish();
        let after = self.legacy.snapshot();
        let expected = masks(&before, &after, &touched);
        let versions = &self.now;
        let next = edits.map(|e| e.publish());
        for (index, out) in next.iter().enumerate() {
            let base = versions[index].revision();
            assert_eq!(out.diff.entity.id, ENTITY.id);
            assert_eq!(out.diff.entity.generation, ENTITY.generation);
            assert_eq!(out.diff.transaction_id, tx);
            assert_eq!(
                (out.diff.base_revision, out.diff.target_revision),
                (base, base + u64::from(!expected.is_empty()))
            );
            assert_eq!(out.snapshot.revision(), out.diff.target_revision);
            let got: Vec<_> = out
                .diff
                .chunks
                .iter()
                .map(|d| (d.chunk.to_array(), d.dirty_brick_mask))
                .collect();
            let sorted_oracle: Vec<_> = expected.iter().map(|(&p, &m)| (p, m)).collect();
            assert_eq!(
                got, sorted_oracle,
                "事务 {tx} 布局 {index} 原始顺序/净变化/去重有误"
            );
            for &p in &touched {
                let p = I3::from_array(p);
                assert_eq!(out.snapshot.get(p), after.symbol_at(p), "事务 {tx} {p:?}");
            }
        }
        self.probes.extend(touched);
        self.history.push((before, self.now.clone()));
        self.now = next.map(|out| out.snapshot);
        expected
    }

    fn check_history(&self, stride: usize) {
        for (version, (source, pair)) in self.history.iter().enumerate() {
            for &p in self.probes.iter().step_by(stride) {
                let p = I3::from_array(p);
                for snapshot in pair {
                    assert_eq!(
                        snapshot.get(p),
                        source.symbol_at(p),
                        "保留旧快照 {version}, {p:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn solid_ramp_delete_restore_and_material_identity() {
    let mut r = Replay::new(VoxelModel::empty());
    let lo = I3::new(-16, 32, -32);
    let hi = lo + I3::splat(15);
    let chunk = I3::new(-1, 2, -2);
    let p = lo + I3::new(1, 8, 14);
    assert_eq!(
        r.step(901, &[Op::Fill(lo, hi, SOLID)]),
        BTreeMap::from([(chunk.to_array(), u64::MAX)])
    );
    for s in &r.now {
        assert!(matches!(s.chunk_kind(chunk), ChunkKind16::UniformSolid(f) if f.symbol() == SOLID));
    }
    assert_eq!(
        r.step(77, &[Op::Set(p, Symbol::AIR)]),
        BTreeMap::from([(chunk.to_array(), 1 << 56)])
    );
    for s in &r.now {
        assert!(matches!(s.chunk_kind(chunk), ChunkKind16::Mixed));
    }
    r.step(78, &[Op::Set(p, SOLID)]);
    for s in &r.now {
        assert!(matches!(s.chunk_kind(chunk), ChunkKind16::UniformSolid(f) if f.symbol() == SOLID));
    }
    r.step(79, &[Op::Set(p, RECOLOR)]);
    for s in &r.now {
        assert!(matches!(s.chunk_kind(chunk), ChunkKind16::Mixed));
    }
    r.step(80, &[Op::Fill(lo, hi, RAMP)]);
    for s in &r.now {
        assert!(matches!(s.chunk_kind(chunk), ChunkKind16::Mixed));
    }
    r.step(81, &[Op::Fill(lo, hi, Symbol::AIR)]);
    for s in &r.now {
        assert!(matches!(s.chunk_kind(chunk), ChunkKind16::Empty));
    }
    r.check_history(1);
}

#[test]
fn full_legacy_ramp_block_and_asymmetric_content_survive_import() {
    let mut old = VoxelModel::empty();
    let mut e = old.begin_edit();
    let lo = I3::new(-288, 224, -32);
    e.fill(lo, lo + I3::splat(31), RAMP).unwrap();
    let solid = I3::new(256, -256, 32);
    e.fill(solid, solid + I3::splat(31), SOLID).unwrap();
    let pattern = I3::new(0, -32, 0);
    visit(pattern, pattern + I3::splat(31), |p| {
        let v = p - pattern;
        let hash = v.x + v.y * 3 + v.z * 17;
        if hash % 7 < 3 {
            e.set(p, Symbol::new((2 + hash % 5) as u8, (hash % 3) as u8))
                .unwrap();
        }
    });
    e.publish();
    let oracle = old.snapshot();
    for layout in LAYOUTS {
        let s = Snapshot16::from_model(ENTITY, layout, &oracle);
        assert_eq!(s.revision(), oracle.version());
        for origin in [lo, solid, pattern] {
            // 包括负数地板边界外的一圈空气（跨 Sector/Region/Chunk）。
            visit(origin - I3::ONE, origin + I3::splat(32), |p| {
                assert_eq!(s.get(p), oracle.symbol_at(p), "导入 {p:?}")
            });
        }
        for dz in 0..2 {
            for dy in 0..2 {
                for dx in 0..2 {
                    let offset = I3::new(dx, dy, dz);
                    assert!(matches!(s.chunk_kind(lo / 16 + offset), ChunkKind16::Mixed));
                    assert!(
                        matches!(s.chunk_kind(solid / 16 + offset), ChunkKind16::UniformSolid(f) if f.symbol() == SOLID)
                    );
                }
            }
        }
        assert_eq!(s.census().occupied_voxels as u64, oracle.occupied_voxels());
    }
}

#[test]
fn negative_boundaries_exact_masks_net_revert_and_sharing() {
    let mut r = Replay::new(VoxelModel::empty());
    let a = I3::new(-257, 63, -1);
    let b = I3::new(-256, 64, 0);
    let c = I3::new(256, -257, 256);
    let first = r.step(1, &[Op::Set(c, RAMP), Op::Set(b, SOLID), Op::Set(a, RAMP)]);
    assert_eq!(
        first,
        BTreeMap::from([
            ([-17, 3, -1], 1 << 63),
            ([-16, 4, 0], 1),
            ([16, -17, 16], 1 << 12)
        ])
    );
    let keys = [
        I3::new(-17, 3, -1),
        I3::new(-16, 4, 0),
        I3::new(16, -17, 16),
    ];
    let identities = r
        .now
        .each_ref()
        .map(|s| keys.map(|k| s.chunk_identity(k).unwrap()));
    // 同砖两点反复写后回到基线，但隔壁砖/叶有真实变化；不能报“触碰过”的位。
    let q = b + I3::new(0, 0, 4);
    assert_eq!(
        r.step(
            2,
            &[
                Op::Set(a, RECOLOR),
                Op::Set(a, RAMP),
                Op::Set(b, RECOLOR),
                Op::Set(b, SOLID),
                Op::Set(q, RAMP),
                Op::Set(q, RAMP)
            ]
        ),
        BTreeMap::from([([-16, 4, 0], 1 << 16)])
    );
    let updated = r
        .now
        .each_ref()
        .map(|s| keys.map(|k| s.chunk_identity(k).unwrap()));
    for i in 0..2 {
        assert_eq!(identities[i][0], updated[i][0]);
        assert_ne!(identities[i][1], updated[i][1]);
        assert_eq!(identities[i][2], updated[i][2]);
    }
    assert!(
        r.step(
            3,
            &[Op::Set(q, Symbol::AIR), Op::Set(q, RAMP), Op::Set(c, RAMP)]
        )
        .is_empty()
    );
    for (s, ids) in r.now.iter().zip(updated) {
        assert_eq!(keys.map(|k| s.chunk_identity(k).unwrap()), ids);
    }
    r.check_history(1);
}

#[test]
fn deterministic_replay_matches_old_snapshots_across_sector_edges() {
    let mut r = Replay::new(VoxelModel::empty());
    let mut state = 24301_u32;
    let mut rand = || {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        state >> 16
    };
    let edges = [
        -257, -256, -65, -64, -17, -16, -1, 0, 15, 16, 63, 64, 255, 256,
    ];
    let colors = [Symbol::AIR, SOLID, RECOLOR, RAMP];
    for t in 0..36 {
        let mut ops = Vec::new();
        let center = I3::new(
            edges[rand() as usize % edges.len()],
            edges[rand() as usize % edges.len()],
            edges[rand() as usize % edges.len()],
        );
        for j in 0..24 {
            let p = center
                + I3::new(
                    (rand() % 5) as i32 - 2,
                    (rand() % 5) as i32 - 2,
                    (rand() % 5) as i32 - 2,
                );
            let s = colors[rand() as usize % colors.len()];
            if j % 5 == 0 {
                ops.push(Op::Fill(p, p + I3::new(2, 1, 2), s));
            } else {
                ops.push(Op::Set(p, s));
            }
        }
        r.step(8000 + t, &ops);
    }
    r.check_history(7);
}

#[test]
fn same_coordinates_do_not_alias_entity_or_generation() {
    let identities = [
        ENTITY,
        Entity16 {
            id: ENTITY.id,
            generation: ENTITY.generation + 1,
        },
        Entity16 {
            id: ENTITY.id + 1,
            generation: ENTITY.generation,
        },
    ];
    let p = I3::new(-256, 65, 15);
    for layout in LAYOUTS {
        let initial = identities.map(|id| Snapshot16::empty(id, layout));
        let results = std::array::from_fn::<_, 3, _>(|i| {
            let mut e = initial[i].begin_edit(17);
            for _ in 0..12 {
                e.set(p, RAMP);
                e.set(p, SOLID);
            }
            e.set(p, [RAMP, SOLID, RECOLOR][i]);
            e.publish()
        });
        for (i, r) in results.iter().enumerate() {
            assert_eq!(r.diff.entity, identities[i]);
            assert_eq!(
                (
                    r.diff.transaction_id,
                    r.diff.base_revision,
                    r.diff.target_revision
                ),
                (17, 0, 1)
            );
            assert_eq!(r.diff.chunks.len(), 1);
            assert_eq!(
                (
                    r.diff.chunks[0].chunk.to_array(),
                    r.diff.chunks[0].dirty_brick_mask
                ),
                where16(p)
            );
            assert_eq!(
                r.metrics.expanded_chunks, 1,
                "同事务对一个叶重复刷写不得反复展开"
            );
            assert_eq!(r.snapshot.get(p), [RAMP, SOLID, RECOLOR][i]);
            assert_eq!(initial[i].get(p), Symbol::AIR);
        }
    }
}
