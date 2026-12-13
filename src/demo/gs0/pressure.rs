//! T8.1: identical edit volume, different Chunk8 and page footprints.
use super::*;
use std::collections::BTreeSet;

pub(crate) const ACTIVE: u64 = 600;
pub(crate) const END: u64 = ACTIVE + 60;
const AREA: usize = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Pattern {
    Local,
    Spread,
    Seam,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Pressure {
    pub count: usize,
    pub pattern: Pattern,
}

impl Pressure {
    pub fn parse(arg: &str) -> Option<Self> {
        let (n, kind) = arg.split_once(':')?;
        let count = n.parse().ok()?;
        if !matches!(count, 1 | 10 | 32 | 33 | 100) {
            return None;
        }
        let pattern = match kind {
            "local" => Pattern::Local,
            "spread" => Pattern::Spread,
            "seam" => Pattern::Seam,
            _ => return None,
        };
        Some(Self { count, pattern })
    }

    pub fn workload(self) -> Workload {
        Workload {
            count: self.count,
            ship: Patch::new(self.pattern, 2, 30, 25),
            tender: Patch::new(self.pattern, 18, 18, 31),
        }
    }
}

struct Patch {
    cells: [IVec3; AREA],
    material: Symbol,
    affected: usize,
}

impl Patch {
    fn new(pattern: Pattern, y: i32, z: i32, material: u8) -> Self {
        // Both roofs have a solid underlayer in the same chunk. Cutting a patch
        // never empties a chunk; every touched chunk changes its exposed surface.
        let xs = match pattern {
            Pattern::Local => [2, 3, 4, 5],
            Pattern::Spread => [2, 3, 9, 10],
            Pattern::Seam => [-2, -1, 0, 1],
        };
        let cells = std::array::from_fn(|i| IVec3::new(xs[i % 4], y + (i / 4) as i32, z));
        let mut chunks = BTreeSet::new();
        for p in cells {
            for d in [
                IVec3::ZERO,
                IVec3::X,
                IVec3::Y,
                IVec3::Z,
                IVec3::NEG_X,
                IVec3::NEG_Y,
                IVec3::NEG_Z,
            ] {
                chunks.insert((p + d).to_array().map(|v| v.div_euclid(8)));
            }
        }
        Self {
            cells,
            material: Symbol::new(Shape::Full as u8, material),
            affected: chunks.len(),
        }
    }

    fn apply(&self, model: &mut VoxelModel, cut: bool) -> Result<(), String> {
        let version = model.version();
        let occupied = model.occupied_voxels();
        let (from, to) = if cut {
            (self.material, Symbol::AIR)
        } else {
            (Symbol::AIR, self.material)
        };
        let mut edit = model.begin_edit();
        for p in self.cells {
            if edit.get(p) != from {
                return Err(format!(
                    "wrong roof material at {p}: {:?}, expected {from:?}",
                    edit.get(p)
                ));
            }
            edit.set(p, to)
                .map_err(|e| format!("roof edit {p}: {e:?}"))?;
        }
        edit.publish();
        let after = model.occupied_voxels();
        if model.version() != version + 1
            || after.abs_diff(occupied) != AREA as u64
            || (after < occupied) != cut
        {
            return Err("roof edit did not publish the entire patch".into());
        }
        Ok(())
    }
}

pub(crate) struct Workload {
    count: usize,
    ship: Patch,
    tender: Patch,
}

#[derive(Default, Clone, Copy)]
pub(crate) struct Sample {
    pub entities: usize,
    pub voxels: usize,
    pub affected: usize,
}

impl Workload {
    pub fn step(
        &self,
        replay: &mut Replay,
        world: &mut DemoWorld,
        camera: &mut Camera,
        tick: u64,
    ) -> Result<Sample, String> {
        if replay.fleet_size() != 100 || (tick != 0 && tick != replay.last_tick + 1) {
            return Err("pressure requires the full fleet and sequential ticks".into());
        }
        replay.advance(world, camera, tick, END, false)?;
        // The timed baseline always uses this shot. Only a labelled visual
        // capture may look aft from the bow to avoid the mast at the seam.
        if (110..=150).contains(&tick) {
            let pose = world.entities[SHIP_INDEX].pose;
            camera.position = pose.transform_point(DVec3::new(0.5, -1.3, 5.3));
            let d = pose.transform_normal(DVec3::new(0.0, 1.8, -1.5));
            camera.yaw = d.y.atan2(d.x);
            camera.pitch = d.z.atan2(d.x.hypot(d.y));
        }
        let mut sample = Sample::default();
        if (1..=ACTIVE).contains(&tick) {
            for i in 0..self.count {
                let (index, patch) = if i == 0 {
                    (SHIP_INDEX, &self.ship)
                } else {
                    (DOCK_INDEX + i, &self.tender)
                };
                patch
                    .apply(&mut world.entities[index].model, tick % 2 == 1)
                    .map_err(|e| format!("pressure tick {tick}, craft {i}: {e}"))?;
                sample.entities += 1;
                sample.voxels += patch.cells.len();
                sample.affected += patch.affected;
            }
        }
        Ok(sample)
    }
}

pub(crate) fn reverse_view(world: &DemoWorld, camera: &mut Camera, tick: u64) {
    if (110..=150).contains(&tick) {
        let pose = world.entities[SHIP_INDEX].pose;
        camera.position = pose.transform_point(DVec3::new(0.5, 1.7, 5.5));
        let d = pose.transform_normal(DVec3::new(0.0, -1.2, -1.625));
        camera.yaw = d.y.atan2(d.x);
        camera.pitch = d.z.atan2(d.x.hypot(d.y));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn pressure_baseline_counts_nonempty_chunks_in_the_two_draw_pages() {
        // Independent occupancy census for check-gs0-pressure.py. No mesher or
        // renderer page planner: visit only the two 128×128×64 regions in use.
        let (_, world, _) = Replay::new_harbor_world(DVec3::ZERO, 100).unwrap();
        let mut totals = [0; 2];
        for (i, e) in world
            .entities
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != DOCK_INDEX)
        {
            e.model.for_each_block(|b, slot| {
                if !(-4..4).contains(&b.x) || !(0..4).contains(&b.y) || !(0..2).contains(&b.z) {
                    return;
                }
                for c in voxels(Aabb {
                    min: IVec3::ZERO,
                    max: IVec3::splat(3),
                }) {
                    let min = c * 8;
                    let region = Aabb {
                        min,
                        max: min + IVec3::splat(7),
                    };
                    if voxels(region).any(|p| !slot.read(p).is_air()) {
                        totals[0] += usize::from(b.x >= 0);
                        totals[1] += 1;
                    }
                }
            });
            let count = if i == SHIP_INDEX { 1 } else { i };
            let expected = match count {
                1 => [74, 142],
                10 => [335, 668],
                32 => [989, 1976],
                33 => [1020, 2036],
                100 => [3005, 6010],
                _ => continue,
            };
            assert_eq!(totals, expected, "{count} ships");
        }
    }

    #[test]
    fn patches_are_distinct_surface_cells_with_known_chunk_and_page_footprints() {
        let (_, world, _) = Replay::new_harbor_world(DVec3::ZERO, 100).unwrap();
        for (pattern, chunks, pages) in [
            (Pattern::Local, 1, 1),
            (Pattern::Spread, 2, 1),
            (Pattern::Seam, 2, 2),
        ] {
            let work = Pressure {
                count: 100,
                pattern,
            }
            .workload();
            for (i, e) in world.entities.iter().enumerate() {
                if i == DOCK_INDEX {
                    continue;
                }
                let patch = if i == SHIP_INDEX {
                    &work.ship
                } else {
                    &work.tender
                };
                let distinct = |edge| {
                    patch
                        .cells
                        .iter()
                        .map(|p| p.to_array().map(|v| v.div_euclid(edge)))
                        .collect::<BTreeSet<_>>()
                        .len()
                };
                assert_eq!(distinct(1), AREA);
                assert_eq!(
                    (patch.affected, distinct(8), distinct(32)),
                    (chunks, chunks, pages)
                );
                let model = e.model.snapshot();
                for p in patch.cells {
                    assert_eq!(model.symbol_at(p), patch.material);
                    assert!(model.symbol_at(p + IVec3::Z).is_air(), "{i} {p}");
                    assert!(!model.symbol_at(p - IVec3::Z).is_air());
                }
            }
        }
    }

    #[test]
    fn six_hundred_edits_replace_wall_script_then_settle_without_extra_writes() {
        let (mut replay, mut world, mut camera) =
            Replay::new_harbor_world(DVec3::ZERO, 100).unwrap();
        let work = Pressure::parse("10:seam").unwrap().workload();
        let old: Vec<_> = world.entities.iter().map(|e| e.model.snapshot()).collect();
        let mut repaired = None;
        for tick in 0..=END {
            let s = work
                .step(&mut replay, &mut world, &mut camera, tick)
                .unwrap();
            let active = (1..=ACTIVE).contains(&tick);
            assert_eq!(
                (s.entities, s.voxels, s.affected),
                if active { (10, 160, 20) } else { (0, 0, 0) }
            );
            for (i, e) in world.entities.iter().enumerate() {
                let now = e.model.snapshot();
                if i == DOCK_INDEX || i > 10 {
                    assert!(Arc::ptr_eq(&old[i], &now));
                } else {
                    assert_eq!(now.version(), 1 + tick.min(ACTIVE));
                    let patch = if i == SHIP_INDEX {
                        &work.ship
                    } else {
                        &work.tender
                    };
                    for p in patch.cells {
                        assert_eq!(
                            now.symbol_at(p),
                            if active && tick % 2 == 1 {
                                Symbol::AIR
                            } else {
                                old[i].symbol_at(p)
                            }
                        );
                    }
                }
            }
            if tick == ACTIVE {
                repaired = Some(world.entities[SHIP_INDEX].model.snapshot());
            }
        }
        assert!(Arc::ptr_eq(
            &repaired.unwrap(),
            &world.entities[SHIP_INDEX].model.snapshot()
        ));
        assert!(
            work.step(&mut replay, &mut world, &mut camera, END + 1)
                .is_err()
        );
    }
}
