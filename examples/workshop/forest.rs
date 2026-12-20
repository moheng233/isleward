use super::{Camera, DVec3, IVec3, ModelVersion, Orientation, Symbol, tree::placement};
use crate::{
    logic::{LogicWorld, Outcome, SpatialSnapshot, StructureCommand, pick::HitTarget},
    part::{CellBox, PartDefinition, PartType, Placement, TreeConfig},
    placement::Action,
};
use isleward_content::TreeBlueprint;
use std::collections::HashMap;

pub(super) const CENTER: IVec3 = IVec3::new(0, 552, 0);
const PITCH: i32 = 34;
const GRASS: u8 = 20;
const SEED: u32 = 0x1652_f7a9;

fn mix(mut v: u32) -> u32 {
    v = (v ^ (v >> 16)).wrapping_mul(0x7feb_352d);
    v = (v ^ (v >> 15)).wrapping_mul(0x846c_a68b);
    v ^ (v >> 16)
}

fn noise(x: i32, y: i32, seed: u32) -> u32 {
    mix(seed ^ mix(x as u32).rotate_left(13) ^ mix(y as u32).rotate_left(5))
}

fn path(y: i32) -> i32 {
    (y / 3).clamp(-32, 32) - (y - 54).max(0) / 2 + (y + 90).min(0).abs() / 2
}

const TILE_X: i32 = 28;
const TILE_Y: i32 = 22;

fn surface(i: i32, j: i32) -> Option<(i32, i32)> {
    if i.abs() > TILE_X || j.abs() > TILE_Y {
        return None;
    }
    let (x, y) = (i * 12, j * 12);
    let ridge = (x + y / 3).abs().min(270) / 60;
    let edge =
        61_000 - (x - y / 7).pow(2) * 2 / 3 - y.pow(2) + (noise(i / 3, j / 3, SEED) % 6600) as i32;
    if edge < 0 {
        return None;
    }
    let top = (edge / 13400) + ridge * 2 - 4;
    let bottom = -12 - (edge / 5500) * 4 - (noise(i / 4, j / 2, SEED) % 4) as i32 * 3;
    Some((bottom, top))
}

pub(super) fn terrain(block: &mut dyn FnMut([i32; 3], [i32; 3], u8)) {
    for j in -TILE_Y..=TILE_Y {
        for i in -TILE_X..=TILE_X {
            let x = i * 12;
            let y = j * 12;
            let Some((bottom, top)) = surface(i, j) else {
                continue;
            };
            for (lo, hi, material) in [
                (bottom, top - 7, 23),
                (top - 6, top - 2, 22),
                (top - 1, top, GRASS),
            ] {
                block([x - 6, y - 6, lo], [x + 5, y + 5, hi], material);
            }
            for row in y - 6..y + 6 {
                let center = path(row);
                let left = (center - 6).max(x - 6);
                let right = (center + 6).min(x + 5);
                if left <= right {
                    block([left, row, top - 1], [right, row, top], 22);
                }
            }
        }
    }
}

pub(super) fn overlook(camera: &mut Camera) {
    let center = CENTER.as_dvec3() / 8.;
    camera.position = center + DVec3::new(23., -40., 19.);
    camera.look_at(center + DVec3::Z * 2.);
}

pub(super) fn visit(camera: &mut Camera) {
    let previous = camera.position;
    overlook(camera);
    if previous == camera.position {
        let ground = CENTER + IVec3::new(-60, 48, 1);
        let target = (ground.as_dvec3() + DVec3::new(0.5, 0.5, 0.)) / 8.;
        camera.position = target + DVec3::new(0., -4., 1.8);
        camera.look_at(target);
    }
}

fn variant(base: TreeConfig, root: IVec3, seed: u32) -> TreeConfig {
    let key = noise(root.x, root.y, seed ^ base.seed);
    let local = noise(root.x.div_euclid(100), root.y.div_euclid(100), seed);
    let scale = 67 + key % 50;
    let warmth = ((local % 35) as i32 + (key >> 16) as i32 % 27) - 32;
    let [r, g, b] = base.foliage;
    let tint = |c: u8, offset: i32| (i32::from(c) + offset).clamp(0, 255) as u8;
    TreeConfig {
        seed: key,
        height_mm: base.height_mm * scale / 100,
        crown_width_mm: base.crown_width_mm * (scale + (key >> 8) % 21 - 10) / 100,
        trunk_diameter_mm: base.trunk_diameter_mm * scale / 100,
        yaw_deg: (mix(key) % 360) as i32,
        foliage: [
            tint(r, warmth * 2),
            tint(g, warmth / 2 - 7),
            tint(b, -warmth / 2),
        ],
        ..base
    }
}

fn footprint(config: TreeConfig, root: IVec3) -> Result<Vec<CellBox>, String> {
    Ok(PartDefinition::tree(config)?
        .placement_occupancy(root, Orientation::default())?
        .collect())
}

pub(super) fn missing_support(
    ground: &ModelVersion,
    trunk: CellBox,
) -> impl Iterator<Item = IVec3> {
    (trunk.min.y..trunk.max.y).flat_map(move |y| {
        (trunk.min.x..trunk.max.x).filter_map(move |x| {
            let foot = IVec3::new(x, y, trunk.min.z);
            let supported = foot
                .checked_sub(IVec3::Z)
                .is_some_and(|below| ground.symbol_at(below) == Symbol::cube(GRASS));
            (!supported).then_some(foot)
        })
    })
}

fn suitable(ground: &ModelVersion, boxes: &[CellBox]) -> bool {
    !boxes.iter().any(|b| b.intersects_voxels(ground))
        && missing_support(ground, boxes[0]).next().is_none()
}

// Increasing the sample count only appends rings; earlier trees never change identity or shape.
fn distribute(
    tree: &TreeBlueprint,
    kind: &PartType,
    seed: u32,
    limit: usize,
    ground: Option<&ModelVersion>,
) -> Result<Vec<Placement>, String> {
    let base = tree.configure(&[])?;
    let mut plants = Vec::with_capacity(limit);
    let mut occupied = HashMap::<(i32, i32), Vec<CellBox>>::new();
    // Preserve the reference scene's seed coordinates while indexing local geometry.
    let seed_origin = ground.map_or(IVec3::ZERO, |_| CENTER);
    let max_ring = if ground.is_some() { 10 } else { 512 };
    let max_span = (base.crown_width_mm * 126 / 100).div_ceil(125) as i32 + 4;
    let reach = 1 + max_span / PITCH;
    for ring in 0..=max_ring {
        let edge = (1 - ring)..=ring;
        let sites = edge
            .clone()
            .map(|x| (x, -ring))
            .chain(edge.clone().map(|y| (ring, y)))
            .chain(edge.clone().map(|x| (-x, ring)))
            .chain(edge.map(|y| (-ring, -y)));
        for (i, j) in (ring == 0).then_some((0, 0)).into_iter().chain(sites) {
            let dice = noise(i, j, seed);
            let x = i * PITCH + (dice % 31) as i32 - 15;
            let y = j * PITCH + ((dice >> 8) % 31) as i32 - 15;
            let mut root = IVec3::new(x, y, 0);
            if ground.is_some() {
                if (x - path(y)).abs() < 19 || (x + 65).pow(2) + (y - 47).pow(2) < 46 * 46 {
                    continue;
                }
                let Some((_, z)) = surface((x + 6).div_euclid(12), (y + 6).div_euclid(12)) else {
                    continue;
                };
                root.z = z + 1;
            }
            let config = variant(base, root + seed_origin, seed);
            let boxes = footprint(config, root)?;
            if ground.is_some_and(|g| !suitable(g, &boxes)) {
                continue;
            }
            let conflict = (j - reach..=j + reach).any(|b| {
                (i - reach..=i + reach).any(|a| {
                    occupied.get(&(a, b)).is_some_and(|other| {
                        boxes
                            .iter()
                            .any(|lhs| other.iter().any(|rhs| lhs.intersects(*rhs)))
                    })
                })
            });
            if conflict {
                continue;
            }
            occupied.insert((i, j), boxes);
            plants.push(placement(kind, root, config));
            if plants.len() == limit {
                return Ok(plants);
            }
        }
    }
    if ground.is_none() {
        return Err(format!(
            "not enough forest sites: {} of {limit}",
            plants.len()
        ));
    }
    Ok(plants)
}

pub(super) fn island(
    tree: &TreeBlueprint,
    kind: &PartType,
    ground: &ModelVersion,
) -> Result<Vec<Placement>, String> {
    distribute(tree, kind, SEED, 512, Some(ground))
}

pub fn workload(
    tree: &TreeBlueprint,
    kind: &PartType,
    count: usize,
) -> Result<Vec<Placement>, String> {
    if !(1..=100_000).contains(&count) {
        return Err("forest workload must contain 1..=100000 trees".into());
    }
    distribute(tree, kind, SEED, count, None)
}

pub fn settle(world: &mut LogicWorld, request: StructureCommand) -> Result<(), String> {
    settle_all(world, vec![request])
}

pub(super) fn settle_all(
    world: &mut LogicWorld,
    requests: Vec<StructureCommand>,
) -> Result<(), String> {
    let Some(first) = requests.first() else {
        return Ok(());
    };
    let duration = first.action.duration();
    if requests.iter().any(|r| r.action.duration() != duration) {
        return Err("tree edits must finish on the same tick".into());
    }
    let reply = world.step_commands(requests.into_iter().map(Into::into))?;
    let transactions = reply
        .accepted
        .into_iter()
        .map(|acceptance| {
            acceptance?
                .transaction
                .ok_or_else(|| "tree edit not accepted".into())
        })
        .collect::<Result<Vec<_>, String>>()?;
    world.advance_before(reply.tick + duration)?;
    let result = world.step([])?;
    if result.outcomes.len() != transactions.len()
        || !transactions.iter().all(|tx| {
            result
                .outcomes
                .iter()
                .any(|outcome| matches!(outcome, Outcome::Committed(key, _) if key == tx))
        })
    {
        return Err(format!("tree edit failed: {:?}", result.outcomes));
    }
    Ok(())
}

pub(super) fn edit(
    kind: &PartType,
    camera: &Camera,
    state: &SpatialSnapshot,
) -> Result<StructureCommand, &'static str> {
    let hit = state
        .pick(camera.position, camera.forward(), 16.)
        .ok_or("请瞄准草地或树木")?;
    let mut command = StructureCommand {
        target: state.id,
        action: Action::Place,
        voxels: vec![],
        remove: vec![],
        install: vec![],
    };
    match hit.target {
        HitTarget::Part(key)
            if state
                .parts
                .get(key)
                .is_some_and(|p| p.kind().same_definition(kind)) =>
        {
            command.action = Action::Dismantle;
            command.remove.push(key);
        }
        HitTarget::Voxel { cell, normal } if normal == IVec3::Z => {
            let root = cell + normal;
            let config = variant(kind.definition().default_tree_config().unwrap(), root, SEED);
            let boxes = footprint(config, root).map_err(|_| "树木配置无效")?;
            if !suitable(&state.voxels, &boxes) {
                return Err("请在平整草地上种树");
            }
            command.install.push(placement(kind, root, config));
        }
        _ => return Err("请瞄准草地或树木"),
    }
    Ok(command)
}

#[cfg(test)]
mod tests {
    use super::*;
    use isleward_content::Package;

    #[test]
    fn deterministic_distribution_extends_the_same_forest() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("content/isleward/world");
        let package = Package::load("isleward", &root).unwrap();
        let tree = package.tree("OakTree").unwrap();
        let kind = tree.register(&mut LogicWorld::default()).unwrap();
        let signature = |p: Placement| {
            let crate::part::PartConfig::Tree(c) = p.config else {
                unreachable!()
            };
            (p.target, c)
        };
        let small = workload(tree, &kind, 100).unwrap();
        let large = workload(tree, &kind, 1000).unwrap();
        assert_eq!(large.len(), 1000);
        assert!(
            small
                .into_iter()
                .map(signature)
                .eq(large.into_iter().take(100).map(signature))
        );
        assert!(workload(tree, &kind, 0).is_err());
    }
}
