use super::yard::{Block, Island};
use glam::IVec3;
use isleward_logic::{
    logic::{LogicWorld, Outcome, StructureCommand},
    material::{GRASS, ROCK, SOIL},
    part::{CellBox, PartConfig, PartDefinition, PartType, Placement, TreeConfig},
};
use std::collections::HashMap;
use voxel::{ModelVersion, Orientation, Symbol};

pub const CENTER: IVec3 = IVec3::new(0, 552, 0);
const PITCH: i32 = 34;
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

pub(super) fn terrain(block: &mut Block<'_>) {
    for j in -TILE_Y..=TILE_Y {
        for i in -TILE_X..=TILE_X {
            let x = i * 12;
            let y = j * 12;
            let Some((bottom, top)) = surface(i, j) else {
                continue;
            };
            for (lo, hi, material) in [
                (bottom, top - 6, ROCK),
                (top - 5, top - 1, SOIL),
                (top, top, GRASS),
            ] {
                block([x - 6, y - 6, lo], [x + 5, y + 5, hi], material);
            }
            for row in y - 6..y + 6 {
                let center = path(row);
                let left = (center - 6).max(x - 6);
                let right = (center + 6).min(x + 5);
                if left <= right {
                    block([left, row, top], [right, row, top], SOIL);
                }
            }
        }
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

pub fn missing_support(ground: &ModelVersion, trunk: CellBox) -> impl Iterator<Item = IVec3> {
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

pub fn placement(kind: &PartType, target: IVec3, config: TreeConfig) -> Placement {
    Placement {
        kind: *kind,
        target,
        orientation: Orientation::default(),
        config: PartConfig::Tree(config),
        support: target.checked_sub(IVec3::Z),
    }
}

fn defaults(kind: &PartType) -> Result<TreeConfig, String> {
    kind.definition()
        .default_tree_config()
        .ok_or_else(|| "expected a tree part".into())
}

pub fn plant_at(
    kind: &PartType,
    root: IVec3,
    ground: &ModelVersion,
) -> Result<Option<Placement>, String> {
    let config = variant(defaults(kind)?, root, SEED);
    let boxes = footprint(config, root)?;
    Ok(suitable(ground, &boxes).then(|| placement(kind, root, config)))
}

// Increasing the sample count only appends rings; earlier trees never change identity or shape.
fn distribute_sites(
    kind: &PartType,
    limit: usize,
    ground: Option<&ModelVersion>,
) -> Result<Vec<Placement>, String> {
    let base = defaults(kind)?;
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
            let dice = noise(i, j, SEED);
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
            let config = variant(base, root + seed_origin, SEED);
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

pub fn island(kind: &PartType, ground: &ModelVersion) -> Result<Vec<Placement>, String> {
    distribute_sites(kind, 512, Some(ground))
}

pub fn grove(kind: &PartType, island: &Island) -> Result<Vec<Placement>, String> {
    let base = defaults(kind)?;
    island
        .oaks
        .iter()
        .map(|&(dx, dy, scale)| {
            let root = IVec3::new(dx, dy, 1);
            let site = island.surface + root;
            let site = (u32::from(site.x as u16) << 16) | u32::from(site.y as u16);
            let seed = base.seed.wrapping_add(site);
            let size = |mm: u32| mm * scale / 100;
            let config = TreeConfig {
                seed,
                height_mm: size(base.height_mm),
                crown_width_mm: size(base.crown_width_mm),
                trunk_diameter_mm: size(base.trunk_diameter_mm),
                ..base
            };
            config.validate()?;
            Ok(placement(kind, root, config))
        })
        .collect()
}

pub fn distribute(kind: &PartType, count: usize) -> Result<Vec<Placement>, String> {
    if count == 0 {
        return Ok(Vec::new());
    }
    distribute_sites(kind, count, None)
}

pub fn settle(world: &mut LogicWorld, request: StructureCommand) -> Result<(), String> {
    settle_all(world, vec![request])
}

pub fn settle_all(world: &mut LogicWorld, requests: Vec<StructureCommand>) -> Result<(), String> {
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
