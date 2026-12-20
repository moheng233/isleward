use super::{
    Action, Camera, DVec3, IVec3, LogicWorld, Orientation, Path, Pose, SpatialSnapshot, forest,
    yard,
};
use crate::{
    logic::{SpatialId, StructureCommand, pick::HitTarget},
    part::{PartConfig, PartType, Placement},
};
use isleward_content::{ConfigValue, Package, TreeBlueprint, TreeConfig};

pub(super) enum Planting<'a> {
    Islands,
    CloseUp(&'a [String]),
}

pub(super) struct Planted {
    pub world: LogicWorld,
    pub id: SpatialId,
    pub trees: Oaks,
}

pub(super) struct Oaks {
    pub kind: PartType,
    pub close_up: Option<TreeConfig>,
}

fn sample(tree: &TreeBlueprint, overrides: &[String]) -> Result<TreeConfig, String> {
    let fields = overrides
        .iter()
        .map(|pair| {
            let (key, literal) = pair.split_once('=').ok_or("expected --set name=value")?;
            let value = ConfigValue::parse_literal(literal)
                .ok_or_else(|| format!("invalid config literal {pair}"))?;
            Ok::<_, String>((key, value))
        })
        .collect::<Result<Vec<_>, _>>()?;
    tree.configure(&fields)
}

fn grove(
    tree: &TreeBlueprint,
    kind: &PartType,
    island: &yard::Island,
    base: TreeConfig,
) -> Result<Vec<Placement>, String> {
    island
        .oaks
        .iter()
        .map(|&(dx, dy, scale)| {
            let root = IVec3::new(dx, dy, 1);
            let site = island.surface + root;
            let site = (u32::from(site.x as u16) << 16) | u32::from(site.y as u16);
            let seed = base.seed.wrapping_add(site);
            let size = |mm: u32| ConfigValue::Length(mm * scale / 100);
            let config = tree.configure(&[
                ("seed", ConfigValue::UInt(seed)),
                ("height", size(base.height_mm)),
                ("crownWidth", size(base.crown_width_mm)),
                ("trunkDiameter", size(base.trunk_diameter_mm)),
            ])?;
            Ok(placement(kind, root, config))
        })
        .collect()
}

pub(super) fn placement(kind: &PartType, target: IVec3, config: TreeConfig) -> Placement {
    Placement {
        kind: kind.clone(),
        target,
        orientation: Orientation::default(),
        config: PartConfig::Tree(config),
    }
}

fn pose_at(cell: IVec3) -> Pose {
    Pose {
        translation: cell.as_dvec3() / 8.,
        ..Pose::IDENTITY
    }
}

fn plant_on(target: SpatialId, install: Vec<Placement>) -> StructureCommand {
    StructureCommand {
        target,
        action: Action::Place,
        voxels: vec![],
        remove: vec![],
        install,
    }
}

impl Planted {
    pub fn load(planting: Planting<'_>) -> Result<Self, String> {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("content/isleward/world");
        let package = Package::load("isleward", &root)?;
        let tree = package.tree("OakTree")?;
        let mut world = LogicWorld::default();
        let kind = tree.register(&mut world)?;
        let close_up = match planting {
            Planting::Islands => None,
            Planting::CloseUp(overrides) => {
                let config = sample(tree, overrides)?;
                println!("{} {config:?}", tree.id());
                Some(config)
            }
        };
        let id = world.spawn(yard::deck(), Pose::IDENTITY)?;
        let base = tree.configure(&[])?;
        let mut requests = Vec::new();
        for island in yard::ISLANDS {
            let target = world.spawn(island.model(), pose_at(island.surface))?;
            let install = match close_up {
                None => grove(tree, &kind, &island, base)?,
                Some(config) if island.surface == yard::WEST => {
                    vec![placement(&kind, IVec3::Z, config)]
                }
                Some(_) => continue,
            };
            requests.push(plant_on(target, install));
        }
        if close_up.is_none() {
            let terrain = yard::forest();
            let install = forest::island(tree, &kind, &terrain.snapshot())?;
            let target = world.spawn(terrain, pose_at(forest::CENTER))?;
            requests.push(plant_on(target, install));
        }
        forest::settle_all(&mut world, requests)?;
        Ok(Self {
            world,
            id,
            trees: Oaks { kind, close_up },
        })
    }
}

impl Oaks {
    pub fn frame(config: TreeConfig, camera: &mut Camera) {
        let foot = (yard::WEST.as_dvec3() + DVec3::new(0.5, 0.5, 1.)) / 8.;
        let height = f64::from(config.height_mm) / 1000.;
        let width = f64::from(config.crown_width_mm) / 1000.;
        let distance = height.max(width * 0.84) * 1.14;
        let focus = foot + DVec3::Z * (height * 0.475);
        camera.position = focus + DVec3::new(0.34, -0.94, 0.035) * distance;
        camera.look_at(focus);
    }

    pub fn label(&self, camera: &Camera, state: &SpatialSnapshot) -> Option<String> {
        let hit = state.pick(camera.position, camera.forward(), 16.)?;
        let HitTarget::Part(key) = hit.target else {
            return None;
        };
        let part = state.parts.get(key)?;
        let tree = part.tree_config()?;
        Some(format!(
            "{}    seed {}    {:.2} m",
            part.kind().name(),
            tree.seed,
            hit.distance
        ))
    }
}

#[test]
fn forest_and_hand_placed_groves_have_clearance_for_every_crown() {
    use crate::part::CellBox;

    let planted = Planted::load(Planting::Islands).unwrap();
    let states = planted.world.snapshots();
    let offset = |state: &SpatialSnapshot| (state.pose.translation * 8.).as_ivec3();
    let translate = |bounds: CellBox, delta: IVec3| CellBox {
        min: bounds.min + delta,
        max: bounds.max + delta,
    };
    let mut prior = Vec::new();
    for state in &states {
        for oak in state.parts.iter() {
            let boxes: Vec<_> = oak
                .occupancy()
                .map(|b| translate(b, offset(state)))
                .collect();
            for &bounds in &boxes {
                for terrain in &states {
                    assert!(
                        !translate(bounds, -offset(terrain)).intersects_voxels(&terrain.voxels),
                        "{:?} buried in {:?}: {bounds:?}",
                        oak.key(),
                        terrain.id,
                    );
                }
                for (key, other) in &prior {
                    assert!(
                        !bounds.intersects(*other),
                        "{:?} intersects {key:?}: {bounds:?} vs {other:?}",
                        oak.key(),
                    );
                }
            }
            prior.extend(boxes.into_iter().map(|b| (oak.key(), b)));
        }
    }
}

#[test]
fn each_island_has_supported_pickable_oaks_in_one_transaction() {
    use std::collections::HashSet;
    use voxel::Symbol;

    let planted = Planted::load(Planting::Islands).unwrap();
    let states = planted.world.snapshots();
    let [deck, grass @ .., woods] = states.as_slice() else {
        panic!("missing workshop terrain");
    };
    assert_eq!(grass.len(), yard::ISLANDS.len());
    assert_eq!(states.iter().map(|s| s.id).collect::<HashSet<_>>().len(), 8);
    assert!(planted.trees.close_up.is_none());
    assert_eq!(deck.id, planted.id);
    assert_eq!(deck.pose, Pose::IDENTITY);
    assert!(deck.parts.is_empty());
    assert_eq!(deck.structure_revision, 0);
    assert_eq!(planted.world.next_tick(), Action::Place.duration() + 1);
    for state in &states {
        assert_eq!(state.tick, Action::Place.duration());
        assert_eq!(state.voxels.version(), 1);
        assert_eq!(state.active().len(), 0);
        assert!(state.candidate.is_none());
        assert!(state.part_candidate.is_none());
        assert_eq!(state.rejected, 0);
    }
    let mut seeds = HashSet::new();
    for (island, state) in yard::ISLANDS.iter().zip(grass) {
        assert_eq!(state.pose, pose_at(island.surface));
        assert_eq!(state.voxels.symbol_at(IVec3::ZERO), Symbol::cube(20));
        assert_eq!(deck.voxels.symbol_at(island.surface), Symbol::AIR);
        assert_eq!(state.parts.version(), 1);
        assert_eq!(state.structure_revision, 1);
        assert!((3..=5).contains(&island.oaks.len()));
        assert_eq!(state.parts.len(), island.oaks.len());
        for &(dx, dy, _) in island.oaks {
            let root = IVec3::new(dx, dy, 1);
            let key = state.parts.occupant(root).unwrap();
            let oak = state.parts.get(key).unwrap();
            assert!(oak.kind().same_definition(&planted.trees.kind));
            assert!(seeds.insert(oak.tree_config().unwrap().seed));
            let trunk = oak.occupancy().next().unwrap();
            assert_eq!(trunk.min.z, root.z);
            for x in trunk.min.x..trunk.max.x {
                for y in trunk.min.y..trunk.max.y {
                    let soil = IVec3::new(x, y, root.z - 1);
                    assert_eq!(state.voxels.symbol_at(soil), Symbol::cube(20));
                }
            }
            let eye = ((island.surface + root).as_dvec3() + DVec3::new(0.5, -7.5, 2.)) / 8.;
            assert_eq!(
                state.pick(eye, DVec3::Y, 2.).unwrap().target,
                HitTarget::Part(key)
            );
        }
    }
    assert_eq!(seeds.len(), 23);
    assert_eq!(woods.pose, pose_at(forest::CENTER));
    assert_eq!(woods.parts.len(), 118);
    assert_eq!(woods.parts.version(), 1);
    assert_eq!(woods.structure_revision, 1);
    let north = yard::ISLANDS
        .iter()
        .max_by_key(|island| island.surface.y)
        .unwrap();
    let local_to_woods = north.surface - forest::CENTER;
    assert_eq!(woods.voxels.symbol_at(local_to_woods), Symbol::AIR);
    let eye = north.surface.as_dvec3() / 8. + DVec3::new(0.0625, 0.0625, 3.);
    assert!(woods.pick(eye, -DVec3::Z, 8.).is_none());
}

#[test]
fn close_up_keeps_the_same_islands_and_places_only_the_west_sample() {
    let planted = Planted::load(Planting::CloseUp(&[])).unwrap();
    let states = planted.world.snapshots();
    assert_eq!(states.len(), 7);
    assert_eq!(states[0].id, planted.id);
    assert!(states[0].parts.is_empty());
    assert_eq!(planted.world.next_tick(), Action::Place.duration() + 1);
    for (state, island) in states[1..].iter().zip(yard::ISLANDS) {
        assert_eq!(state.pose, pose_at(island.surface));
        if island.surface != yard::WEST {
            assert!(state.parts.is_empty());
            continue;
        }
        assert_eq!(state.parts.len(), 1);
        let key = state.parts.occupant(IVec3::Z).unwrap();
        let config = planted.trees.close_up.unwrap();
        assert_eq!(state.parts.get(key).unwrap().tree_config(), Some(config));
        let mut camera = Camera::new(DVec3::ZERO);
        Oaks::frame(config, &mut camera);
        let distance = planted.trees.label(&camera, state);
        assert!(distance.is_some_and(|label| label.contains(&format!("seed {}", config.seed))));
    }
}

#[test]
fn island_projection_moves_its_parts_and_tree_edits_stay_on_the_selected_island() {
    use glam::DQuat;
    use std::sync::Arc;

    let mut planted = Planted::load(Planting::Islands).unwrap();
    let terrain = planted.world.snapshots();
    let west = terrain
        .iter()
        .find(|s| s.pose == pose_at(yard::WEST))
        .unwrap();
    let (dx, dy, _) = yard::ISLANDS
        .iter()
        .find(|i| i.surface == yard::WEST)
        .unwrap()
        .oaks[0];
    let root = IVec3::new(dx, dy, 1);
    let local_eye = (root.as_dvec3() + DVec3::new(0.5, -7.5, 2.)) / 8.;
    let key = west.parts.occupant(root).unwrap();
    let eye = west.pose.translation + local_eye;
    let hit = west.pick(eye, DVec3::Y, 2.).unwrap();
    assert_eq!(hit.target, HitTarget::Part(key));

    let mut moved = planted.world.snapshot(west.id).unwrap();
    moved.pose.translation += DVec3::new(-24., 13., 8.);
    moved.pose.rotation = DQuat::from_rotation_z(std::f64::consts::FRAC_PI_2);
    let moved_eye = moved.pose.translation + moved.pose.rotation * local_eye;
    let moved_hit = moved
        .pick(moved_eye, moved.pose.rotation * DVec3::Y, 2.)
        .unwrap();
    assert_eq!(moved.id, west.id);
    assert_eq!(moved_hit.target, hit.target);
    assert!((moved_hit.distance - hit.distance).abs() < 1e-9);
    assert!(moved.pick(eye, DVec3::Y, 2.).is_none());
    assert!(
        west.pick(moved_eye, moved.pose.rotation * DVec3::Y, 2.)
            .is_none()
    );

    let mut camera = Camera::new(DVec3::ZERO);
    camera.position = eye;
    camera.look_at(eye + DVec3::Y);
    let cmd = forest::edit(&planted.trees.kind, &camera, west).unwrap();
    assert_eq!(cmd.target, west.id);
    assert_eq!(cmd.remove, [key]);
    forest::settle(&mut planted.world, cmd).unwrap();
    for before in &terrain {
        let after = planted.world.snapshot(before.id).unwrap();
        assert_eq!(after.pose, before.pose);
        assert!(Arc::ptr_eq(&after.voxels, &before.voxels));
        if before.id == west.id {
            assert_eq!(after.parts.len() + 1, before.parts.len());
            assert!(after.parts.occupant(root).is_none());
            assert_eq!(after.structure_revision, before.structure_revision + 1);
        } else {
            assert!(Arc::ptr_eq(&after.parts, &before.parts));
            assert_eq!(after.structure_revision, before.structure_revision);
        }
    }
}
