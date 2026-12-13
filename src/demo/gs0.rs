//! Deterministic shipyard and industrial-harbor replays for the MeshCell host.

use bootstarp_render::scene::{LogicalEntityId, RigidPose};
use glam::{DQuat, DVec3, IVec3};
use voxel::{Shape, Symbol, VoxelModel, model::Aabb};
use voxel_render::scene::CellCoord;

mod harbor;
pub(crate) mod placement;
pub(crate) mod pressure;

pub use super::DEFAULT_SEED;
use super::{Camera, Demo, DemoWorld, EntitySpec, LogicEntity, TICK_SECONDS};
pub(crate) use harbor::HARBOR_SPEED_MPS;
pub use harbor::{HARBOR_SCENE_VERSION, harbor_scene_fingerprint};

const SCENE: &str = include_str!("../../assets/gs0/shipyard.scene");
pub const SCENE_VERSION: u32 = 1;
pub const SHIP_INDEX: usize = 0;
pub const DOCK_INDEX: usize = 1;
pub const LAST_TICK: u64 = 360;
pub const KEYFRAMES: &[u64] = &[0, 90, 115, 144, 185, 240, 300, 360];
pub const KEYFRAME_NAMES: &[&str] = &[
    "dock_approach",
    "cargo_entry",
    "wall_intact",
    "hole_open",
    "hole_expanded",
    "wall_repaired",
    "cabin_transit",
    "bridge",
];

const OPEN_TICK: u64 = 120;
const FIRST_EXPANSION_TICK: u64 = 150;
const REPAIR_TICK: u64 = 210;
const EXPANSION_STEPS: usize = 16;

/// Events in logical revision order (initial revision is 1).
pub const EDIT_TICKS: &[(u64, &str)] = &{
    let mut ticks = [(REPAIR_TICK, "hole_repair"); EXPANSION_STEPS + 2];
    ticks[0] = (OPEN_TICK, "hole_open");
    let mut i = 0;
    while i < EXPANSION_STEPS {
        ticks[i + 1] = (FIRST_EXPANSION_TICK + i as u64, "hole_expand");
        i += 1;
    }
    ticks
};

const SHIP_SPEED_MPS: f64 = 4.0;
const SHIP_YAW_RAD_PER_SEC: f64 = 0.025;
const WALL: Symbol = Symbol::new(Shape::Full as u8, 27);
const FULL_HOLE: Aabb = Aabb {
    min: IVec3::new(31, -8, 6),
    max: IVec3::new(32, 7, 21),
};

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;

/// FNV-1a over the exact embedded bytes, including camera keys and comments.
pub fn scene_fingerprint() -> u64 {
    fnv1a(FNV_OFFSET, SCENE.bytes())
}

fn fnv1a(hash: u64, bytes: impl IntoIterator<Item = u8>) -> u64 {
    bytes.into_iter().fold(hash, |hash, byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3)
    })
}

/// Ship-local MeshCells containing changed voxels; a lagged renderer may also
/// invalidate additional neighbors conservatively when joining revisions.
pub fn edited_cells() -> Vec<CellCoord> {
    voxels(Aabb {
        min: CellCoord::containing(FULL_HOLE.min).0,
        max: CellCoord::containing(FULL_HOLE.max).0,
    })
    .map(CellCoord)
    .collect()
}

#[derive(Clone, Copy)]
struct CameraKey {
    tick: u64,
    eye: DVec3,
    target: DVec3,
}

#[derive(Clone, Copy)]
struct BoxWrite {
    bounds: Aabb,
    symbol: Symbol,
    line: usize,
}

#[derive(Default)]
struct Scene {
    writes: [Vec<BoxWrite>; 2],
    camera_keys: Vec<CameraKey>,
}

pub struct Replay {
    camera_keys: Vec<CameraKey>,
    last_tick: u64,
    harbor_fleet: Option<usize>,
}

impl Replay {
    /// Create the legacy MeshCell host for the authored shipyard replay.
    pub fn new(origin: DVec3) -> Result<(Self, Demo, Camera), String> {
        let (replay, world, camera) = Self::new_world(origin)?;
        let demo = Demo::from_world(world).map_err(|error| format!("GS0 Demo: {error:?}"))?;
        Ok((replay, demo, camera))
    }

    /// Return the authored shipyard at tick zero without creating a renderer or scheduler.
    pub fn new_world(origin: DVec3) -> Result<(Self, DemoWorld, Camera), String> {
        let initial_pose = ship_pose(origin, 0.0)?;
        let Scene {
            writes,
            camera_keys,
        } = parse_scene(SCENE)?;
        let ship_model = build_main_ship(&writes[SHIP_INDEX])?;
        let dock_model = build_model(&writes[DOCK_INDEX])?;
        let world = DemoWorld {
            entities: vec![
                logic_entity(SHIP_INDEX, ship_model, initial_pose)?,
                logic_entity(DOCK_INDEX, dock_model, initial_pose)?,
            ],
            origin,
            simulation_time: 0.0,
        };
        let replay = Self {
            camera_keys,
            last_tick: 0,
            harbor_fleet: None,
        };
        let mut camera = Camera::new(DVec3::ZERO);
        (camera.position, camera.yaw, camera.pitch) = replay.camera_pose(initial_pose, 0)?;
        Ok((replay, world, camera))
    }

    /// Moving craft, including the main ship but excluding the static dock.
    pub fn fleet_size(&self) -> usize {
        self.harbor_fleet.unwrap_or(1)
    }

    pub fn scene_fingerprint(&self) -> u64 {
        self.harbor_fleet
            .map_or_else(scene_fingerprint, harbor_scene_fingerprint)
    }

    /// Advance the authoritative world of the legacy MeshCell host.
    pub fn step(&mut self, demo: &mut Demo, camera: &mut Camera, tick: u64) -> Result<(), String> {
        self.step_world(&mut demo.logic, camera, tick)
    }

    /// Advance one tick, or acknowledge the current tick without writing again.
    /// Extraction, build budgets, and renderer publication belong to the host.
    pub fn step_world(
        &mut self,
        world: &mut DemoWorld,
        camera: &mut Camera,
        tick: u64,
    ) -> Result<(), String> {
        self.advance(world, camera, tick, LAST_TICK, true)
    }

    /// 延长工业港飞行，不外推相机关键帧，也不循环执行编辑脚本。
    pub(crate) fn extend_harbor(
        &mut self,
        world: &mut DemoWorld,
        camera: &mut Camera,
        tick: u64,
        deadline: u64,
    ) -> Result<(), String> {
        if self.harbor_fleet.is_none() || tick <= LAST_TICK {
            return Err("expected harbor flight after the original route".into());
        }
        self.advance(world, camera, tick, deadline, true)
    }

    fn advance(
        &mut self,
        world: &mut DemoWorld,
        camera: &mut Camera,
        tick: u64,
        deadline: u64,
        scripted_wall: bool,
    ) -> Result<(), String> {
        if tick == self.last_tick {
            return Ok(());
        }
        if tick != self.last_tick + 1 || tick > deadline {
            return Err(format!(
                "GS0 tick {tick} is not the next tick after {} within 0..={deadline}",
                self.last_tick
            ));
        }

        let time = tick as f64 * TICK_SECONDS;
        let origin = world.origin;
        let pose = if let Some(fleet) = self.harbor_fleet {
            if world.entities.len() != fleet + 1 {
                return Err(format!("GS0 harbor: expected {} entities", fleet + 1));
            }
            harbor::ship_pose(origin, time)?
        } else {
            ship_pose(origin, time)?
        };
        let view = self.camera_pose(pose, tick.min(LAST_TICK))?;
        let ship = world
            .entities
            .get_mut(SHIP_INDEX)
            .ok_or("GS0 ship missing")?;
        if scripted_wall && let Some(event) = edit_event(tick) {
            edit_wall(&mut ship.model, tick, event)?;
        }
        ship.pose = pose;
        if let Some(fleet) = self.harbor_fleet {
            for (ordinal, tender) in world.entities[DOCK_INDEX + 1..].iter_mut().enumerate() {
                tender.pose = harbor::tender_pose(origin, fleet, ordinal, time)?;
            }
        }
        world.simulation_time = time;
        (camera.position, camera.yaw, camera.pitch) = view;
        self.last_tick = tick;
        Ok(())
    }

    fn camera_pose(&self, ship: RigidPose, tick: u64) -> Result<(DVec3, f64, f64), String> {
        let (eye, target) = camera_at(&self.camera_keys, tick);
        let position = ship.transform_point(eye);
        // Rotate the local delta, not two separately translated world points.
        // Near a far origin the latter would discard camera-direction bits.
        let direction = ship.transform_normal(target - eye);
        let horizontal = direction.x.hypot(direction.y);
        if !position.is_finite()
            || !direction.is_finite()
            || !horizontal.is_finite()
            || horizontal == 0.0
        {
            let asset = if self.harbor_fleet.is_some() {
                harbor::ASSET_NAME
            } else {
                "shipyard.scene"
            };
            return Err(format!("{asset}: invalid camera at tick {tick}"));
        }
        let yaw = direction.y.atan2(direction.x);
        let pitch = direction.z.atan2(horizontal);
        Ok((position, yaw, pitch))
    }
}

fn ship_pose(origin: DVec3, time: f64) -> Result<RigidPose, String> {
    RigidPose::new(
        origin + DVec3::Y * (SHIP_SPEED_MPS * time),
        DQuat::from_rotation_z(SHIP_YAW_RAD_PER_SEC * time),
    )
    .map_err(|error| format!("GS0 ship pose: {error:?}"))
}

fn camera_at(keys: &[CameraKey], tick: u64) -> (DVec3, DVec3) {
    match keys.binary_search_by_key(&tick, |key| key.tick) {
        Ok(i) => (keys[i].eye, keys[i].target),
        Err(i) => {
            let (a, b) = (keys[i - 1], keys[i]);
            let fraction = (tick - a.tick) as f64 / (b.tick - a.tick) as f64;
            (
                a.eye + (b.eye - a.eye) * fraction,
                a.target + (b.target - a.target) * fraction,
            )
        }
    }
}

fn hole_after_growth(growth: usize) -> Aabb {
    // Start at an 8×8 opening. Each tick adds one strip in the order
    // +Y, -Y, +Z, -Z; four such cycles reach the 16×16 authored patch.
    let inset = (EXPANSION_STEPS / 4 - growth / 4) as i32;
    let edges = growth % 4;
    Aabb {
        min: FULL_HOLE.min + IVec3::new(0, inset - (edges >= 2) as i32, inset),
        max: FULL_HOLE.max
            - IVec3::new(0, inset - (edges >= 1) as i32, inset - (edges >= 3) as i32),
    }
}

fn edit_event(tick: u64) -> Option<usize> {
    EDIT_TICKS.iter().position(|&(when, _)| when == tick)
}

/// Exact committed voxel targets for a scripted event; empty on pose-only ticks.
/// A successful `step` checked the source symbol at each of these positions.
pub fn edited_voxels_at(tick: u64) -> impl Iterator<Item = (IVec3, Symbol)> {
    edit_event(tick).into_iter().flat_map(|event| {
        let (positions, _, target) = wall_delta(event);
        positions.map(move |position| (position, target))
    })
}

fn wall_delta(event: usize) -> (impl Iterator<Item = IVec3>, Symbol, Symbol) {
    let (bounds, previous, source, target) = if event == EXPANSION_STEPS + 1 {
        (FULL_HOLE, None, Symbol::AIR, WALL)
    } else {
        (
            hole_after_growth(event),
            event.checked_sub(1).map(hole_after_growth),
            WALL,
            Symbol::AIR,
        )
    };
    (
        voxels(bounds).filter(move |&position| !previous.is_some_and(|old| old.contains(position))),
        source,
        target,
    )
}

fn edit_wall(model: &mut VoxelModel, tick: u64, event: usize) -> Result<(), String> {
    let (positions, source, target) = wall_delta(event);
    let mut edit = model.begin_edit();
    for position in positions {
        if edit.get(position) != source {
            return Err(format!(
                "GS0 tick {tick}: unexpected wall symbol at {position:?}"
            ));
        }
        edit.set(position, target)
            .map_err(|error| format!("GS0 tick {tick}: edit at {position:?}: {error:?}"))?;
    }
    edit.publish();
    Ok(())
}

fn voxels(bounds: Aabb) -> impl Iterator<Item = IVec3> {
    (bounds.min.z..=bounds.max.z).flat_map(move |z| {
        (bounds.min.y..=bounds.max.y)
            .flat_map(move |y| (bounds.min.x..=bounds.max.x).map(move |x| IVec3::new(x, y, z)))
    })
}

fn parse_scene(source: &str) -> Result<Scene, String> {
    parse_asset(source, SceneAsset::Shipyard)
}

enum SceneAsset {
    Shipyard,
    MainShip,
    Harbor,
}

fn parse_asset(source: &str, asset: SceneAsset) -> Result<Scene, String> {
    let (name, version, moving_record) = match asset {
        SceneAsset::Shipyard | SceneAsset::MainShip => ("shipyard.scene", SCENE_VERSION, "ship"),
        SceneAsset::Harbor => (harbor::ASSET_NAME, HARBOR_SCENE_VERSION, "tender"),
    };
    let mut scene = Scene::default();
    let mut version_seen = false;
    for (index, row) in source.lines().enumerate() {
        let row = row.trim();
        if row.is_empty() || row.starts_with('#') {
            continue;
        }
        let line = index + 1;
        let fields: Vec<_> = row.split_whitespace().collect();
        let error = |message| format!("{name}:{line}: {message}");
        if !version_seen {
            if fields.len() != 2
                || fields[0] != "version"
                || fields[1].parse::<u32>() != Ok(version)
            {
                return Err(error("first record must be version 1"));
            }
            version_seen = true;
            continue;
        }

        // The harbor borrows the original hull and wall, not the original
        // stationary geometry or camera. Do not parse/build those records here.
        if matches!(asset, SceneAsset::MainShip) && matches!(fields[0], "dock" | "camera") {
            continue;
        }
        if fields.len() != 8 {
            return Err(format!(
                "{name}:{line}: expected 8 fields for {moving_record}, dock, or camera"
            ));
        }
        match fields[0] {
            record if record == moving_record || record == "dock" => {
                let coordinate = |i: usize| {
                    fields[i]
                        .parse::<i32>()
                        .map_err(|_| error("invalid voxel coordinate"))
                };
                let bounds = Aabb {
                    min: IVec3::new(coordinate(1)?, coordinate(2)?, coordinate(3)?),
                    max: IVec3::new(coordinate(4)?, coordinate(5)?, coordinate(6)?),
                };
                if bounds.is_empty() {
                    return Err(error("box minimum must not exceed maximum"));
                }
                // VoxelModel uses signed 21-bit block coordinates in its edit ledger.
                let block_limit = IVec3::splat(1 << 20);
                if CellCoord::containing(bounds.min)
                    .0
                    .cmplt(-block_limit)
                    .any()
                    || CellCoord::containing(bounds.max).0.cmpge(block_limit).any()
                {
                    return Err(error("box exceeds voxel model coordinate range"));
                }
                let symbol = match fields[7].parse::<u8>() {
                    Ok(0) => Symbol::AIR,
                    Ok(material @ 20..=31) => Symbol::new(Shape::Full as u8, material),
                    _ => return Err(error("material must be 0 or 20..=31")),
                };
                let body = if record == moving_record {
                    SHIP_INDEX
                } else {
                    DOCK_INDEX
                };
                scene.writes[body].push(BoxWrite {
                    bounds,
                    symbol,
                    line,
                });
            }
            "camera" => {
                let tick = fields[1]
                    .parse::<u64>()
                    .map_err(|_| error("invalid camera tick"))?;
                if tick > LAST_TICK
                    || scene
                        .camera_keys
                        .last()
                        .is_some_and(|previous| previous.tick >= tick)
                {
                    return Err(error("camera ticks must increase within 0..=360"));
                }
                let coordinate = |i: usize| {
                    fields[i]
                        .parse::<f64>()
                        .ok()
                        .filter(|x| x.is_finite())
                        .ok_or_else(|| error("invalid camera coordinate"))
                };
                let eye = DVec3::new(coordinate(2)?, coordinate(3)?, coordinate(4)?);
                let target = DVec3::new(coordinate(5)?, coordinate(6)?, coordinate(7)?);
                scene.camera_keys.push(CameraKey { tick, eye, target });
            }
            _ => return Err(error("unknown record")),
        }
    }
    if !version_seen {
        return Err(format!("{name}: missing version {version}"));
    }
    if matches!(asset, SceneAsset::MainShip) {
        return Ok(scene);
    }
    if scene.camera_keys.first().map(|key| key.tick) != Some(0)
        || scene.camera_keys.last().map(|key| key.tick) != Some(LAST_TICK)
    {
        return Err(format!(
            "{name}: first and last camera ticks must be 0 and 360"
        ));
    }
    // A pair of valid keys can still interpolate to a vertical or zero sightline.
    for tick in 0..=LAST_TICK {
        let (eye, target) = camera_at(&scene.camera_keys, tick);
        let direction = target - eye;
        if !direction.is_finite() || (direction.x == 0.0 && direction.y == 0.0) {
            return Err(format!("{name}: degenerate Z-up camera at tick {tick}"));
        }
    }
    Ok(scene)
}

fn build_model(writes: &[BoxWrite]) -> Result<VoxelModel, String> {
    build_asset_model("shipyard.scene", writes.iter().copied())
}

fn build_main_ship(writes: &[BoxWrite]) -> Result<VoxelModel, String> {
    let model = build_model(writes)?;
    let snapshot = model.snapshot();
    for position in voxels(FULL_HOLE) {
        if snapshot.symbol_at(position) != WALL {
            return Err(format!(
                "shipyard.scene: edit wall must be full material 27 at {position:?}"
            ));
        }
    }
    Ok(model)
}

fn build_asset_model(
    asset: &str,
    writes: impl IntoIterator<Item = BoxWrite>,
) -> Result<VoxelModel, String> {
    let mut model = VoxelModel::empty();
    let mut edit = model.begin_edit();
    for write in writes {
        edit.fill(write.bounds.min, write.bounds.max, write.symbol)
            .map_err(|error| {
                if write.line == 0 {
                    format!("{asset}: generated cargo box edit: {error:?}")
                } else {
                    format!("{asset}:{}: box edit: {error:?}", write.line)
                }
            })?;
    }
    edit.publish();
    Ok(model)
}

fn logic_entity(index: usize, model: VoxelModel, pose: RigidPose) -> Result<LogicEntity, String> {
    let snapshot = model.snapshot();
    let bounds = snapshot
        .aabb()
        .ok_or_else(|| format!("shipyard.scene: entity {index} is empty"))?;
    let size = bounds.max - bounds.min + IVec3::ONE;
    let volume = size.to_array().into_iter().map(f64::from).product::<f64>();
    Ok(LogicEntity {
        identity: LogicalEntityId(index as u64 + 1),
        model,
        spec: EntitySpec {
            size,
            density_per_mille: (1000.0 * snapshot.occupied_voxels() as f64 / volume).round() as u32,
            material: 0, // The authored model is multi-material; this is not a generator.
            shape: Shape::Full,
            position_meters: DVec3::ZERO,
            translation_amplitude: DVec3::ZERO,
            angular_speed: if index == SHIP_INDEX {
                SHIP_YAW_RAD_PER_SEC
            } else {
                0.0
            },
        },
        pose,
    })
}

#[cfg(test)]
mod tests;
