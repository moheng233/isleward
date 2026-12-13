use std::collections::HashSet;

use bootstarp_render::scene::RigidPose;
use glam::{DQuat, DVec3, IVec3};
use voxel::{Shape, Symbol, model::Aabb};
use voxel_render::scene::{CellCoord, SceneMetadataLimits};

use super::{
    BoxWrite, Camera, DOCK_INDEX, Demo, DemoWorld, FNV_OFFSET, Replay, SCENE, SHIP_INDEX, Scene,
    SceneAsset, build_asset_model, build_main_ship, fnv1a, logic_entity, parse_asset, voxels,
};

pub const HARBOR_SCENE_VERSION: u32 = 1;
pub(crate) const HARBOR_SPEED_MPS: f64 = 40.0;
pub(super) const ASSET_NAME: &str = "harbor.scene";
const ASSET: &str = include_str!("../../../assets/gs0/harbor.scene");
const DOCK_TILE_Y: i32 = 640;
const DOCK_TILES: [i32; 6] = [-1, 0, 1, 2, 3, 4];
// The dock is a single entity, not six render instances. Its six tiles can
// exceed the ordinary 4096-cell cap. Keep this larger scene explicitly bounded
// without changing CPU byte limits, foreground quotas or the legacy replay.
const METADATA_CELLS: usize = 8192;
const MAX_FLEET: usize = 100;
const MAX_SHIP_BLOCKS: usize = 48;
const MAX_TENDER_BLOCKS: usize = 16;
// Page watermarks and empty cells are scene-wide budgets. The tile is
// block-aligned, so each copy contributes at most this many distinct blocks.
const MAX_DOCK_TILE_BLOCKS: usize =
    (METADATA_CELLS - MAX_SHIP_BLOCKS - (MAX_FLEET - 1) * MAX_TENDER_BLOCKS) / DOCK_TILES.len();
const MAX_DOCK_TILE_VOXEL_WRITES: u64 = 8_000_000;
const MAX_TENDER_VOXEL_WRITES: u64 = 125_000;
const DOCK_SHORE_X: i32 = 144; // 18 m from channel center
const DOCK_OVERHEAD_Z: i32 = 128; // 16 m above datum

const TENDER_LIMITS: Aabb = Aabb {
    min: IVec3::new(-22, -39, -12),
    max: IVec3::new(21, 39, 23),
};
const TENDER_ROTATION: DQuat = DQuat::from_xyzw(0.0, 0.0, 1.0, 0.0);
const TENDER_LANE_X: f64 = 11.75;
const TENDER_LAYER_Z: f64 = 6.0;
const FIRST_ROW_Y: f64 = 48.0;
const ROW_SPACING_Y: f64 = 27.0;
const TENDERS_PER_ROW: usize = 6;

/// FNV-1a over the versioned generation recipe, fleet size, exact harbor
/// asset bytes and borrowed ship records. Origin and legacy-only records are
/// excluded. Bump the recipe tag when changing generated layout or cargo.
pub fn harbor_scene_fingerprint(fleet: usize) -> u64 {
    let hash = fnv1a(
        FNV_OFFSET,
        b"GS0.2 harbor layout and cargo v1\0".iter().copied(),
    );
    let hash = fnv1a(hash, (fleet as u64).to_le_bytes());
    let hash = fnv1a(hash, ASSET.bytes().chain([0]));
    SCENE
        .lines()
        .filter(|line| line.split_whitespace().next() == Some("ship"))
        .fold(hash, |hash, line| fnv1a(hash, line.bytes().chain(*b"\n")))
}

impl Replay {
    /// Create the legacy MeshCell host for the authored harbor replay.
    pub fn new_harbor(origin: DVec3, fleet: usize) -> Result<(Self, Demo, Camera), String> {
        let (replay, world, camera) = Self::new_harbor_world(origin, fleet)?;
        let mut demo =
            Demo::from_world(world).map_err(|error| format!("GS0 harbor Demo: {error:?}"))?;
        demo.render.metadata_limits = SceneMetadataLimits {
            cells_per_entity: METADATA_CELLS,
            page_watermarks: METADATA_CELLS,
            empty_cells: METADATA_CELLS,
        };
        Ok((replay, demo, camera))
    }

    /// Return the authored harbor at tick zero without creating a renderer or scheduler.
    /// One main ship, one static port, and up to 99 independently authored
    /// moving models. `fleet` includes the main ship and excludes the port.
    pub fn new_harbor_world(
        origin: DVec3,
        fleet: usize,
    ) -> Result<(Self, DemoWorld, Camera), String> {
        if !matches!(fleet, 1 | 10 | MAX_FLEET) {
            return Err(format!(
                "GS0 harbor fleet must be 1, 10, or 100 (got {fleet})"
            ));
        }
        let initial_pose = ship_pose(origin, 0.0)?;
        let Scene {
            writes: [tender_writes, dock_writes],
            camera_keys,
        } = parse_asset(ASSET, SceneAsset::Harbor)?;
        validate_layout(&dock_writes, &tender_writes)?;
        let ship_source = parse_asset(SCENE, SceneAsset::MainShip)?;
        let ship_model = build_main_ship(&ship_source.writes[SHIP_INDEX])?;
        if ship_model.occupied_blocks() as usize > MAX_SHIP_BLOCKS {
            return Err(format!("{ASSET_NAME}: borrowed ship exceeds block budget"));
        }
        let mut ship = logic_entity(SHIP_INDEX, ship_model, initial_pose)?;
        ship.spec.angular_speed = 0.0;
        let dock = logic_entity(DOCK_INDEX, build_dock(&dock_writes)?, initial_pose)?;

        let mut entities = Vec::with_capacity(fleet + 1);
        entities.extend([ship, dock]);
        for ordinal in 0..fleet - 1 {
            let pose = tender_pose(origin, fleet, ordinal, 0.0)?;
            let writes = tender_writes.iter().copied().chain(cargo_writes(ordinal));
            // A full independent transaction and snapshot per hull, with its
            // own occupied cargo profile. No duplicate renderer instances.
            let model = build_asset_model(ASSET_NAME, writes)?;
            entities.push(logic_entity(DOCK_INDEX + 1 + ordinal, model, pose)?);
        }
        let replay = Self {
            camera_keys,
            last_tick: 0,
            harbor_fleet: Some(fleet),
        };
        let mut camera = Camera::new(DVec3::ZERO);
        (camera.position, camera.yaw, camera.pitch) = replay.camera_pose(initial_pose, 0)?;
        let world = DemoWorld {
            entities,
            origin,
            simulation_time: 0.0,
        };
        Ok((replay, world, camera))
    }
}

pub(super) fn ship_pose(origin: DVec3, time: f64) -> Result<RigidPose, String> {
    RigidPose::new(
        origin + DVec3::Y * (HARBOR_SPEED_MPS * time),
        DQuat::IDENTITY,
    )
    .map_err(|error| format!("GS0 harbor ship pose: {error:?}"))
}

pub(super) fn tender_pose(
    origin: DVec3,
    fleet: usize,
    ordinal: usize,
    time: f64,
) -> Result<RigidPose, String> {
    // The sparse fleet spans the same time window as the dense fleet, rather
    // than exhausting its traffic in the first two rows of the replay.
    let row = if fleet == 10 {
        ordinal * 2
    } else {
        ordinal / TENDERS_PER_ROW
    };
    let x = if ordinal.is_multiple_of(2) {
        -TENDER_LANE_X
    } else {
        TENDER_LANE_X
    };
    let y = FIRST_ROW_Y + ROW_SPACING_Y * row as f64 - HARBOR_SPEED_MPS * time;
    let z = TENDER_LAYER_Z * ((ordinal / 2) % 3) as f64;
    RigidPose::new(origin + DVec3::new(x, y, z), TENDER_ROTATION)
        .map_err(|error| format!("GS0 harbor tender {ordinal} pose: {error:?}"))
}

fn cargo_writes(ordinal: usize) -> impl Iterator<Item = BoxWrite> {
    // Six isolated deck positions, each empty, short or tall. Multiplication
    // by 41 permutes the 3^6 profiles, so 1..=99 yields unique nonempty solids,
    // not merely different materials or model metadata.
    let mut profile = ((ordinal + 1) * 41) % 3_usize.pow(6);
    (0..6).filter_map(move |slot| {
        let height = [0, 7, 14][profile % 3];
        profile /= 3;
        if height == 0 {
            return None;
        }
        let x = -11 + (slot % 2) * 12;
        let y = -29 + (slot / 2) * 12;
        let material = [25, 26, 30, 31][(slot as usize + ordinal) % 4];
        Some(BoxWrite {
            bounds: Aabb {
                min: IVec3::new(x, y, 3),
                max: IVec3::new(x + 9, y + 8, 2 + height),
            },
            symbol: Symbol::new(Shape::Full as u8, material),
            line: 0,
        })
    })
}

fn build_dock(writes: &[BoxWrite]) -> Result<voxel::VoxelModel, String> {
    build_asset_model(
        ASSET_NAME,
        DOCK_TILES.into_iter().flat_map(|tile| {
            let offset = IVec3::Y * (tile * DOCK_TILE_Y);
            writes.iter().map(move |&write| BoxWrite {
                bounds: Aabb {
                    min: write.bounds.min + offset,
                    max: write.bounds.max + offset,
                },
                ..write
            })
        }),
    )
}

fn validate_layout(dock: &[BoxWrite], tender: &[BoxWrite]) -> Result<(), String> {
    if dock.is_empty() || tender.is_empty() {
        return Err(format!(
            "{ASSET_NAME}: dock and tender geometry are required"
        ));
    }
    let error = |write: &BoxWrite, message| format!("{ASSET_NAME}:{}: {message}", write.line);
    let mut dock_budget = MAX_DOCK_TILE_VOXEL_WRITES;
    let mut touched = HashSet::new();
    for write in dock {
        let Aabb { min, max } = write.bounds;
        if min.y < 0 || max.y >= DOCK_TILE_Y {
            return Err(error(write, "dock box outside its 80 m tile"));
        }
        if !write.symbol.is_air()
            && max.x >= -DOCK_SHORE_X
            && min.x < DOCK_SHORE_X
            && min.z < DOCK_OVERHEAD_Z
        {
            return Err(error(write, "dock geometry intrudes into the channel"));
        }
        dock_budget = dock_budget
            .checked_sub(box_volume(write.bounds))
            .ok_or_else(|| error(write, "dock tile exceeds voxel write budget"))?;
        for coord in voxels(Aabb {
            min: CellCoord::containing(min).0,
            max: CellCoord::containing(max).0,
        }) {
            touched.insert(coord);
            if touched.len() > MAX_DOCK_TILE_BLOCKS {
                return Err(error(write, "dock tile exceeds block budget"));
            }
        }
    }
    let mut tender_budget = MAX_TENDER_VOXEL_WRITES;
    for write in tender {
        if !TENDER_LIMITS.contains(write.bounds.min) || !TENDER_LIMITS.contains(write.bounds.max) {
            return Err(error(write, "tender box outside its traffic envelope"));
        }
        tender_budget = tender_budget
            .checked_sub(box_volume(write.bounds))
            .ok_or_else(|| error(write, "tender exceeds voxel write budget"))?;
    }
    Ok(())
}

fn box_volume(bounds: Aabb) -> u64 {
    // Callers restricted Y or all axes; parsing also bounded block coordinates.
    (bounds.max - bounds.min + IVec3::ONE)
        .to_array()
        .map(|n| n as u64)
        .into_iter()
        .product()
}

#[cfg(test)]
mod tests;
