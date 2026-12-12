//! R5 scale inputs. GPU creation/rendering is called only by the eventual
//! E2 runner; the plan and authority-model tests need no device.

pub mod plan;

mod audit;
mod command;
mod perf;
mod probes;

pub use command::{Command, run};

use bootstarp_render::scene::RigidPose;
use glam::{DQuat, DVec3, IVec3};
use std::sync::Arc;
use voxel::{ModelVersion, Shape, Symbol, VoxelModel};
pub use voxel_render::gpu::e2_resolve::r5::Asset as Installed;
use voxel_render::gpu::{
    e2_m1::{Engine, StoreConfig},
    e2_resolve::{Camera, Renderer},
    tree64_pool::PoolConfig,
};

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

pub const TAPE_SHA256: &str = "cfb860f0c878a3e6527ef7a88550b59d41050c9608615c9ef29dcffdc5dacbaf";
pub const INITIAL_HULL_VOXELS: u64 = 133_817;
pub const SMALL_POOL: PoolConfig = PoolConfig {
    node: 64 << 10,
    brick_header: 64 << 10,
    brick_payload: [64 << 10; 3],
};
pub const SMALL_STORE: StoreConfig = StoreConfig {
    logical: 32,
    slots: 64,
    blocks: 256,
};
pub const HULL_POOL: PoolConfig = PoolConfig {
    node: 8 << 20,
    brick_header: 8 << 20,
    brick_payload: [8 << 20; 3],
};
pub const EDIT_CELL: IVec3 = IVec3::new(0, 0, -2);

enum Authority {
    Frozen(Arc<ModelVersion>),
    Independent(VoxelModel),
}

pub struct Asset {
    pub stable_asset_id: u64,
    pub pool: PoolConfig,
    pub store: StoreConfig,
    source: Authority,
}

impl Asset {
    pub fn snapshot(&self) -> Arc<ModelVersion> {
        match &self.source {
            Authority::Frozen(v) => v.clone(),
            Authority::Independent(m) => m.snapshot(),
        }
    }

    /// Integration calls exactly once per unique asset, never once per placement.
    /// `resident_identity` is supplied by the owning runner for this allocation.
    pub fn install(
        &self,
        engine: &Engine,
        render: &Renderer,
        resident_identity: u64,
    ) -> Result<Installed> {
        Installed::load(
            engine,
            render,
            self.snapshot(),
            self.pool,
            self.store,
            self.stable_asset_id,
            resident_identity,
        )
    }
}

pub struct Fixture {
    pub plan: plan::Plan,
    pub assets: Vec<Asset>,
    pub camera: Camera,
    pub poses: Vec<RigidPose>,
}

impl Fixture {
    /// Use the original fixture's initial entity-1 ModelVersion after its
    /// existing tape SHA/FNV verification. The digest is passed as provenance.
    pub fn shared(plan: plan::Plan, hull: Arc<ModelVersion>, tape_sha256: &str) -> Result<Self> {
        if plan.mode() != plan::AssetMode::SharedFrozenHull
            || tape_sha256 != TAPE_SHA256
            || hull.occupied_voxels() != INITIAL_HULL_VOXELS
        {
            return Err("R5 shared mode requires the frozen initial mechanical hull".into());
        }
        let asset = Asset {
            stable_asset_id: 1,
            pool: HULL_POOL,
            store: StoreConfig::SHIP,
            source: Authority::Frozen(hull),
        };
        Self::finish(plan, vec![asset])
    }

    pub fn independent(plan: plan::Plan) -> Result<Self> {
        if plan.mode() != plan::AssetMode::IndependentSmall {
            return Err("R5 independent mode needs its own plan".into());
        }
        let mut assets = Vec::new();
        assets.try_reserve_exact(plan.unique_assets())?;
        for i in 0..plan.unique_assets() {
            let mut source = VoxelModel::empty();
            let mut tx = source.begin_edit();
            tx.fill(
                IVec3::new(-7, -3, -2),
                IVec3::new(7, 3, 2),
                Symbol::new(1, 1 + i as u8),
            )
            .map_err(|e| format!("R5 small hull {i}: {e:?}"))?;
            tx.set(
                IVec3::new(i as i32 % 5 - 2, 0, 3),
                Symbol::new(Shape::RampUpXPos as u8, 129 + i as u8),
            )
            .map_err(|e| format!("R5 small hull feature {i}: {e:?}"))?;
            tx.publish();
            assets.push(Asset {
                stable_asset_id: 1000 + i as u64,
                pool: SMALL_POOL,
                store: SMALL_STORE,
                source: Authority::Independent(source),
            });
        }
        Self::finish(plan, assets)
    }

    fn finish(plan: plan::Plan, assets: Vec<Asset>) -> Result<Self> {
        let mut poses = Vec::new();
        poses.try_reserve_exact(plan.entities().len())?;
        let center = if plan.mode() == plan::AssetMode::SharedFrozenHull {
            let bounds = assets[0]
                .snapshot()
                .aabb()
                .ok_or("R5 frozen hull has no AABB")?;
            (bounds.min.as_dvec3() + bounds.max.as_dvec3() + DVec3::ONE)
                * (0.5 * voxel_render::scene::METERS_PER_VOXEL)
        } else {
            DVec3::ZERO
        };
        for e in plan.entities() {
            poses.push(
                RigidPose::new(DVec3::from_array(e.translation_m) - center, DQuat::IDENTITY)
                    .map_err(|x| format!("R5 placement {}: {x:?}", e.stable_id))?,
            );
        }
        let camera = Camera {
            eye: DVec3::ZERO,
            forward: DVec3::Z,
            up: DVec3::Y,
            near: 0.025,
            far: 512.0,
            fov_y: 60.0_f64.to_radians(),
            width: plan::WIDTH,
            height: plan::HEIGHT,
        };
        Ok(Self {
            plan,
            assets,
            camera,
            poses,
        })
    }

    /// One real CPU content revision. The runner explicitly submits the returned
    /// authority via Resident::edit, rebuilds B edges, and observes the receipt.
    pub fn edit_independent(&mut self, entity: u64, material: u8) -> Result<Arc<ModelVersion>> {
        if material == 0 {
            return Err("R5 independent edits must keep a nonzero test material".into());
        }
        let p = self
            .plan
            .entities()
            .iter()
            .find(|p| p.stable_id == entity)
            .ok_or("R5 no such entity")?;
        let Authority::Independent(source) = &mut self.assets[p.asset].source else {
            return Err("R5 shared hull is immutable and cannot fake per-instance edits".into());
        };
        if source.symbol_at(EDIT_CELL) == Symbol::new(1, material) {
            return Err("R5 edit must change the selected cell".into());
        }
        let mut tx = source.begin_edit();
        tx.set(EDIT_CELL, Symbol::new(1, material))
            .map_err(|e| format!("R5 independent edit: {e:?}"))?;
        tx.publish();
        Ok(source.snapshot())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn independent_mode_builds_one_hundred_models_and_preserves_other_versions() {
        let plan = plan::Plan::new(
            100,
            plan::AssetMode::IndependentSmall,
            plan::Arrangement::Grid,
        )
        .unwrap();
        let mut fixture = Fixture::independent(plan).unwrap();
        assert_eq!(fixture.assets.len(), 100);
        assert_eq!(fixture.poses.len(), 100);
        let old = fixture
            .assets
            .iter()
            .map(Asset::snapshot)
            .collect::<Vec<_>>();
        for (i, source) in old.iter().enumerate() {
            assert!(source.occupied_voxels() > 0);
            assert_eq!(source.symbol_at(EDIT_CELL), Symbol::new(1, 1 + i as u8));
            assert!(!old[..i].iter().any(|v| Arc::ptr_eq(v, source)));
        }
        let a = fixture.edit_independent(1, 240).unwrap();
        let b = fixture.edit_independent(100, 241).unwrap();
        assert!(a.version() > old[0].version());
        assert!(b.version() > old[99].version());
        assert_eq!(a.symbol_at(EDIT_CELL), Symbol::new(1, 240));
        assert_eq!(b.symbol_at(EDIT_CELL), Symbol::new(1, 241));
        assert_eq!(old[0].symbol_at(EDIT_CELL), Symbol::new(1, 1));
        assert_eq!(old[99].symbol_at(EDIT_CELL), Symbol::new(1, 100));
        for (asset, old) in fixture.assets[1..99].iter().zip(&old[1..99]) {
            assert!(Arc::ptr_eq(&asset.snapshot(), old));
        }
    }
}
