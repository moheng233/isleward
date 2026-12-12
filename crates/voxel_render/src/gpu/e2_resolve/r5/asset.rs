//! An R5 asset owns the only legal Resident/edge pair. No public constructor
//! can assemble a Resident with edges from another same-revision asset.

use crate::gpu::{
    e2_m1::{EditOptions, EditRecord, Engine, Resident, Snapshot, StoreConfig},
    tree64_pool::PoolConfig,
};
use bootstarp_render::scene::RigidPose;
use std::{sync::Arc, time::Instant};
use voxel::ModelVersion;

use super::super::{EdgeTable, Renderer};
use super::{
    protocol::{EntityVersion, Generation},
    runner::{Instance, Result},
};

pub struct Asset {
    identity: (u64, u64),
    pool: PoolConfig,
    config: StoreConfig,
    model: Arc<ModelVersion>,
    resident: Resident,
    mesh: Snapshot,
    edges: EdgeTable,
    usable: bool,
    rebuild: Option<Arc<ModelVersion>>,
}

impl Asset {
    pub fn load(
        engine: &Engine,
        render: &Renderer,
        model: Arc<ModelVersion>,
        pool: PoolConfig,
        config: StoreConfig,
        asset_id: u64,
        resident_id: u64,
    ) -> Result<Self> {
        let (resident, _) = Resident::load(engine, model.clone(), pool, config, [0; 256])?;
        let mesh = resident.snapshot(engine)?;
        let edges = render.edges(&resident, &mesh)?;
        Ok(Self {
            identity: (asset_id, resident_id),
            pool,
            config,
            model,
            resident,
            mesh,
            edges,
            usable: true,
            rebuild: None,
        })
    }

    pub fn identity(&self) -> (u64, u64) {
        self.identity
    }
    pub fn pool(&self) -> PoolConfig {
        self.pool
    }
    pub fn config(&self) -> StoreConfig {
        self.config
    }
    pub fn model(&self) -> &Arc<ModelVersion> {
        &self.model
    }
    pub(super) fn resident(&self) -> &Resident {
        &self.resident
    }
    pub(super) fn edges(&self) -> &EdgeTable {
        &self.edges
    }
    pub fn snapshot(&self) -> &Snapshot {
        &self.mesh
    }
    pub fn resident_revision(&self) -> u64 {
        self.resident.revision()
    }
    pub fn retirement_count(&self) -> usize {
        self.resident.pending_retirements()
    }
    pub fn pool_usage(&self) -> crate::gpu::tree64_pool::PoolUsage {
        self.resident.tree().usage()
    }
    pub(super) fn usable(&self) -> bool {
        self.usable
    }

    pub fn instance(&self, stable_id: u64, pose: RigidPose, pose_epoch: u64) -> Instance<'_> {
        let (asset_id, resident_id) = self.identity;
        let g = Generation {
            asset_id,
            resident_id,
            revision: self.model.version(),
        };
        Instance {
            version: EntityVersion {
                stable_id,
                geometry: g,
                edges: g,
                pose_epoch,
            },
            pose,
            asset: self,
        }
    }

    /// Borrowing the Asset mutably cannot coexist with either a live Frame or
    /// an unsubmitted recorded command. After queue submission an archived old
    /// image can survive this edit but cannot encode another old draw.
    pub fn edit(
        &mut self,
        engine: &Engine,
        render: &Renderer,
        new: Arc<ModelVersion>,
    ) -> Result<EditRecord> {
        let out = self.apply(engine, new)?;
        self.rebuild_edges(engine, render)?;
        Ok(out)
    }

    fn apply(&mut self, engine: &Engine, new: Arc<ModelVersion>) -> Result<EditRecord> {
        if !self.usable {
            return Err("R5 blocked Resident needs an edge rebuild or independent reload".into());
        }
        if new.version() <= self.model.version() {
            return Err("R5 edit revision is not newer".into());
        }
        self.usable = false;
        let out = self
            .resident
            .edit(
                engine,
                new.clone(),
                EditOptions {
                    ready: Instant::now(),
                    stamps: None,
                    audit: true,
                },
            )?
            .ok_or("R5 expected a real Resident edit")?;
        if out.faults != 0 || out.revision != new.version() {
            return Err(format!("R5 edit failed: {out:?}").into());
        }
        self.rebuild = Some(new);
        Ok(out)
    }

    /// Explicit audit fault immediately after a real confirmed Resident edit.
    #[doc(hidden)]
    pub fn probe_edit_without_edges(
        &mut self,
        engine: &Engine,
        new: Arc<ModelVersion>,
    ) -> Result<()> {
        self.apply(engine, new)?;
        Err("R5 injected post-confirm edge rebuild failure".into())
    }

    /// Retry only a known-confirmed edit. An error in Resident::edit itself
    /// (including post-confirm observation loss) conservatively requires reload.
    pub fn rebuild_edges(&mut self, engine: &Engine, render: &Renderer) -> Result<()> {
        let new = self
            .rebuild
            .as_ref()
            .ok_or("R5 no known-confirmed revision available for edge rebuild")?;
        if self.resident.revision() != new.version() {
            return Err("R5 recovery revision no longer resident".into());
        }
        let mesh = self.resident.snapshot(engine)?;
        let edges = render.edges(&self.resident, &mesh)?;
        self.model = self.rebuild.take().expect("verified pending R5 edit");
        self.mesh = mesh;
        self.edges = edges;
        self.usable = true;
        Ok(())
    }

    pub fn drain(&mut self, engine: &Engine) -> Result<()> {
        Ok(self.resident.drain(engine)?)
    }
}
