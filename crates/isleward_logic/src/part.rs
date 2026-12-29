use glam::{DVec3, IVec3};
use std::sync::{Arc, Weak};
use voxel::{Orientation, model::I3Ops};

mod definitions;
mod geometry;
mod index;

pub use definitions::{PartDefinitions, PartType};
pub use geometry::{Attachment, CellBox, MeterBox, PartDefinition};
pub(crate) use index::{Blocks, Directory, MAX_BUCKETS, visit_voxels, voxel_overlap};
pub use isleward_defs::PartId;
pub use isleward_flora::TreeConfig;

impl PartDefinitions {
    pub(crate) fn instantiate(
        &self,
        ids: &mut isleward_ecs::IdSource,
        placement: Placement,
    ) -> Result<PartInstance, String> {
        if !self.contains(placement.kind) {
            return Err("foreign part definition".into());
        }
        let resolved = placement.into_resolved()?;
        Ok(PartInstance {
            key: PartKey(ids.issue().ok_or("part id overflow")?),
            resolved,
        })
    }
}

#[derive(Clone, Debug)]
pub enum PartConfig {
    Default,
    Tree(TreeConfig),
}

#[derive(Clone, Debug)]
pub struct Placement {
    pub kind: PartType,
    pub target: IVec3,
    pub orientation: Orientation,
    pub config: PartConfig,
    pub support: Option<IVec3>,
}

impl Placement {
    pub fn new(kind: PartType, target: IVec3, orientation: Orientation) -> Self {
        Self {
            kind,
            target,
            orientation,
            config: PartConfig::Default,
            support: None,
        }
    }

    pub fn supported_by(mut self, cell: IVec3) -> Self {
        self.support = Some(cell);
        self
    }

    pub fn occupancy(&self) -> Result<Vec<CellBox>, String> {
        Ok(self.resolve()?.occupancy().collect())
    }

    pub fn resolve(&self) -> Result<ResolvedPlacement, String> {
        self.clone().into_resolved()
    }

    fn into_resolved(self) -> Result<ResolvedPlacement, String> {
        let normal = IVec3::from_array(self.orientation.axes()[2].map(i32::from));
        if self
            .support
            .is_some_and(|cell| cell.checked_add(normal) != Some(self.target))
        {
            return Err("support is not on the mounting face".into());
        }
        let local = InstanceVariant::resolve(self.kind.definition(), self.config)?;
        let at = local
            .geometry(&self.kind)
            .place(self.target, self.orientation)?;
        Ok(ResolvedPlacement {
            kind: self.kind,
            at,
            local,
            support: self.support,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PartKey(u64);

impl PartKey {
    pub(crate) fn as_u64(self) -> u64 {
        self.0
    }
}

#[derive(Clone, Debug)]
enum InstanceVariant {
    Default,
    Recolored { foliage: [u8; 3], bark: [u8; 3] },
    Derived(Arc<PartDefinition>),
}

impl InstanceVariant {
    fn resolve(definition: &PartDefinition, config: PartConfig) -> Result<Self, String> {
        let PartConfig::Tree(params) = config else {
            return Ok(Self::Default);
        };
        let base = definition
            .default_tree_config()
            .ok_or("not a tree definition")?;
        if params == base {
            return Ok(Self::Default);
        }
        let TreeConfig { foliage, bark, .. } = params;
        let recolored = TreeConfig {
            foliage,
            bark,
            ..base
        };
        if params == recolored {
            return Ok(Self::Recolored { foliage, bark });
        }
        Ok(Self::Derived(Arc::new(PartDefinition::tree(params)?)))
    }

    fn geometry<'a>(&'a self, kind: &'a PartType) -> &'a PartDefinition {
        match self {
            Self::Derived(data) => data,
            _ => kind.definition(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct ResolvedPlacement {
    kind: PartType,
    at: Attachment,
    local: InstanceVariant,
    support: Option<IVec3>,
}

impl ResolvedPlacement {
    pub(crate) fn supported_on(&self, mut read: impl FnMut(IVec3) -> voxel::Symbol) -> bool {
        let Some(cell) = self.support else {
            return false;
        };
        let normal = IVec3::from_array(self.orientation().axes()[2].map(i32::from));
        isleward_physics::topology::connected(read(cell), voxel::Symbol::cube(0), normal)
    }

    pub fn kind(&self) -> &PartType {
        &self.kind
    }

    pub fn orientation(&self) -> Orientation {
        self.at.orientation()
    }

    pub fn collision(&self) -> impl Iterator<Item = MeterBox> {
        self.geometry().collision(self.at)
    }

    fn geometry(&self) -> &PartDefinition {
        self.local.geometry(&self.kind)
    }

    pub fn tree_config(&self) -> Option<TreeConfig> {
        let mut config = self.geometry().default_tree_config()?;
        if let InstanceVariant::Recolored { foliage, bark } = self.local {
            config.foliage = foliage;
            config.bark = bark;
        }
        Some(config)
    }

    pub fn extent(&self) -> CellBox {
        self.geometry().extent(self.at)
    }

    pub fn occupancy(&self) -> impl Iterator<Item = CellBox> {
        self.geometry().occupancy(self.at)
    }

    pub fn origin_vertex(&self) -> IVec3 {
        self.geometry().pivot(self.at)
    }
}

#[derive(Clone, Debug)]
pub struct PartInstance {
    key: PartKey,
    resolved: ResolvedPlacement,
}

impl PartInstance {
    pub(crate) fn supported_on(&self, model: &voxel::ModelVersion) -> bool {
        self.resolved.supported_on(|cell| model.symbol_at(cell))
    }

    pub fn resolved(&self) -> &ResolvedPlacement {
        &self.resolved
    }

    pub(crate) fn relocated(
        &self,
        orientation: Orientation,
        cell: impl Fn(IVec3) -> Option<IVec3>,
    ) -> Result<Self, String> {
        let geometry = self.geometry();
        let target = cell(geometry.target(self.attachment())).ok_or("part target overflow")?;
        let at = geometry.attach(target, orientation)?;
        let support = self
            .support()
            .map(|p| cell(p).ok_or("part support overflow"))
            .transpose()?;
        let mut moved = self.clone();
        moved.resolved.at = at;
        moved.resolved.support = support;
        Ok(moved)
    }

    pub fn support(&self) -> Option<IVec3> {
        self.resolved.support
    }

    pub fn key(&self) -> PartKey {
        self.key
    }

    pub fn kind(&self) -> &PartType {
        self.resolved.kind()
    }

    pub fn attachment(&self) -> Attachment {
        self.resolved.at
    }

    pub fn geometry(&self) -> &PartDefinition {
        self.resolved.geometry()
    }

    pub fn tree_config(&self) -> Option<TreeConfig> {
        self.resolved.tree_config()
    }

    pub fn extent(&self) -> CellBox {
        self.resolved.extent()
    }

    pub fn occupancy(&self) -> impl Iterator<Item = CellBox> {
        self.resolved.occupancy()
    }

    pub fn collision(&self) -> impl Iterator<Item = MeterBox> {
        self.geometry().collision(self.attachment())
    }

    pub fn pickup(&self) -> impl Iterator<Item = MeterBox> {
        self.geometry().pickup(self.attachment())
    }

    pub fn point(&self, local: DVec3) -> DVec3 {
        self.geometry().point(self.attachment(), local)
    }

    pub fn origin_vertex(&self) -> IVec3 {
        self.resolved.origin_vertex()
    }

    pub(crate) fn same_installation(&self, other: &Self) -> bool {
        self.key == other.key
            && self.attachment() == other.attachment()
            && self.support() == other.support()
            && self.kind().same_definition(other.kind())
            && std::ptr::eq(self.geometry(), other.geometry())
            && self.tree_config() == other.tree_config()
    }
}

#[derive(Clone, Debug)]
pub enum PartChange {
    Remove(PartInstance),
    Install(PartInstance),
}

#[derive(Default)]
pub struct PartVersion {
    version: u64,
    previous: Weak<Self>,
    directory: Directory,
    changes: Vec<PartChange>,
}

impl PartVersion {
    pub fn version(&self) -> u64 {
        self.version
    }

    pub fn changes_since(&self, base: &Arc<Self>) -> Option<&[PartChange]> {
        self.previous
            .ptr_eq(&Arc::downgrade(base))
            .then_some(&self.changes)
    }

    pub fn len(&self) -> usize {
        self.directory.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn get(&self, key: PartKey) -> Option<&PartInstance> {
        self.directory.get(key)
    }

    pub fn iter(&self) -> impl Iterator<Item = &PartInstance> {
        self.directory.iter()
    }

    pub fn in_block(&self, block: IVec3) -> impl Iterator<Item = &PartInstance> {
        self.directory.in_block(block)
    }

    pub fn occupant(&self, cell: IVec3) -> Option<PartKey> {
        if self.is_empty() {
            return None;
        }
        self.in_block(cell.block())
            .find(|p| p.occupancy().any(|b| b.contains(cell)))
            .map(PartInstance::key)
    }

    pub fn collisions(&self, bounds: MeterBox) -> Vec<PartKey> {
        self.directory.collisions(bounds)
    }

    pub fn overlaps(&self, bounds: CellBox) -> bool {
        bounds.min.cmplt(bounds.max).all() && self.directory.overlaps(bounds)
    }

    pub(crate) fn visit_occupied(&self, bounds: CellBox, visit: impl FnMut(PartKey, CellBox)) {
        self.directory.visit_occupied(bounds, visit);
    }
}

#[derive(Clone, Default)]
pub(crate) struct PartModel {
    pub current: Arc<PartVersion>,
}

impl PartModel {
    pub(crate) fn duplicate(&self, ids: &mut isleward_ecs::IdSource) -> Result<Self, String> {
        let mut version = PartVersion::default();
        for part in self.current.iter() {
            version.directory.insert(&PartInstance {
                key: PartKey(ids.issue().ok_or("part id overflow")?),
                resolved: part.resolved.clone(),
            })?;
        }
        Ok(Self {
            current: Arc::new(version),
        })
    }

    pub fn prepare(&self, changes: Vec<PartChange>) -> Result<Arc<PartVersion>, String> {
        let mut directory = self.current.directory.clone();
        for change in &changes {
            match change {
                PartChange::Remove(part) => directory.remove(part)?,
                PartChange::Install(part) => directory.insert(part)?,
            }
        }
        Ok(Arc::new(PartVersion {
            previous: Arc::downgrade(&self.current),
            version: self
                .current
                .version
                .checked_add(1)
                .ok_or("part version overflow")?,
            directory,
            changes,
        }))
    }
}
