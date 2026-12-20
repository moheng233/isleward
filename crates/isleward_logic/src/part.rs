use glam::{DVec3, IVec3};
use std::{
    collections::BTreeMap,
    sync::{Arc, Weak},
};
use voxel::{Orientation, model::I3Ops};

mod geometry;
mod index;

pub use geometry::{Attachment, CellBox, MeterBox, PartDefinition};
pub(crate) use index::{Blocks, Directory, MAX_BUCKETS, visit_voxels, voxel_overlap};
pub use isleward_flora::TreeConfig;

#[derive(Debug)]
struct Definition {
    name: Arc<str>,
    data: PartDefinition,
}

#[derive(Clone, Debug)]
pub struct PartType(Arc<Definition>);

impl PartType {
    pub fn same_definition(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }

    pub fn name(&self) -> &str {
        &self.0.name
    }

    pub fn definition(&self) -> &PartDefinition {
        &self.0.data
    }
}

#[derive(Default)]
pub struct PartRegistry {
    entries: BTreeMap<Arc<str>, PartType>,
}

impl PartRegistry {
    pub fn register(&mut self, name: &str, data: PartDefinition) -> Result<PartType, String> {
        let (namespace, path) = name.split_once(':').ok_or("missing namespace")?;
        if namespace.is_empty()
            || namespace.contains('/')
            || path.contains(':')
            || path.split('/').any(|s| matches!(s, "" | "." | ".."))
            || name.chars().any(|c| c.is_whitespace() || c.is_control())
        {
            return Err(format!("invalid part name: {name}"));
        }
        if self.entries.contains_key(name) {
            return Err(format!("duplicate part definition: {name}"));
        }
        let name: Arc<str> = name.into();
        let handle = PartType(Arc::new(Definition {
            name: name.clone(),
            data,
        }));
        self.entries.insert(name, handle.clone());
        Ok(handle)
    }

    pub fn get(&self, name: &str) -> Option<&PartType> {
        self.entries.get(name)
    }

    pub(crate) fn instantiate(
        &self,
        last: &mut u64,
        placement: Placement,
    ) -> Result<PartInstance, String> {
        if !self
            .get(placement.kind.name())
            .is_some_and(|entry| entry.same_definition(&placement.kind))
        {
            return Err("foreign part definition".into());
        }
        let resolved = placement.into_resolved()?;
        *last = last.checked_add(1).ok_or("part id overflow")?;
        Ok(PartInstance {
            key: PartKey(*last),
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
}

impl Placement {
    pub fn new(kind: PartType, target: IVec3, orientation: Orientation) -> Self {
        Self {
            kind,
            target,
            orientation,
            config: PartConfig::Default,
        }
    }

    pub fn occupancy(&self) -> Result<Vec<CellBox>, String> {
        Ok(self.resolve()?.occupancy().collect())
    }

    pub fn resolve(&self) -> Result<ResolvedPlacement, String> {
        self.clone().into_resolved()
    }

    fn into_resolved(self) -> Result<ResolvedPlacement, String> {
        let local = InstanceVariant::resolve(self.kind.definition(), self.config)?;
        let at = local
            .geometry(&self.kind)
            .place(self.target, self.orientation)?;
        Ok(ResolvedPlacement {
            kind: self.kind,
            at,
            local,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PartKey(u64);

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
}

impl ResolvedPlacement {
    pub fn kind(&self) -> &PartType {
        &self.kind
    }

    pub fn orientation(&self) -> Orientation {
        self.at.orientation()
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

#[derive(Default)]
pub(crate) struct PartModel {
    pub current: Arc<PartVersion>,
}

impl PartModel {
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
