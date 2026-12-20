use glam::{DVec3, IVec3};
use std::{
    collections::BTreeMap,
    sync::{Arc, Weak},
};
use voxel::{Orientation, model::I3Ops};

mod geometry;
mod index;

pub use geometry::{Attachment, CellBox, MeterBox, PartDefinition};
pub(crate) use index::{Directory, voxel_overlap};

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
        let Placement {
            kind,
            target,
            orientation,
        } = placement;
        if !self
            .get(kind.name())
            .is_some_and(|entry| entry.same_definition(&kind))
        {
            return Err("foreign part definition".into());
        }
        let at = kind.definition().place(target, orientation)?;
        *last = last.checked_add(1).ok_or("part id overflow")?;
        Ok(PartInstance {
            key: PartKey(*last),
            kind,
            at,
        })
    }
}

#[derive(Clone, Debug)]
pub struct Placement {
    pub kind: PartType,
    pub target: IVec3,
    pub orientation: Orientation,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PartKey(u64);

#[derive(Clone, Debug)]
pub struct PartInstance {
    key: PartKey,
    kind: PartType,
    at: Attachment,
}

impl PartInstance {
    pub fn key(&self) -> PartKey {
        self.key
    }

    pub fn kind(&self) -> &PartType {
        &self.kind
    }

    pub fn attachment(&self) -> Attachment {
        self.at
    }

    pub fn extent(&self) -> CellBox {
        self.kind.definition().extent(self.at)
    }

    pub fn occupancy(&self) -> impl Iterator<Item = CellBox> {
        self.kind.definition().occupancy(self.at)
    }

    pub fn collision(&self) -> impl Iterator<Item = MeterBox> {
        self.kind.definition().collision(self.at)
    }

    pub fn pickup(&self) -> impl Iterator<Item = MeterBox> {
        self.kind.definition().pickup(self.at)
    }

    pub fn point(&self, local: DVec3) -> DVec3 {
        self.kind.definition().point(self.at, local)
    }

    pub fn origin_vertex(&self) -> IVec3 {
        self.kind.definition().pivot(self.at)
    }

    pub(crate) fn same_installation(&self, other: &Self) -> bool {
        self.key == other.key && self.at == other.at && self.kind.same_definition(&other.kind)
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
