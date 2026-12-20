use glam::{DVec3, IVec3};
use isleward_logic::part::{PartChange, PartInstance, PartKey, PartType, PartVersion};
use part_render::{Instance, Instances, Mesh, PartPipeline, Vertex};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

#[derive(Default, Debug, Clone, Copy)]
pub struct PartStats {
    pub meshes: usize,
    pub mesh_bytes: u64,
    pub instances: usize,
    pub pages: usize,
    pub active_bytes: u64,
    pub candidate_bytes: u64,
    pub retired_bytes: u64,
    pub peak_bytes: u64,
    pub uploaded_bytes: u64,
    pub page_uploads: u64,
}

impl PartStats {
    pub fn resident_bytes(self) -> u64 {
        self.mesh_bytes + self.active_bytes + self.candidate_bytes + self.retired_bytes
    }
}

struct Asset {
    definition: PartType,
    mesh: Mesh,
    min: DVec3,
    max: DVec3,
}

#[derive(Default)]
pub(super) struct Assets {
    names: BTreeMap<String, usize>,
    meshes: Vec<Asset>,
}

impl Assets {
    pub fn register(
        &mut self,
        device: &wgpu::Device,
        definition: &PartType,
        vertices: &[Vertex],
        indices: &[u32],
        remaining: u64,
    ) -> Result<u64, String> {
        let name = definition.name();
        if self.names.contains_key(name) {
            return Err(format!("mesh already registered: {name}"));
        }
        let needed = size_of_val(vertices) as u64 + size_of_val(indices) as u64;
        if needed > remaining {
            return Err(format!("mesh budget exceeded: {name}"));
        }
        let mesh = Mesh::new(device, vertices, indices)?;
        let bytes = mesh.bytes();
        let mut min = DVec3::splat(f64::INFINITY);
        let mut max = -min;
        for v in vertices {
            let p = DVec3::from_array(v.position.map(f64::from));
            min = min.min(p);
            max = max.max(p);
        }
        self.names.insert(name.to_owned(), self.meshes.len());
        self.meshes.push(Asset {
            definition: definition.clone(),
            mesh,
            min,
            max,
        });
        Ok(bytes)
    }

    fn page(&self, part: &PartInstance) -> Result<PageId, StageError> {
        let name = part.kind().name();
        let Some(&index) = self.names.get(name) else {
            return Err(StageError::Missing(name.to_owned()));
        };
        if !self.meshes[index].definition.same_definition(part.kind()) {
            return Err(StageError::Invalid(format!(
                "foreign part definition: {name}"
            )));
        }
        let region = part.attachment().origin().div_euclid(IVec3::splat(128));
        Ok((index, region.to_array()))
    }
}

type PageId = (usize, [i32; 3]);

pub(super) struct Page {
    keys: Vec<PartKey>,
    instances: Instances,
    min: DVec3,
    max: DVec3,
}

impl Page {
    pub fn bytes(&self) -> u64 {
        self.instances.bytes()
    }

    fn build(
        device: &wgpu::Device,
        asset: &Asset,
        source: &PartVersion,
        keys: BTreeSet<PartKey>,
    ) -> Result<Self, String> {
        let mut min = DVec3::splat(f64::INFINITY);
        let mut max = -min;
        let mut data = Vec::with_capacity(keys.len());
        for key in &keys {
            let part = source.get(*key).ok_or("stale instance page")?;
            let a = part.point(asset.min);
            let b = part.point(asset.max);
            min = min.min(a).min(b);
            max = max.max(a).max(b);
            data.push(Instance {
                origin: part.origin_vertex().to_array(),
                axes: part
                    .attachment()
                    .orientation()
                    .axes()
                    .map(|v| v.map(i32::from)),
            });
        }
        let instances = Instances::new(device, &data)?;
        Ok(Self {
            keys: keys.into_iter().collect(),
            instances,
            min,
            max,
        })
    }
}

#[derive(Default)]
pub(super) struct Pages {
    pages: BTreeMap<PageId, Page>,
}

impl Pages {
    pub fn len(&self) -> usize {
        self.pages.len()
    }

    pub fn draw(
        &self,
        pipeline: &PartPipeline,
        pass: &mut wgpu::RenderPass<'_>,
        parent: &wgpu::BindGroup,
        assets: &Assets,
    ) {
        for (&(asset, _), page) in &self.pages {
            pipeline.draw(pass, parent, &assets.meshes[asset].mesh, &page.instances);
        }
    }

    pub fn bounds(&self) -> Option<(DVec3, DVec3)> {
        self.pages
            .values()
            .map(|p| (p.min, p.max))
            .reduce(|(a, b), (c, d)| (a.min(c), b.max(d)))
    }

    pub fn retire(self, retired: &mut Vec<Page>) {
        retired.extend(self.pages.into_values());
    }
}

pub(super) enum StageError {
    Missing(String),
    Budget,
    Invalid(String),
}

pub(super) struct Patch {
    pub target: Arc<PartVersion>,
    pub bytes: u64,
    reset: bool,
    changes: BTreeMap<PageId, Option<Page>>,
}

impl Patch {
    pub fn build(
        device: &wgpu::Device,
        assets: &Assets,
        old: Option<(&Arc<PartVersion>, &Pages)>,
        target: &Arc<PartVersion>,
        remaining: u64,
        stats: &mut PartStats,
    ) -> Result<Self, StageError> {
        let mut dirty = BTreeMap::<PageId, BTreeSet<PartKey>>::new();
        let delta = old
            .and_then(|(version, pages)| target.changes_since(version).map(|diff| (diff, pages)));
        if let Some((diff, pages)) = delta {
            for change in diff {
                let part = match change {
                    PartChange::Install(p) | PartChange::Remove(p) => p,
                };
                let id = assets.page(part)?;
                let keys = dirty.entry(id).or_insert_with(|| {
                    pages
                        .pages
                        .get(&id)
                        .into_iter()
                        .flat_map(|p| p.keys.iter().copied())
                        .collect()
                });
                match change {
                    PartChange::Install(_) => {
                        keys.insert(part.key());
                    }
                    PartChange::Remove(_) => {
                        keys.remove(&part.key());
                    }
                }
            }
        } else {
            for p in target.iter() {
                dirty.entry(assets.page(p)?).or_default().insert(p.key());
            }
        }
        let count = dirty.values().map(|keys| keys.len() as u64).sum::<u64>();
        if count > remaining / Instances::STRIDE {
            return Err(StageError::Budget);
        }
        let mut changes = BTreeMap::new();
        let mut bytes = 0;
        for (id, keys) in dirty {
            if keys.is_empty() {
                changes.insert(id, None);
                continue;
            }
            let page = Page::build(device, &assets.meshes[id.0], target, keys)
                .map_err(StageError::Invalid)?;
            bytes += page.bytes();
            stats.page_uploads += 1;
            stats.uploaded_bytes += page.bytes();
            stats.peak_bytes = stats.peak_bytes.max(stats.resident_bytes() + bytes);
            changes.insert(id, Some(page));
        }
        Ok(Self {
            target: target.clone(),
            bytes,
            reset: delta.is_none(),
            changes,
        })
    }

    pub fn apply(self, pages: &mut Pages, retired: &mut Vec<Page>) {
        if self.reset {
            std::mem::take(pages).retire(retired);
        }
        for (id, page) in self.changes {
            let old = match page {
                Some(page) => pages.pages.insert(id, page),
                None => pages.pages.remove(&id),
            };
            retired.extend(old);
        }
    }
}
