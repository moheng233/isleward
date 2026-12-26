use glam::{DVec3, IVec3};
use isleward_logic::part::{PartChange, PartInstance, PartKey, PartType, PartVersion, TreeConfig};
use part_render::{
    Instance, Instances, Mesh, PartPipeline, PieceEncoding, PieceTransform, PieceVertex, Vertex,
};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

mod ghost;
mod lod;
mod scan;
mod tree;

pub(super) use ghost::GhostView;
pub(super) use lod::Projection;
use lod::{LEVELS, Level};
pub use lod::{MeshLod, PartPageSize};
pub(super) use scan::{ScanView, Scans};

const TREE_THRESHOLDS: [f64; LEVELS] = [f64::INFINITY, 112., 44., 16.];
type TreeMesh = (Vec<PieceVertex>, Vec<u32>);
pub(super) type MeshData<'a> = (&'a [Vertex], &'a [u32]);

pub(super) enum MeshSource<'a> {
    Rigid(&'a [Vertex], &'a [u32], &'a [MeshLod<'a>]),
    Rotor {
        seat: MeshData<'a>,
        assembled: MeshData<'a>,
        dial: MeshData<'a>,
    },
    Tree([TreeMesh; LEVELS], PieceEncoding),
}

impl MeshSource<'_> {
    pub fn tree(encoding: PieceEncoding) -> Self {
        Self::Tree(
            std::array::from_fn(|level| match level {
                0 => tree::topology(),
                _ => tree::simplified(level),
            }),
            encoding,
        )
    }

    pub fn bytes(&self) -> u64 {
        match self {
            Self::Rotor {
                seat,
                assembled,
                dial,
            } => {
                [seat, assembled, dial]
                    .into_iter()
                    .map(|(v, i)| (size_of_val(*v) + size_of_val(*i)) as u64)
                    .sum::<u64>()
                    + Instances::STRIDE
            }
            Self::Rigid(v, i, lods) => {
                (size_of_val(*v)
                    + size_of_val(*i)
                    + lods
                        .iter()
                        .map(|l| size_of_val(l.vertices) + size_of_val(l.indices))
                        .sum::<usize>()) as u64
            }
            Self::Tree(levels, _) => levels
                .iter()
                .map(|(v, i)| {
                    v.len() as u64 * Mesh::SEGMENTED_VERTEX_STRIDE + size_of_val(&i[..]) as u64
                })
                .sum(),
        }
    }
}

#[derive(Default, Debug, Clone, Copy)]
pub struct PartStats {
    pub meshes: usize,
    pub mesh_levels: usize,
    pub mesh_bytes: u64,
    pub instances: usize,
    pub pages: usize,
    pub visible_pages: usize,
    pub visible_instances: usize,
    pub lod_instances: [usize; LEVELS],
    pub lod_pages: [usize; LEVELS],
    pub triangles: u64,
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
    levels: Vec<Level>,
    layout: Layout,
    preview: Option<Mesh>,
}

impl Asset {
    fn preview(&self) -> &Mesh {
        self.preview.as_ref().unwrap_or(&self.levels[0].mesh)
    }
}

pub(super) struct Dial {
    pub mesh: Mesh,
    pub instances: Instances,
    pub min: DVec3,
    pub max: DVec3,
    pub triangles: u64,
}

fn bounds(vertices: &[Vertex]) -> (DVec3, DVec3) {
    let inf = DVec3::splat(f64::INFINITY);
    vertices.iter().fold((inf, -inf), |(min, max), v| {
        let p = DVec3::from_array(v.position.map(f64::from));
        (min.min(p), max.max(p))
    })
}

enum Layout {
    Rigid { min: DVec3, max: DVec3 },
    Tree(PieceEncoding),
}

impl Layout {
    fn upload(
        &self,
        device: &wgpu::Device,
        pipeline: &PartPipeline,
        data: &[Instance],
        pieces: &[PieceTransform],
    ) -> Result<Instances, String> {
        match self {
            Self::Rigid { .. } => Instances::new(device, data),
            Self::Tree(encoding) => Instances::segmented_with_encoding(
                device,
                pipeline,
                data,
                tree::PIECES as u32,
                pieces,
                *encoding,
            ),
        }
    }

    fn encoding(&self) -> Option<PieceEncoding> {
        match self {
            Self::Rigid { .. } => None,
            Self::Tree(encoding) => Some(*encoding),
        }
    }

    fn stride(&self) -> u64 {
        match self {
            Self::Rigid { .. } => Instances::STRIDE,
            Self::Tree(encoding) => Instances::STRIDE + tree::PIECES as u64 * encoding.stride(),
        }
    }
}

pub(super) struct Assets {
    names: BTreeSet<String>,
    pub dial: Option<Dial>,
    mesh_slots: Vec<Option<usize>>,
    meshes: Vec<Asset>,
    page_cells: IVec3,
}

impl Assets {
    pub fn encodings(&self) -> impl Iterator<Item = Option<PieceEncoding>> + '_ {
        self.meshes.iter().map(|m| m.layout.encoding())
    }

    pub fn new(size: PartPageSize) -> Self {
        Self {
            names: BTreeSet::new(),
            dial: None,
            mesh_slots: Vec::new(),
            meshes: Vec::new(),
            page_cells: IVec3::splat(size.meters() * 8),
        }
    }

    pub fn register(
        &mut self,
        device: &wgpu::Device,
        definition: &PartType,
        source: MeshSource<'_>,
        remaining: u64,
    ) -> Result<(u64, usize), String> {
        let name = definition.name();
        if self.names.contains(name) {
            return Err(format!("mesh already registered: {name}"));
        }
        let slot = definition.index();
        if self.mesh_slots.get(slot).is_some_and(Option::is_some) {
            return Err(format!("foreign part definition: {name}"));
        }
        let required = source.bytes();
        if required > remaining {
            return Err(format!("mesh budget exceeded: {name}"));
        }
        let mut preview = None;
        let mut extra_bytes = 0;
        let (levels, layout) = match (source, definition.definition().default_tree_config()) {
            (
                MeshSource::Rotor {
                    seat,
                    assembled,
                    dial,
                },
                None,
            ) if definition.is_rotor() => {
                let fixed = Mesh::new(device, seat.0, seat.1)?;
                let full = Mesh::new(device, assembled.0, assembled.1)?;
                let mesh = Mesh::new(device, dial.0, dial.1)?;
                let instances = Instances::new(
                    device,
                    &[instance(IVec3::ZERO, voxel::Orientation::default())],
                )?;
                extra_bytes = full.bytes() + mesh.bytes() + instances.bytes();
                let (min, max) = bounds(dial.0);
                self.dial = Some(Dial {
                    mesh,
                    instances,
                    min,
                    max,
                    triangles: (dial.1.len() / 3) as u64,
                });
                preview = Some(full);
                let (min, max) = bounds(assembled.0);
                (
                    vec![Level::new(fixed, seat.1, f64::INFINITY)],
                    Layout::Rigid { min, max },
                )
            }
            (MeshSource::Rigid(vertices, indices, lods), None) => {
                if lods.len() >= LEVELS {
                    return Err(format!("too many mesh levels: {name}"));
                }
                let mut previous = f64::INFINITY;
                for lod in lods {
                    if !(lod.below_pixels > 0. && lod.below_pixels < previous) {
                        return Err(format!("invalid LOD thresholds: {name}"));
                    }
                    previous = lod.below_pixels;
                }
                let mut levels = Vec::with_capacity(1 + lods.len());
                let mut min = DVec3::splat(f64::INFINITY);
                let mut max = -min;
                for (v, i, threshold) in std::iter::once((vertices, indices, f64::INFINITY))
                    .chain(lods.iter().map(|l| (l.vertices, l.indices, l.below_pixels)))
                {
                    levels.push(Level::new(Mesh::new(device, v, i)?, i, threshold));
                    let (lo, hi) = bounds(v);
                    min = min.min(lo);
                    max = max.max(hi);
                }
                (levels, Layout::Rigid { min, max })
            }
            (MeshSource::Tree(meshes, encoding), Some(_)) => {
                let mut levels = Vec::with_capacity(meshes.len());
                for ((v, i), threshold) in meshes.iter().zip(TREE_THRESHOLDS) {
                    let mesh = Mesh::new_segmented(device, v, i, tree::PIECES as u32)?;
                    levels.push(Level::new(mesh, i, threshold));
                }
                (levels, Layout::Tree(encoding))
            }
            _ => {
                return Err(format!(
                    "mesh does not match the registered part layout: {name}"
                ));
            }
        };
        let bytes = extra_bytes + levels.iter().map(|l| l.mesh.bytes()).sum::<u64>();
        debug_assert_eq!(bytes, required);
        let count = levels.len();
        self.names.insert(name.to_owned());
        if slot >= self.mesh_slots.len() {
            self.mesh_slots.resize(slot + 1, None);
        }
        self.mesh_slots[slot] = Some(self.meshes.len());
        self.meshes.push(Asset {
            definition: *definition,
            levels,
            layout,
            preview,
        });
        Ok((bytes, count))
    }

    fn mesh_index(&self, definition: &PartType) -> Option<usize> {
        let index = self.mesh_slots.get(definition.index()).copied().flatten()?;
        self.meshes[index]
            .definition
            .same_definition(definition)
            .then_some(index)
    }

    pub(super) fn model(
        &self,
        device: &wgpu::Device,
        pipeline: &PartPipeline,
        kind: &PartType,
        orientation: voxel::Orientation,
        tree: Option<TreeConfig>,
    ) -> Result<(Mesh, Instances, Vec<DVec3>), String> {
        let index = self
            .mesh_index(kind)
            .ok_or_else(|| format!("unregistered part model: {}", kind.name()))?;
        let asset = &self.meshes[index];
        let config = tree.or_else(|| kind.definition().default_tree_config());
        let mut pieces = Vec::new();
        let mut bounds = Vec::new();
        match (&asset.layout, config) {
            (Layout::Rigid { min, max }, None) => bounds.push((*min, *max)),
            (Layout::Tree(_), Some(config)) => {
                tree::append_bounded(config, &mut pieces, |lo, hi| {
                    bounds.push((lo.as_dvec3(), hi.as_dvec3()));
                })?
            }
            _ => {
                return Err(format!(
                    "incompatible part model configuration: {}",
                    kind.name()
                ));
            }
        }
        let data = instance(IVec3::ZERO, orientation);
        let instances = asset.layout.upload(device, pipeline, &[data], &pieces)?;
        let error = instances.max_position_quantization_error(1.);
        let axes = glam::DMat3::from_cols_array_2d(&data.axes.map(|v| v.map(f64::from)));
        let mut points = Vec::with_capacity(bounds.len() * 8);
        for (min, max) in bounds {
            for i in 0..8 {
                let corner = std::array::from_fn(|axis| {
                    if i & (1 << axis) == 0 {
                        min[axis] - error
                    } else {
                        max[axis] + error
                    }
                });
                points.push(axes * DVec3::from_array(corner));
            }
        }
        Ok((asset.preview().clone(), instances, points))
    }

    fn page(&self, part: &PartInstance) -> Result<PageId, StageError> {
        let kind = part.kind();
        let index = self.mesh_index(kind).ok_or_else(|| {
            let name = kind.name();
            if self.names.contains(name) {
                StageError::Invalid(format!("foreign part definition: {name}"))
            } else {
                StageError::Missing(name.to_owned())
            }
        })?;
        let region = part.attachment().origin().div_euclid(self.page_cells);
        Ok((index, region.to_array()))
    }
}

type PageId = (usize, [i32; 3]);

pub(super) struct Page {
    keys: Vec<PartKey>,
    instances: Instances,
    min: DVec3,
    max: DVec3,
    diameter: f64,
    level: Option<usize>,
}

impl Page {
    pub fn bytes(&self) -> u64 {
        self.instances.bytes()
    }

    fn build(
        device: &wgpu::Device,
        pipeline: &PartPipeline,
        asset: &Asset,
        source: &PartVersion,
        keys: BTreeSet<PartKey>,
    ) -> Result<Self, String> {
        let mut min = DVec3::splat(f64::INFINITY);
        let mut max = -min;
        let mut max_diagonal_sq = 0_f64;
        let mut data = Vec::with_capacity(keys.len());
        let mut pieces = Vec::new();
        if matches!(asset.layout, Layout::Tree(_)) {
            pieces.reserve(keys.len() * tree::PIECES);
        }
        for key in &keys {
            let part = source.get(*key).ok_or("stale instance page")?;
            let (lo, hi) = match asset.layout {
                Layout::Rigid { min, max } => (min, max),
                Layout::Tree(_) => {
                    tree::append(part.tree_config().ok_or("missing tree shape")?, &mut pieces)?
                }
            };
            max_diagonal_sq = max_diagonal_sq.max((hi - lo).length_squared());
            let a = part.point(lo);
            let b = part.point(hi);
            min = min.min(a).min(b);
            max = max.max(a).max(b);
            data.push(instance(
                part.origin_vertex(),
                part.attachment().orientation(),
            ));
        }
        let instances = asset.layout.upload(device, pipeline, &data, &pieces)?;
        // Unit piece bounds and signed-axis attachments preserve this per-axis error bound.
        let padding = DVec3::splat(instances.max_position_quantization_error(1.));
        Ok(Self {
            keys: keys.into_iter().collect(),
            instances,
            min: min - padding,
            max: max + padding,
            diameter: max_diagonal_sq.sqrt() + 2. * padding.length(),
            level: None,
        })
    }
}

fn instance(origin: IVec3, orientation: voxel::Orientation) -> Instance {
    Instance {
        origin: origin.to_array(),
        axes: orientation.axes().map(|v| v.map(i32::from)),
    }
}

#[derive(Default)]
pub(super) struct Pages {
    pages: BTreeMap<PageId, Page>,
    visible: Vec<(PageId, usize)>,
}

impl Pages {
    pub fn len(&self) -> usize {
        self.pages.len()
    }

    pub fn select(
        &mut self,
        assets: &Assets,
        projection: Option<Projection>,
        intersects: impl Fn(DVec3, DVec3) -> bool,
        stats: &mut PartStats,
    ) {
        self.visible.clear();
        for (&key, page) in &mut self.pages {
            if !intersects(page.min, page.max) {
                page.level = None;
                continue;
            }
            let levels = &assets.meshes[key.0].levels;
            page.level = projection.as_ref().filter(|_| levels.len() > 1).map(|p| {
                lod::select(
                    p.pixels(page.min, page.max, page.diameter),
                    page.level,
                    levels,
                )
            });
            let level = page.level.unwrap_or(0);
            self.visible.push((key, level));
            stats.visible_instances += page.keys.len();
            stats.lod_instances[level] += page.keys.len();
            stats.lod_pages[level] += 1;
            stats.triangles += levels[level].triangles * page.keys.len() as u64;
        }
        stats.visible_pages += self.visible.len();
    }

    pub fn draw(
        &self,
        pipeline: &PartPipeline,
        pass: &mut wgpu::RenderPass<'_>,
        parent: &wgpu::BindGroup,
        assets: &Assets,
    ) {
        for &(id, level) in &self.visible {
            let page = &self.pages[&id];
            pipeline.draw(
                pass,
                parent,
                &assets.meshes[id.0].levels[level].mesh,
                &page.instances,
            );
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
        pipeline: Option<&PartPipeline>,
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
        let mut available = remaining;
        for (&(asset, _), keys) in &dirty {
            let stride = assets.meshes[asset].layout.stride();
            let count = keys.len() as u64;
            if count > available / stride {
                return Err(StageError::Budget);
            }
            available -= count * stride;
            let palette = count * (stride - Instances::STRIDE);
            if palette
                > device
                    .limits()
                    .max_storage_buffer_binding_size
                    .min(device.limits().max_buffer_size)
            {
                return Err(StageError::Invalid(
                    "part palette exceeds device binding size".into(),
                ));
            }
        }
        let mut changes = BTreeMap::new();
        let mut bytes = 0;
        for (id, keys) in dirty {
            if keys.is_empty() {
                changes.insert(id, None);
                continue;
            }
            let pipeline =
                pipeline.ok_or_else(|| StageError::Invalid("missing part pipeline".into()))?;
            let page = Page::build(device, pipeline, &assets.meshes[id.0], target, keys)
                .map_err(StageError::Invalid)?;
            bytes += page.bytes();
            stats.page_uploads += 1;
            stats.uploaded_bytes += page.bytes();
            stats.peak_bytes = stats.peak_bytes.max(stats.resident_bytes() + bytes);
            changes.insert(id, Some(page));
        }
        debug_assert_eq!(bytes, remaining - available);
        Ok(Self {
            target: target.clone(),
            bytes,
            reset: delta.is_none(),
            changes,
        })
    }

    pub fn apply(self, pages: &mut Pages, retired: &mut Vec<Page>) {
        pages.visible.clear();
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
