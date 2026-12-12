//! E2 M1 experimental resident geometry for one entity and one queue.
//! Authoritative symbols are still only in `ModelVersion`; GPU halo is transient.
mod halo;
#[doc(hidden)]
pub mod material_mode;
mod store;

use std::{
    collections::{BTreeMap, BTreeSet},
    sync::{Arc, OnceLock},
    time::{Duration, Instant},
};

use glam::IVec3;
use voxel::{ModelVersion, Slot};

use super::{
    chunk8_mesh::{self, Batch, ChunkMeta, MeshData, Mesher},
    tree64_pool::{self, EditUpload, GpuTree, PoolConfig, Ticket},
};
use halo::{Gather, GatherBatch};
use store::{Store, read_words};

pub use material_mode::MaterialMode;
pub use store::{
    CAPACITY_REJECT, INVARIANT_REJECT, MICROBLOCK_BYTES, Observation, PoolStats, SLOT_BYTES,
    SlotData, Snapshot, StoreConfig,
};

#[derive(Debug)]
pub enum Error {
    Tree(tree64_pool::Error),
    Mesh(chunk8_mesh::Error),
    Invalid(String),
    InitialCapacity(u32),
}
impl Error {
    fn invalid(x: impl Into<String>) -> Self {
        Self::Invalid(x.into())
    }
}
impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Tree(e) => write!(f, "M0 tree: {e}"),
            Self::Mesh(e) => write!(f, "Chunk8: {e}"),
            Self::Invalid(e) => f.write_str(e),
            Self::InitialCapacity(e) => write!(f, "initial mesh allocation rejected: {e:#010x}"),
        }
    }
}
impl std::error::Error for Error {}
impl From<tree64_pool::Error> for Error {
    fn from(e: tree64_pool::Error) -> Self {
        Self::Tree(e)
    }
}
impl From<chunk8_mesh::Error> for Error {
    fn from(e: chunk8_mesh::Error) -> Self {
        Self::Mesh(e)
    }
}
pub type Result<T> = std::result::Result<T, Error>;

const INITIAL_TILE: usize = 256;
const FACES: [IVec3; 6] = [
    IVec3::NEG_X,
    IVec3::X,
    IVec3::NEG_Y,
    IVec3::Y,
    IVec3::NEG_Z,
    IVec3::Z,
];

pub struct Engine {
    dev: wgpu::Device,
    queue: wgpu::Queue,
    mesh: Mesher,
    material_mode: MaterialMode,
    halo: Gather,
    gather_consumer: OnceLock<wgpu::ComputePipeline>,
}

pub struct DirectBatch {
    mesh: Batch,
    input: wgpu::Buffer,
    gather: GatherBatch,
    gather_consumer: OnceLock<wgpu::BindGroup>,
}

impl Engine {
    pub fn new(dev: &wgpu::Device, queue: &wgpu::Queue) -> Result<Self> {
        Self::new_with_material_mode(dev, queue, MaterialMode::Raw)
    }

    /// Summary mode changes only the packed high bits emitted after GPU Gather.
    pub fn new_with_material_mode(
        dev: &wgpu::Device,
        queue: &wgpu::Queue,
        material_mode: MaterialMode,
    ) -> Result<Self> {
        Ok(Self {
            dev: dev.clone(),
            queue: queue.clone(),
            halo: Gather::new(dev).map_err(Error::invalid)?,
            mesh: match material_mode {
                MaterialMode::Raw => Mesher::new(dev)?,
                MaterialMode::Summary => Mesher::new_gpu_material_summary(dev)?,
            },
            material_mode,
            gather_consumer: OnceLock::new(),
        })
    }
    pub fn load_tree(
        &self,
        source: Arc<ModelVersion>,
        pool: PoolConfig,
    ) -> Result<(GpuTree, tree64_pool::LoadTimings)> {
        Ok(GpuTree::load_with_upload(
            &self.dev,
            &self.queue,
            pool,
            source,
            EditUpload::ComputeScatter,
        )?)
    }
    pub fn prepare(
        &self,
        t: &GpuTree,
        xyz: &[[i32; 3]],
        classes: &[u8; 256],
    ) -> Result<DirectBatch> {
        self.bind(t.m1_banks(), xyz, classes, None)
    }
    fn bind(
        &self,
        banks: &[wgpu::Buffer; 5],
        xyz: &[[i32; 3]],
        classes: &[u8; 256],
        seal: Option<(&wgpu::Buffer, u64)>,
    ) -> Result<DirectBatch> {
        let (mesh, input) = self.mesh.prepare_gpu_input(xyz.len())?;
        if input.size() != halo::BYTES_PER_CHUNK * xyz.len() as u64 {
            return Err(Error::invalid(
                "M1 packed halo size differs from mesh binding",
            ));
        }
        let gather = self
            .halo
            .prepare(banks, xyz, classes, &input, seal)
            .map_err(Error::invalid)?;
        Ok(DirectBatch {
            mesh,
            input,
            gather,
            gather_consumer: OnceLock::new(),
        })
    }
    pub fn encode(&self, e: &mut wgpu::CommandEncoder, b: &DirectBatch) {
        self.halo.encode(e, &b.gather);
        self.mesh.encode_gpu(e, &b.mesh);
    }
    #[doc(hidden)]
    pub fn encode_gather(&self, e: &mut wgpu::CommandEncoder, b: &DirectBatch) {
        self.halo.encode(e, &b.gather);
    }
    #[doc(hidden)]
    pub fn encode_mesh(&self, e: &mut wgpu::CommandEncoder, b: &DirectBatch) {
        self.mesh.encode_gpu(e, &b.mesh);
    }
    #[doc(hidden)]
    pub fn encode_gather_marker(&self, e: &mut wgpu::CommandEncoder, b: &DirectBatch) {
        let pipeline = self.gather_consumer.get_or_init(|| {
            let module = self.dev.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("M1 diagnostic halo consumer shader"),
                source: wgpu::ShaderSource::Wgsl(include_str!("halo_consume.wgsl").into()),
            });
            self.dev
                .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("M1 diagnostic halo consumer pipeline"),
                    layout: None,
                    module: &module,
                    entry_point: Some("consume_halo"),
                    compilation_options: Default::default(),
                    cache: None,
                })
        });
        let group = b.gather_consumer.get_or_init(|| {
            let digest = self.dev.create_buffer(&wgpu::BufferDescriptor {
                label: Some("M1 diagnostic halo consumer digest"),
                size: 4,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
            self.dev.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("M1 diagnostic halo consumer batch"),
                layout: &pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: b.input.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: digest.as_entire_binding(),
                    },
                ],
            })
        });
        let mut pass = e.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("M1 diagnostic actual halo consumer"),
            timestamp_writes: None,
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, group, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
    pub fn marker(
        &self,
        e: &mut wgpu::CommandEncoder,
        b: &DirectBatch,
        stamp: Option<(&wgpu::QuerySet, u32)>,
    ) {
        self.mesh.encode_marker(e, &b.mesh, stamp);
    }
    pub fn read_mesh(&self, b: &DirectBatch) -> Result<MeshData> {
        Ok(b.mesh.readback(&self.queue)?)
    }
    #[doc(hidden)]
    pub fn poison_direct_output(&self, b: &DirectBatch, pattern: u32) {
        b.mesh.poison(&self.queue, pattern);
    }
    pub fn census(&self, b: &DirectBatch) -> Result<(ChunkMeta, u32)> {
        let (_, m, h) = b.mesh.census(&self.queue)?;
        Ok((m, h))
    }
    pub fn read_packed_halo(&self, b: &DirectBatch) -> Result<Vec<u32>> {
        read_words(&self.dev, &self.queue, &b.input, 0, b.input.size())
    }
    pub fn prepare_cpu<'a>(
        &self,
        halos: impl ExactSizeIterator<Item = chunk8_mesh::Halo<'a>>,
        classes: &[u8; 256],
    ) -> Result<Batch> {
        Ok(self.mesh.prepare(halos, classes)?)
    }
    pub fn encode_cpu(&self, e: &mut wgpu::CommandEncoder, b: &Batch) {
        self.mesh.encode(e, b);
        self.mesh.encode_marker(e, b, None);
    }
    pub fn read_cpu_mesh(&self, b: &Batch) -> Result<MeshData> {
        Ok(b.readback(&self.queue)?)
    }
    pub fn encoder(&self, label: &str) -> wgpu::CommandEncoder {
        self.dev
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(label) })
    }
    fn submit(&self, e: wgpu::CommandEncoder) -> Result<wgpu::SubmissionIndex> {
        super::submit_native(&self.queue, [e.finish()], "M1 batch")
            .map_err(|e| Error::invalid(e.to_string()))
    }
    pub fn run(&self, e: wgpu::CommandEncoder) -> Result<()> {
        chunk8_mesh::wait(&self.dev, self.submit(e)?)?;
        Ok(())
    }
}

/// Canonical list independent of the GPU tree encoder. An empty Node16 has no
/// logical object at boot, even when the enclosing authority Block32 exists.
pub fn authority_node16(source: &ModelVersion) -> Vec<[i32; 3]> {
    let mut out = Vec::new();
    source.for_each_block(|parent, slot| {
        for i in 0..8_i32 {
            let child = IVec3::new(i & 1, (i >> 1) & 1, i >> 2);
            let nonempty = match slot {
                Slot::Uniform(_) => true,
                Slot::Chunk(c) => {
                    let [x, y, z] = (child * 16).to_array().map(|v| v as usize);
                    (z..z + 16).any(|k| {
                        (y..y + 16).any(|j| c.row(32 * k + j)[x..x + 16].iter().any(|&v| v != 0))
                    })
                }
                Slot::Empty => false,
            };
            if nonempty {
                out.push((parent * 2 + child).to_array());
            }
        }
    });
    out.sort_unstable();
    out
}

#[derive(Debug, Clone, Default)]
pub struct DirtySet {
    pub changed_chunks: Vec<[i32; 3]>,
    pub required_chunks: Vec<[i32; 3]>,
    pub node16: Vec<[i32; 3]>,
}
impl DirtySet {
    pub fn dispatched_chunks(&self) -> usize {
        self.node16.len() * 8
    }
}
pub fn affected(origins: &[IVec3]) -> DirtySet {
    let mut changed = BTreeSet::new();
    let mut needed = BTreeSet::new();
    for &brick in origins {
        let c = brick >> 3i32;
        changed.insert(c.to_array());
        needed.insert(c.to_array());
        for d in FACES {
            needed.insert((c + d).to_array());
        }
    }
    let nodes = needed
        .iter()
        .map(|&p| (IVec3::from_array(p) >> 1i32).to_array())
        .collect::<BTreeSet<_>>();
    DirtySet {
        changed_chunks: changed.into_iter().collect(),
        required_chunks: needed.into_iter().collect(),
        node16: nodes.into_iter().collect(),
    }
}

fn coords_for(items: &[(u32, [i32; 3])]) -> Vec<[i32; 3]> {
    items
        .iter()
        .flat_map(|&(_, p)| {
            let node = IVec3::from_array(p) * 2;
            (0..8_i32).map(move |i| (node + IVec3::new(i & 1, (i >> 1) & 1, i >> 2)).to_array())
        })
        .collect()
}

#[derive(Debug, Default, Clone, Copy)]
pub struct Boot {
    pub node16: usize,
    pub chunks: usize,
    pub tiles: usize,
    pub mesh_time: Duration,
}

pub struct Resident {
    tree: GpuTree,
    store: Store,
    registry: BTreeMap<[i32; 3], u32>,
    keys: Vec<[i32; 3]>,
    classes: [u8; 256],
    material_mode: MaterialMode,
}

pub struct EditOptions<'a> {
    pub ready: Instant,
    pub stamps: Option<(&'a wgpu::QuerySet, u32)>,
    pub audit: bool,
}

#[derive(Debug)]
pub struct EditRecord {
    pub revision: u64,
    pub faults: u32,
    pub frame: u64,
    pub ticket: Ticket,
    pub dirty_bricks: usize,
    pub candidate_bricks: usize,
    pub dirty: DirtySet,
    pub tree_ingress: u64,
    pub mesh_scratch_bytes: u64,
    pub scatter_dispatches: usize,
    pub reclaimed_groups: usize,
    pub maintenance: Duration,
    pub tree_derive: Duration,
    pub tree_stage: Duration,
    pub mesh_prepare_cpu: Duration,
    pub ready_to_submit: Duration,
    pub submit_to_callback: Duration,
    pub submit_to_confirm: Duration,
    pub audit_ids: Vec<u32>,
    pub old: Vec<Observation>,
    pub after: Vec<Observation>,
}

impl Resident {
    /// Frame-local read-only view of the published M1/M0 pair.
    pub(crate) fn resolve_inputs(&self) -> (&wgpu::Buffer, &wgpu::Buffer, &[wgpu::Buffer; 5], u32, StoreConfig) {
        let (arena, micro) = self.store.resolve_buffers();
        (arena, micro, self.tree.m1_banks(), self.keys.len() as u32, self.store.config())
    }

    pub fn load(
        e: &Engine,
        source: Arc<ModelVersion>,
        pool: PoolConfig,
        config: StoreConfig,
        classes: [u8; 256],
    ) -> Result<(Self, Boot)> {
        let (tree, _) = e.load_tree(source.clone(), pool)?;
        Self::from_tree(e, tree, &source, config, classes)
    }
    pub fn from_tree(
        e: &Engine,
        tree: GpuTree,
        source: &ModelVersion,
        config: StoreConfig,
        classes: [u8; 256],
    ) -> Result<(Self, Boot)> {
        if source.version() != tree.revision() || classes.iter().any(|&c| c >= 3) {
            return Err(Error::invalid(
                "M1 bootstrap source/revision or render classes mismatch",
            ));
        }
        let start = Instant::now();
        let keys = authority_node16(source);
        if keys.len() > config.logical as usize || keys.len() > config.slots as usize {
            return Err(Error::Invalid(format!(
                "M1 initial slot capacity too small for {} Node16",
                keys.len()
            )));
        }
        let registry = keys
            .iter()
            .enumerate()
            .map(|(i, &k)| (k, i as u32))
            .collect::<BTreeMap<_, _>>();
        let store = Store::new(&e.dev, config, tree.revision())?;
        let mut at = 0_u32;
        for tile in keys.chunks(INITIAL_TILE) {
            let items = tile
                .iter()
                .map(|&k| {
                    let id = at;
                    at += 1;
                    (id, k)
                })
                .collect::<Vec<_>>();
            let coords = coords_for(&items);
            let mesh = e.prepare(&tree, &coords, &classes)?;
            let tx = store.prepare(&items, Some((&mesh.mesh, &mesh.input)), None, [0; 4])?;
            let mut enc = e.encoder("M1 full Node16 tile");
            e.encode(&mut enc, &mesh);
            store.encode(&mut enc, &tx);
            e.run(enc)?;
            let [status, slots, _, retired] = store.initial_status(&e.queue, &tx)?;
            if status != 0 {
                return Err(Error::InitialCapacity(status));
            }
            if slots != tile.len() as u32 || retired != 0 {
                return Err(Error::invalid(
                    "initial tree did not produce exactly the authority's nonempty Node16",
                ));
            }
        }
        let boot = Boot {
            node16: keys.len(),
            chunks: keys.len() * 8,
            tiles: keys.len().div_ceil(INITIAL_TILE),
            mesh_time: start.elapsed(),
        };
        Ok((
            Self {
                tree,
                store,
                registry,
                keys,
                classes,
                material_mode: e.material_mode,
            },
            boot,
        ))
    }
    pub fn revision(&self) -> u64 {
        self.tree.revision()
    }
    pub fn material_mode(&self) -> MaterialMode {
        self.material_mode
    }
    pub fn frame(&self) -> u64 {
        self.tree.frame()
    }
    pub fn tree(&self) -> &GpuTree {
        &self.tree
    }
    pub fn logical_keys(&self) -> &[[i32; 3]] {
        &self.keys
    }
    pub fn pending_retirements(&self) -> usize {
        self.store.pending_retirement()
    }

    pub fn edit(
        &mut self,
        e: &Engine,
        target: Arc<ModelVersion>,
        opt: EditOptions<'_>,
    ) -> Result<Option<EditRecord>> {
        // Reject before m1_begin can allocate or schedule retirement, even
        // for a no-op target. One Resident never mixes packed encodings.
        material_mode::check_edit(self.material_mode, e.material_mode).map_err(Error::invalid)?;
        let frame_before = self.tree.frame();
        if let Some((qs, i)) = opt.stamps {
            if !matches!(qs.ty(), wgpu::QueryType::Timestamp)
                || i.checked_add(2).is_none_or(|end| end > qs.count())
                || !e.dev.features().contains(wgpu::Features::TIMESTAMP_QUERY)
            {
                return Err(Error::invalid("M1 edit requires two legal timestamps"));
            }
        }
        let Some(tx_tree) = self.tree.m1_begin(target)? else {
            return Ok(None);
        };
        let prep = Instant::now();
        let (maintenance, tree_derive, tree_stage) =
            (tx_tree.maintenance, tx_tree.derive, tx_tree.stage_time);
        let dirty_bricks = tx_tree.origins().len();
        let candidate_bricks = tx_tree.candidates();
        let dirty = affected(tx_tree.origins());
        let tree_ingress = tx_tree.ingress();
        let mut items = Vec::with_capacity(dirty.node16.len());
        let mut new = Vec::new();
        for &key in &dirty.node16 {
            let id = if let Some(&old) = self.registry.get(&key) {
                old
            } else {
                let id = u32::try_from(self.keys.len() + new.len())
                    .map_err(|x| Error::invalid(x.to_string()))?;
                new.push(key);
                id
            };
            items.push((id, key));
        }
        items.sort_unstable_by_key(|p| p.0);
        if items
            .last()
            .is_some_and(|p| p.0 >= self.store.config().logical)
        {
            return Err(Error::invalid(
                "M1 logical directory capacity exhausted; old revision retained",
            ));
        }
        let xyz = coords_for(&items);
        let batch = (!xyz.is_empty())
            .then(|| e.bind(tx_tree.banks(), &xyz, &self.classes, Some(tx_tree.seal())))
            .transpose()?;
        let mesh_scratch_bytes = batch.as_ref().map_or(0, |b| {
            let x = b.mesh.bytes;
            x.halo
                + x.scratch
                + x.lane_offsets
                + x.directory
                + x.quad_capacity
                + x.slope_capacity
                + x.digest
        });
        let tx = self.store.prepare(
            &items,
            batch.as_ref().map(|b| (&b.mesh, &b.input)),
            Some(tx_tree.seal()),
            tx_tree.old_root(),
        )?;
        let ids = if opt.audit && !items.is_empty() {
            items.iter().map(|p| p.0).collect::<Vec<_>>()
        } else {
            vec![items.first().map_or(0, |p| p.0)]
        };
        let before = self.store.probe(&tx_tree.banks()[0], &ids)?;
        let after = self.store.probe(&tx_tree.banks()[0], &ids)?;
        let mesh_prepare_cpu = prep.elapsed();

        let mut enc = e.encoder("M1 joint CoW, mesh reserve/publish, and root switch");
        // Also perform the real old consumer in queryless measurements. H=2
        // candidates are reclaimable before rendering, not as part of admission.
        self.store.consume(&mut enc, &before, opt.stamps);
        let reclaimed_groups = self.store.encode_reclaim(&mut enc, frame_before);
        let scatter_dispatches = tx_tree.encode_upload(&mut enc);
        if let Some(b) = &batch {
            e.encode(&mut enc, b);
        }
        self.store.encode(&mut enc, &tx);
        let ticket = tx_tree.submit(enc, |enc| {
            self.store
                .consume(enc, &after, opt.stamps.map(|(s, i)| (s, i + 1)))
        })?;
        self.store.commit_reclaim(reclaimed_groups);
        let submitted = ticket.submitted_at;
        let fault = match self.tree.m1_confirm(&ticket) {
            Ok(()) => 0,
            Err(tree64_pool::Error::ScatterRejected {
                faults,
                discarded: 1,
                ..
            }) => faults,
            Err(x) => return Err(x.into()),
        };
        let confirmed = Instant::now();
        let observed = ticket.observed_done().ok_or_else(|| {
            Error::invalid("joint submission completion callback was not observed")
        })?;
        if fault == 0 {
            for key in new {
                let id = self.keys.len() as u32;
                self.keys.push(key);
                self.registry.insert(key, id);
            }
            self.store.retire(tx, ticket.clone(), self.tree.frame());
        }
        let old = if opt.audit {
            self.store.read_observe(&e.queue, &before)?
        } else {
            Vec::new()
        };
        let after = if opt.audit {
            self.store.read_observe(&e.queue, &after)?
        } else {
            Vec::new()
        };
        Ok(Some(EditRecord {
            revision: self.tree.revision(),
            faults: fault,
            frame: self.tree.frame(),
            ticket,
            dirty_bricks,
            candidate_bricks,
            dirty,
            tree_ingress,
            mesh_scratch_bytes,
            scatter_dispatches,
            reclaimed_groups,
            maintenance,
            tree_derive,
            tree_stage,
            mesh_prepare_cpu,
            ready_to_submit: submitted.saturating_duration_since(opt.ready),
            submit_to_callback: observed.saturating_duration_since(submitted),
            submit_to_confirm: confirmed.saturating_duration_since(submitted),
            audit_ids: if opt.audit { ids } else { Vec::new() },
            old,
            after,
        }))
    }

    pub fn idle(&mut self, e: &Engine) -> Result<usize> {
        let t = self.tree.idle_frame()?;
        self.tree.m1_confirm(&t)?;
        let mut enc = e.encoder("M1 release eligible retired physical slots and blocks");
        let count = self.store.encode_reclaim(&mut enc, self.tree.frame());
        if count != 0 {
            let index = e.submit(enc)?;
            self.store.commit_reclaim(count);
            chunk8_mesh::wait(&e.dev, index)?;
        }
        Ok(count)
    }

    pub fn drain(&mut self, e: &Engine) -> Result<()> {
        for _ in 0..tree64_pool::RETIRE_FRAMES {
            self.idle(e)?;
        }
        if self.pending_retirements() != 0 || self.tree.usage().retired_bytes != [0; 5] {
            return Err(Error::invalid("M1 delayed reclamation did not drain"));
        }
        Ok(())
    }

    pub fn snapshot(&self, e: &Engine) -> Result<Snapshot> {
        let image = self.store.snapshot(&e.queue, &self.keys)?;
        if image.revision != self.tree.revision() {
            return Err(Error::invalid("visible tree/mesh revision differs"));
        }
        for &key in &self.keys {
            let node = self.tree.locate_node16(IVec3::from_array(key) * 16).record;
            let mesh = image.slots.get(&key);
            if mesh.map(|s| s.node16) != (!node.is_empty()).then_some(node.words()) {
                return Err(Error::invalid(format!(
                    "inline own Node16 record stale or omitted at {key:?}"
                )));
            }
        }
        Ok(image)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn dirty_nodes_include_inside_and_outside_face_neighbors() {
        let d = affected(&[IVec3::new(-4, 16, 4), IVec3::new(-8, 20, 0)]);
        assert_eq!(d.changed_chunks, vec![[-1, 2, 0]]);
        assert_eq!(d.required_chunks.len(), 7);
        assert!(d.required_chunks.contains(&[-2, 2, 0]));
        assert!(d.required_chunks.contains(&[0, 2, 0]));
        assert_eq!(d.dispatched_chunks(), 32);
    }

    #[test]
    fn shaders_validate_under_naga() {
        for s in [
            include_str!("halo.wgsl"),
            include_str!("store.wgsl"),
            include_str!("observe.wgsl"),
        ] {
            let m = naga::front::wgsl::parse_str(s)
                .unwrap_or_else(|e| panic!("{}", e.emit_to_string(s)));
            naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::empty(),
            )
            .validate(&m)
            .unwrap();
        }
    }
}
