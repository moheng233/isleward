use std::{
    collections::{BTreeMap, VecDeque},
    time::Duration,
};

use super::{Error, Result};
use crate::gpu::{
    chunk8_mesh::Batch,
    tree64_pool::{RETIRE_FRAMES, Ticket},
};
use wgpu::util::DeviceExt;

const ARENA_HEAD: u32 = 16;
const TX_HEAD: usize = 16;
const ITEM: usize = 12;
const SLOT: u32 = 20;
pub const MICROBLOCK_BYTES: u64 = 256;
pub const SLOT_BYTES: u64 = 80;
pub const CAPACITY_REJECT: u32 = 0x8000_0000;
pub const INVARIANT_REJECT: u32 = 0x4000_0000;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct StoreConfig {
    pub logical: u32,
    pub slots: u32,
    pub blocks: u32,
}
impl StoreConfig {
    pub const ISLAND: Self = Self {
        logical: 180_224,
        slots: 184_320,
        blocks: 196_608,
    };
    pub const SHIP: Self = Self {
        logical: 4_096,
        slots: 4_256,
        blocks: 32_768,
    };
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct PoolStats {
    pub active_slots: u32,
    pub live_blocks: u32,
    pub free_slots: u32,
    pub free_blocks: u32,
    pub retired_slots: u32,
    pub retired_blocks: u32,
    pub inline_slots: u32,
    pub arena_bytes: u64,
    pub microblock_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SlotData {
    pub physical_id: u32,
    pub node16: [u32; 4],
    pub directions: [u16; 6],
    pub slopes: u32,
    pub words: Vec<u32>,
    pub(crate) blocks: Vec<u32>,
}
impl SlotData {
    pub fn checksum(&self, key: [i32; 3]) -> u32 {
        let f = |h: u32, w: u32| (h ^ w).wrapping_mul(16777619);
        let q = self
            .directions
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&[a, b]| u32::from(a) | (u32::from(b) << 16));
        key.into_iter()
            .map(|x| x as u32)
            .chain(q)
            .chain([self.slopes])
            .chain(self.words.iter().copied())
            .fold(2166136261, f)
    }
}

#[derive(Debug)]
pub struct Snapshot {
    pub revision: u64,
    pub slots: BTreeMap<[i32; 3], SlotData>,
    pub usage: PoolStats,
}

impl Snapshot {
    /// Address-independent comparison, after each snapshot was already audited
    /// against its own live tree for the 16-byte Inline Node16 reference.
    pub fn same_semantics(&self, other: &Self) -> Result<()> {
        if self.revision != other.revision || self.slots.len() != other.slots.len() {
            return Err(Error::invalid(format!(
                "snapshot revision/length differs: {}/{} vs {}/{}",
                self.revision,
                self.slots.len(),
                other.revision,
                other.slots.len()
            )));
        }
        for (key, a) in &self.slots {
            let b = other
                .slots
                .get(key)
                .ok_or_else(|| Error::invalid(format!("missing reference slot {key:?}")))?;
            if (a.node16[0], a.node16[1], a.node16[3]) != (b.node16[0], b.node16[1], b.node16[3])
                || (a.node16[3] == 1 && a.node16[2] != b.node16[2])
                || a.directions != b.directions
                || a.slopes != b.slopes
                || a.words != b.words
            {
                return Err(Error::invalid(format!(
                    "incremental vs full mismatch at {key:?}, got q={:?}/s={}, expected q={:?}/s={}",
                    a.directions, a.slopes, b.directions, b.slopes
                )));
            }
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Observation {
    pub tree_revision: u64,
    pub mesh_revision: u64,
    pub physical_id: u32,
    pub primitives: u32,
    pub digest: u32,
}

pub(crate) struct Observe {
    group: wgpu::BindGroup,
    buffer: wgpu::Buffer,
    n: u32,
}

pub(crate) struct Tx {
    buffer: wgpu::Buffer,
    group: wgpu::BindGroup,
    reclaim: wgpu::BindGroup,
    n: u32,
}

struct Retired {
    buffer: wgpu::Buffer,
    reclaim: wgpu::BindGroup,
    n: u32,
    ticket: Ticket,
    not_before: u64,
}

pub(crate) struct Store {
    dev: wgpu::Device,
    config: StoreConfig,
    arena: wgpu::Buffer,
    micro: wgpu::Buffer,
    layout: wgpu::BindGroupLayout,
    reclaim_layout: wgpu::BindGroupLayout,
    observe_layout: wgpu::BindGroupLayout,
    reserve: wgpu::ComputePipeline,
    write_slots: wgpu::ComputePipeline,
    publish: wgpu::ComputePipeline,
    reclaim: wgpu::ComputePipeline,
    observe: wgpu::ComputePipeline,
    retired: VecDeque<Retired>,
}

fn storage_layout(dev: &wgpu::Device, label: &str, binds: &[(u32, bool)]) -> wgpu::BindGroupLayout {
    let entries = binds
        .iter()
        .map(|&(binding, read_only)| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        })
        .collect::<Vec<_>>();
    dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(label),
        entries: &entries,
    })
}
fn module(dev: &wgpu::Device, label: &str, wgsl: &'static str) -> wgpu::ShaderModule {
    dev.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(wgsl.into()),
    })
}
fn pipe(
    dev: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    shader: &wgpu::ShaderModule,
    name: &str,
) -> wgpu::ComputePipeline {
    let p = dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(name),
        bind_group_layouts: &[Some(layout)],
        immediate_size: 0,
    });
    dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(name),
        layout: Some(&p),
        module: shader,
        entry_point: Some(name),
        compilation_options: wgpu::PipelineCompilationOptions {
            zero_initialize_workgroup_memory: false,
            ..Default::default()
        },
        cache: None,
    })
}
fn entries<'a>(bufs: &[&'a wgpu::Buffer]) -> Vec<wgpu::BindGroupEntry<'a>> {
    bufs.iter()
        .enumerate()
        .map(|(i, b)| wgpu::BindGroupEntry {
            binding: i as u32,
            resource: b.as_entire_binding(),
        })
        .collect()
}
fn compute(
    enc: &mut wgpu::CommandEncoder,
    p: &wgpu::ComputePipeline,
    g: &wgpu::BindGroup,
    n: u32,
    stamp: Option<(&wgpu::QuerySet, u32)>,
) {
    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
        label: Some("E2 M1 persistence or consumer"),
        timestamp_writes: stamp.map(|(set, i)| wgpu::ComputePassTimestampWrites {
            query_set: set,
            beginning_of_pass_write_index: None,
            end_of_pass_write_index: Some(i),
        }),
    });
    pass.set_pipeline(p);
    pass.set_bind_group(0, g, &[]);
    pass.dispatch_workgroups(n.max(1), 1, 1);
}

fn buffer(dev: &wgpu::Device, label: &str, size: u64, usage: wgpu::BufferUsages) -> wgpu::Buffer {
    dev.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage,
        mapped_at_creation: false,
    })
}
const STORE_RW: wgpu::BufferUsages =
    wgpu::BufferUsages::STORAGE.union(wgpu::BufferUsages::COPY_SRC);

impl Store {
    pub(crate) fn new(dev: &wgpu::Device, c: StoreConfig, revision: u64) -> Result<Self> {
        let lim = dev.limits();
        let cap = lim.max_buffer_size.min(lim.max_storage_buffer_binding_size);
        let words = u64::from(ARENA_HEAD)
            + u64::from(c.logical)
            + u64::from(c.slots) * (1 + u64::from(SLOT))
            + 2 * u64::from(c.blocks);
        let bytes = words * 4;
        let payload = u64::from(c.blocks) * MICROBLOCK_BYTES;
        if lim.max_storage_buffers_per_shader_stage < 8
            || [c.logical, c.slots, c.blocks].contains(&0)
            || [bytes, payload].into_iter().any(|x| x > cap)
            || words > u64::from(u32::MAX)
        {
            return Err(Error::invalid(format!(
                "M1 store bindings exceed device limits: {c:?}, arena={bytes}, micro={payload}, max_storage={cap}, count={}",
                lim.max_storage_buffers_per_shader_stage
            )));
        }
        let mut init = vec![0_u32; words as usize];
        init[..8].copy_from_slice(&[
            c.logical,
            c.slots,
            c.blocks,
            c.slots,
            c.blocks,
            revision as u32,
            (revision >> 32) as u32,
            0,
        ]);
        let frees = (ARENA_HEAD + c.logical) as usize;
        let freeb = frees + c.slots as usize;
        for (cell, id) in init[frees..freeb].iter_mut().zip((1..=c.slots).rev()) {
            *cell = id;
        }
        for (cell, id) in init[freeb..freeb + c.blocks as usize]
            .iter_mut()
            .zip((1..=c.blocks).rev())
        {
            *cell = id;
        }
        let arena = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("M1 directory, Node16 slots, and deterministic free stacks"),
            contents: bytemuck::cast_slice(&init),
            usage: STORE_RW,
        });
        let micro = buffer(dev, "M1 256 B MicroBlock payload", payload, STORE_RW);
        let layout = storage_layout(
            dev,
            "M1 persist",
            &[
                (0, false),
                (1, false),
                (2, false),
                (3, true),
                (4, true),
                (5, true),
                (6, true),
                (7, false),
            ],
        );
        let reclaim_layout = storage_layout(dev, "M1 retire only", &[(0, false), (2, false)]);
        let observe_layout = storage_layout(
            dev,
            "M1 actual mesh consumer",
            &[(0, true), (1, true), (2, true), (3, true), (4, false)],
        );
        let s = module(dev, "M1 geometry persistence", include_str!("store.wgsl"));
        let w = module(
            dev,
            "M1 read the installed mesh",
            include_str!("observe.wgsl"),
        );
        let reserve = pipe(dev, &layout, &s, "reserve");
        let write_slots = pipe(dev, &layout, &s, "write_slots");
        let publish = pipe(dev, &layout, &s, "publish_slots");
        let reclaim = pipe(dev, &reclaim_layout, &s, "reclaim");
        let observe = pipe(dev, &observe_layout, &w, "observe");
        Ok(Self {
            dev: dev.clone(),
            config: c,
            arena,
            micro,
            layout,
            reclaim_layout,
            observe_layout,
            reserve,
            write_slots,
            publish,
            reclaim,
            observe,
            retired: VecDeque::new(),
        })
    }

    pub(crate) fn config(&self) -> StoreConfig {
        self.config
    }

    /// Read-only bindings for the E2 §③ consumer; no lifetime or ownership transfer.
    pub(crate) fn resolve_buffers(&self) -> (&wgpu::Buffer, &wgpu::Buffer) {
        (&self.arena, &self.micro)
    }

    pub(crate) fn prepare(
        &self,
        items: &[(u32, [i32; 3])],
        mesh: Option<(&Batch, &wgpu::Buffer)>,
        seal: Option<(&wgpu::Buffer, u64)>,
        old: [u32; 4],
    ) -> Result<Tx> {
        let n = u32::try_from(items.len()).map_err(|e| Error::invalid(e.to_string()))?;
        if n > self.dev.limits().max_compute_workgroups_per_dimension
            || items.windows(2).any(|p| p[0].0 >= p[1].0)
            || items.last().is_some_and(|p| p.0 >= self.config.logical)
        {
            return Err(Error::invalid(
                "M1 storage requests must be distinct ascending logical IDs",
            ));
        }
        let mut words = vec![0_u32; TX_HEAD + ITEM * items.len()];
        words[..6].copy_from_slice(&[n, u32::from(seal.is_some()), old[0], old[1], old[2], old[3]]);
        for (w, &(id, xyz)) in words[TX_HEAD..].chunks_exact_mut(ITEM).zip(items) {
            w[0] = id;
            w[1..4].copy_from_slice(&xyz.map(|x| x as u32));
        }
        let buffer = self
            .dev
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("M1 prepared logical requests / transaction scratch"),
                contents: bytemuck::cast_slice(&words),
                usage: STORE_RW,
            });
        let dummy;
        let (seal, at) = if let Some(p) = seal {
            p
        } else {
            dummy = self
                .dev
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("M1 bootstrap local seal"),
                    contents: &[0_u8; 28],
                    usage: wgpu::BufferUsages::STORAGE,
                });
            (&dummy, 0)
        };
        let empty;
        let ([meta, q, s], halo) = if let Some((m, h)) = mesh {
            if n == 0 {
                return Err(Error::invalid("empty M1 transaction has no mesh batch"));
            }
            (m.mesh_buffers(), h)
        } else {
            if n != 0 {
                return Err(Error::invalid("nonempty M1 transaction lacks mesh batch"));
            }
            empty = self
                .dev
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("M1 empty mesh sentinel"),
                    contents: &[0_u8; 32],
                    usage: wgpu::BufferUsages::STORAGE,
                });
            ([&empty; 3], &empty)
        };
        let mut group_entries = entries(&[&self.arena, &self.micro, &buffer, meta, q, s, halo]);
        group_entries.push(wgpu::BindGroupEntry {
            binding: 7,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: seal,
                offset: at,
                size: wgpu::BufferSize::new(28),
            }),
        });
        let group = self.dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("M1 reserve, write fresh, publish slots"),
            layout: &self.layout,
            entries: &group_entries,
        });
        let reclaim = self.dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("M1 delayed retire lightweight bindings"),
            layout: &self.reclaim_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.arena.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: buffer.as_entire_binding(),
                },
            ],
        });
        Ok(Tx {
            buffer,
            group,
            reclaim,
            n,
        })
    }

    pub(crate) fn encode(&self, enc: &mut wgpu::CommandEncoder, tx: &Tx) {
        compute(enc, &self.reserve, &tx.group, 1, None);
        compute(enc, &self.write_slots, &tx.group, tx.n, None);
        compute(enc, &self.publish, &tx.group, tx.n, None);
    }

    pub(crate) fn retire(&mut self, tx: Tx, ticket: Ticket, frame: u64) {
        if tx.n != 0 {
            self.retired.push_back(Retired {
                buffer: tx.buffer,
                reclaim: tx.reclaim,
                n: tx.n,
                ticket,
                not_before: frame + RETIRE_FRAMES,
            });
        }
    }
    pub(crate) fn pending_retirement(&self) -> usize {
        self.retired.len()
    }

    pub(crate) fn encode_reclaim(&self, enc: &mut wgpu::CommandEncoder, frame: u64) -> usize {
        let mut reclaimed = 0;
        for old in self
            .retired
            .iter()
            .take_while(|p| frame >= p.not_before && p.ticket.observed_done().is_some())
        {
            compute(enc, &self.reclaim, &old.reclaim, 1, None);
            reclaimed += 1;
        }
        reclaimed
    }

    /// An encoded reclaim is not committed until the queue accepts it.
    pub(crate) fn commit_reclaim(&mut self, count: usize) {
        drop(self.retired.drain(..count));
    }

    pub(crate) fn initial_status(&self, q: &wgpu::Queue, tx: &Tx) -> Result<[u32; 4]> {
        let raw = read_words(&self.dev, q, &tx.buffer, 6 * 4, 4 * 4)?;
        Ok(raw.try_into().expect("four transaction counters"))
    }

    pub(crate) fn probe(&self, nodes: &wgpu::Buffer, ids: &[u32]) -> Result<Observe> {
        if ids.is_empty()
            || ids.len().div_ceil(64)
                > self.dev.limits().max_compute_workgroups_per_dimension as usize
        {
            return Err(Error::invalid(
                "M1 consumer needs at least one logical slot",
            ));
        }
        let n = ids.len() as u32;
        let query = self
            .dev
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("M1 consumer logical ids"),
                usage: wgpu::BufferUsages::STORAGE,
                contents: bytemuck::cast_slice(ids),
            });
        let buffer = buffer(
            &self.dev,
            "M1 observed root and geometry",
            u64::from(n) * 32,
            STORE_RW,
        );
        let group = self.dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("M1 installed revisions and packed primitive consumer"),
            layout: &self.observe_layout,
            entries: &entries(&[&self.arena, &self.micro, nodes, &query, &buffer]),
        });
        Ok(Observe { group, buffer, n })
    }
    pub(crate) fn consume(
        &self,
        enc: &mut wgpu::CommandEncoder,
        p: &Observe,
        stamp: Option<(&wgpu::QuerySet, u32)>,
    ) {
        compute(enc, &self.observe, &p.group, p.n.div_ceil(64), stamp);
    }
    pub(crate) fn read_observe(&self, q: &wgpu::Queue, p: &Observe) -> Result<Vec<Observation>> {
        let words = read_words(&self.dev, q, &p.buffer, 0, p.buffer.size())?;
        words
            .as_chunks::<8>()
            .0
            .iter()
            .map(|w| {
                if w[7] != 1 {
                    return Err(Error::invalid(
                        "invalid observed MicroBlock chain or logical id",
                    ));
                }
                Ok(Observation {
                    tree_revision: u64::from(w[0]) | (u64::from(w[1]) << 32),
                    mesh_revision: u64::from(w[2]) | (u64::from(w[3]) << 32),
                    physical_id: w[4],
                    primitives: w[5],
                    digest: w[6],
                })
            })
            .collect()
    }

    pub(crate) fn snapshot(&self, q: &wgpu::Queue, coords: &[[i32; 3]]) -> Result<Snapshot> {
        let a = read_words(&self.dev, q, &self.arena, 0, self.arena.size())?;
        let p = read_words(&self.dev, q, &self.micro, 0, self.micro.size())?;
        let [l, s, b, free_s, free_b, r0, r1, active] = a[..8].try_into().expect("arena header");
        if (l, s, b) != (self.config.logical, self.config.slots, self.config.blocks)
            || free_s > s
            || free_b > b
            || coords.len() > l as usize
        {
            return Err(Error::invalid("M1 arena counters/capacity inconsistent"));
        }
        let d = ARENA_HEAD as usize;
        let fs = d + l as usize;
        let fb = fs + s as usize;
        let next = fb + b as usize;
        let slots = next + b as usize;
        let mut owns_s = vec![0_u8; s as usize];
        let mut owns_b = vec![0_u8; b as usize];
        fn mark(a: &mut [u8], id: u32, flag: u8) -> Result<()> {
            let item = id
                .checked_sub(1)
                .and_then(|i| a.get_mut(i as usize))
                .ok_or_else(|| Error::invalid(format!("invalid physical id {id}")))?;
            if *item != 0 {
                return Err(Error::invalid(format!(
                    "live/free/retired address overlap at {id}"
                )));
            }
            *item = flag;
            Ok(())
        }
        for &id in &a[fs..fs + free_s as usize] {
            mark(&mut owns_s, id, 1)?;
        }
        for &id in &a[fb..fb + free_b as usize] {
            mark(&mut owns_b, id, 1)?;
        }
        let mut output = BTreeMap::new();
        let mut inline = 0;
        for (i, &id) in a[d..fs].iter().enumerate() {
            if id == 0 {
                continue;
            }
            mark(&mut owns_s, id, 2)?;
            let key = *coords
                .get(i)
                .ok_or_else(|| Error::invalid("live slot lacks logical coordinate"))?;
            let off = slots + (id as usize - 1) * SLOT as usize;
            let w = &a[off..off + SLOT as usize];
            if key != [w[0] as i32, w[1] as i32, w[2] as i32] {
                return Err(Error::invalid(format!("slot {id} coordinate differs")));
            }
            let directions = [
                w[8] as u16,
                (w[8] >> 16) as u16,
                w[9] as u16,
                (w[9] >> 16) as u16,
                w[10] as u16,
                (w[10] >> 16) as u16,
            ];
            let n = directions.iter().map(|&x| usize::from(x)).sum::<usize>() + w[11] as usize;
            let mut head = w[7];
            let mut words = Vec::new();
            let mut blocks = Vec::new();
            if n <= 8 {
                inline += 1;
                if head != 0 {
                    return Err(Error::invalid("inline node unexpectedly owns a MicroBlock"));
                }
                words.extend_from_slice(&w[12..12 + n]);
            } else {
                for remain in (0..n).step_by(64) {
                    mark(&mut owns_b, head, 2)?;
                    blocks.push(head);
                    let x = (head as usize - 1) * 64;
                    words.extend_from_slice(&p[x..x + (n - remain).min(64)]);
                    head = a[next + (head as usize - 1)];
                }
                if head != 0 {
                    return Err(Error::invalid("non-canonical MicroBlock chain length"));
                }
            }
            let mut begin = 0;
            for (axis, &count) in directions.iter().enumerate() {
                let end = begin + usize::from(count);
                if words[begin..end]
                    .iter()
                    .any(|w| (w >> 18) & 7 != axis as u32)
                {
                    return Err(Error::invalid(format!(
                        "non-canonical axis bin: {key:?}/{axis}"
                    )));
                }
                begin = end;
            }
            if w[3..7] == [0; 4]
                || output
                    .insert(
                        key,
                        SlotData {
                            physical_id: id,
                            node16: w[3..7].try_into().unwrap(),
                            directions,
                            slopes: w[11],
                            words,
                            blocks,
                        },
                    )
                    .is_some()
            {
                return Err(Error::invalid("live empty or duplicate logical Node16"));
            }
        }
        if active as usize != output.len() {
            return Err(Error::invalid(
                "active-slot aggregate differs from reachable directory",
            ));
        }
        let mut retired_slots = 0;
        let mut retired_blocks = 0;
        for r in &self.retired {
            let t = read_words(&self.dev, q, &r.buffer, 0, r.buffer.size())?;
            if t[0] != r.n || t[6] != 0 {
                return Err(Error::invalid("invalid successful retirement receipt"));
            }
            let prev = retired_slots;
            for item in t[TX_HEAD..].chunks_exact(ITEM) {
                let id = item[4];
                if id == 0 {
                    continue;
                }
                mark(&mut owns_s, id, 3)?;
                retired_slots += 1;
                let w = &a[slots + (id as usize - 1) * SLOT as usize..][..SLOT as usize];
                let n = w[8..11]
                    .iter()
                    .map(|&x| (x & 65535) + (x >> 16))
                    .sum::<u32>()
                    + w[11];
                let mut head = w[7];
                let len = if n <= 8 { 0 } else { n.div_ceil(64) };
                for _ in 0..len {
                    mark(&mut owns_b, head, 3)?;
                    retired_blocks += 1;
                    head = a[next + (head as usize - 1)];
                }
                if head != 0 {
                    return Err(Error::invalid(
                        "retired MicroBlock chain has a noncanonical tail",
                    ));
                }
            }
            if t[9] != retired_slots - prev {
                return Err(Error::invalid("retired slot count does not match receipt"));
            }
        }
        if owns_s.contains(&0) || owns_b.contains(&0) {
            return Err(Error::invalid("M1 arena leaked a slot or block"));
        }
        let usage = PoolStats {
            active_slots: active,
            live_blocks: b - free_b - retired_blocks,
            free_slots: free_s,
            free_blocks: free_b,
            retired_slots,
            retired_blocks,
            inline_slots: inline,
            arena_bytes: self.arena.size(),
            microblock_bytes: self.micro.size(),
        };
        Ok(Snapshot {
            revision: u64::from(r0) | (u64::from(r1) << 32),
            slots: output,
            usage,
        })
    }
}

pub(crate) fn read_words(
    dev: &wgpu::Device,
    q: &wgpu::Queue,
    b: &wgpu::Buffer,
    start: u64,
    len: u64,
) -> Result<Vec<u32>> {
    let staging = buffer(
        dev,
        "M1 audit readback",
        len,
        wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
    );
    let mut e = dev.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("M1 audit copy"),
    });
    e.copy_buffer_to_buffer(b, start, &staging, 0, Some(len));
    let ix = crate::gpu::submit_native(q, [e.finish()], "M1 audit copy")
        .map_err(|e| Error::invalid(e.to_string()))?;
    let (tx, rx) = std::sync::mpsc::channel();
    staging.slice(..).map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    crate::gpu::chunk8_mesh::wait(dev, ix)?;
    rx.recv_timeout(Duration::from_secs(30))
        .map_err(|e| Error::invalid(e.to_string()))?
        .map_err(|e| Error::invalid(e.to_string()))?;
    let view = staging
        .slice(..)
        .get_mapped_range()
        .map_err(|e| Error::invalid(e.to_string()))?;
    let words = bytemuck::cast_slice(&view).to_vec();
    drop(view);
    staging.unmap();
    Ok(words)
}
