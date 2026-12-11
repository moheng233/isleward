use std::{collections::BTreeMap, sync::Arc};

use bytemuck::{Pod, Zeroable};
use glam::IVec3;
use voxel::{BLOCK_SIZE, Chunk, ModelVersion, Slot, Symbol, shape::SHAPE_COUNT};

use super::{
    BANKS, Error, HEADER, NODE, PAYLOAD, PoolConfig,
    arena::{Arenas, Span},
};

const _: () = assert!(BLOCK_SIZE == 32);
pub(super) const UNIFORM: u32 = 1;
pub(super) const INLINE_BRICK: u32 = 1 << 31;
pub(super) const PAYLOAD_SHIFT: u32 = 30;
pub(super) const PAYLOAD_MASK: u32 = (1 << PAYLOAD_SHIFT) - 1;
pub(super) const PUBLISH: Span = Span {
    bank: NODE,
    first: 0,
    count: 4,
};
const FAN: usize = 64;

/// GPU Node16 槽应内联这四个字，不存它在父表中的地址。混合态的 base
/// 只指向自己的 Brick4 表；该表或本节点空/均质状态变化时才需联动更新槽。
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct Node16Record(pub(super) [u32; 4]);

impl Node16Record {
    pub const EMPTY: Self = Self([0; 4]);
    pub const fn words(self) -> [u32; 4] {
        self.0
    }
    pub const fn is_empty(self) -> bool {
        self.mask() == 0 && self.kind() == 0
    }
    pub const fn uniform_symbol(self) -> Option<Symbol> {
        if self.kind() == UNIFORM {
            Some(Symbol(self.base() as u16))
        } else {
            None
        }
    }
    pub(super) const fn uniform(raw: u32) -> Self {
        if raw == 0 {
            Self::EMPTY
        } else {
            Self([u32::MAX, u32::MAX, raw, UNIFORM])
        }
    }
    const fn branch(mask: u64, base: u32) -> Self {
        Self([mask as u32, (mask >> 32) as u32, base, 0])
    }
    pub(super) const fn mask(self) -> u64 {
        self.0[0] as u64 | ((self.0[1] as u64) << 32)
    }
    pub(super) const fn base(self) -> u32 {
        self.0[2]
    }
    pub(super) const fn kind(self) -> u32 {
        self.0[3]
    }
    fn child_at(self, slot: usize) -> Option<u32> {
        let bit = 1_u64 << slot;
        (self.mask() & bit != 0).then(|| self.base() + (self.mask() & (bit - 1)).count_ones() * 4)
    }
}

/// `parent_word` 只作移动诊断，禁止作为槽引用。父级折叠时没有物理表项。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LocatedNode16 {
    pub record: Node16Record,
    pub parent_word: Option<u32>,
}

#[inline]
fn ordinal(p: IVec3) -> usize {
    ((p.x & 3) | ((p.y & 3) << 2) | ((p.z & 3) << 4)) as usize
}
#[inline]
pub(super) fn digit(i: usize) -> IVec3 {
    IVec3::new((i & 3) as i32, ((i >> 2) & 3) as i32, (i >> 4) as i32)
}
#[inline]
pub(super) fn bits(mut mask: u64) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        if mask == 0 {
            return None;
        }
        let slot = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        Some(slot)
    })
}

#[derive(Clone, Copy)]
enum Source<'a> {
    Flat(u16),
    Dense(&'a Chunk),
}

impl<'a> Source<'a> {
    fn slot(slot: Option<&'a Slot>) -> Self {
        match slot {
            None | Some(Slot::Empty) => Self::Flat(0),
            Some(Slot::Uniform(f)) => Self::Flat(f.symbol().0),
            Some(Slot::Chunk(c)) if c.occupied() == 32 * 32 * 32 && c.slots().len() == 1 => {
                let s = c.symbol_of_slot(0).expect("one published symbol");
                // A 32³ full-slope chunk is not a UniformSolid; preserve its shape in every brick.
                if s.shape() == voxel::Shape::Full.as_u8() {
                    Self::Flat(s.0)
                } else {
                    Self::Dense(c)
                }
            }
            Some(Slot::Chunk(c)) => Self::Dense(c),
        }
    }

    fn brick_same(self, other: Self, local: IVec3) -> bool {
        let [x, y, z] = local.to_array().map(|i| i as usize);
        let rows = || (z..z + 4).flat_map(|z| (y..y + 4).map(move |y| y + 32 * z));
        match (self, other) {
            (Self::Flat(a), Self::Flat(b)) => a == b,
            (Self::Dense(a), Self::Dense(b)) => {
                std::ptr::eq(a, b) || rows().all(|i| a.row(i)[x..x + 4] == b.row(i)[x..x + 4])
            }
            (Self::Dense(c), Self::Flat(s)) | (Self::Flat(s), Self::Dense(c)) => {
                rows().all(|i| c.row(i)[x..x + 4] == [s; 4])
            }
        }
    }
}

fn validate_symbol(raw: u16, at: IVec3) -> Result<u32, Error> {
    let shape = usize::from(Symbol(raw).shape());
    if raw != 0
        && (shape == 0
            || shape >= SHAPE_COUNT
            || raw & !(Symbol::SHAPE_MASK | Symbol::MATERIAL_MASK) != 0)
    {
        return Err(Error::UnsupportedSymbol {
            position: at.to_array(),
            raw,
        });
    }
    Ok(u32::from(raw))
}

trait Sink {
    fn try_put(&mut self, bank: usize, words: &[u32]) -> Option<Span>;
    fn free(&self, bank: usize) -> u64;

    fn put(&mut self, bank: usize, words: &[u32]) -> Result<Span, Error> {
        self.try_put(bank, words).ok_or_else(|| Error::Capacity {
            pool: if bank == NODE { "node" } else { "brick_header" },
            request_bytes: size_of_val(words) as u64,
            free_bytes: self.free(bank),
        })
    }

    fn payload(&mut self, words: &[u32]) -> Result<u32, Error> {
        for bank in PAYLOAD..BANKS {
            if let Some(span) = self.try_put(bank, words) {
                return Ok(((bank - PAYLOAD) as u32) << PAYLOAD_SHIFT | span.first);
            }
        }
        Err(Error::Capacity {
            pool: "brick_payload",
            request_bytes: size_of_val(words) as u64,
            free_bytes: (PAYLOAD..BANKS).map(|i| self.free(i)).sum(),
        })
    }
}

// Lowest child table: zero is absent (never stored in a packed table), high bit tags
// inline full symbols; all other nonzero values encode a three-word header offset + 1.
fn brick(source: Source<'_>, at: IVec3, sink: &mut impl Sink) -> Result<u32, Error> {
    let Source::Dense(c) = source else {
        let Source::Flat(s) = source else {
            unreachable!()
        };
        return Ok(if s == 0 {
            0
        } else {
            INLINE_BRICK | validate_symbol(s, at)?
        });
    };
    let [x, y, z] = (at & IVec3::splat(31)).to_array().map(|v| v as usize);
    let mut mask = 0u64;
    let mut words = [0u32; FAN];
    let mut len = 0;
    let first = c.row(y + 32 * z)[x];
    // Full-symbol bricks dominate this fixture. First test the borrowed 4-word rows;
    // empty and uniform bricks never enter the payload allocator.
    let flat_ok = first == 0 || Symbol(first).shape() == voxel::Shape::Full.as_u8();
    if flat_ok
        && (z..z + 4).all(|iz| (y..y + 4).all(|iy| c.row(iy + 32 * iz)[x..x + 4] == [first; 4]))
    {
        return Ok(if first == 0 {
            0
        } else {
            INLINE_BRICK | validate_symbol(first, at)?
        });
    }
    for j in 0..16 {
        let row = &c.row(y + (j & 3) + 32 * (z + (j >> 2)))[x..x + 4];
        for (k, &raw) in row.iter().enumerate() {
            if raw != 0 {
                let i = 4 * j + k;
                mask |= 1_u64 << i;
                words[len] = validate_symbol(raw, at + digit(i))?;
                len += 1;
            }
        }
    }
    debug_assert_ne!(len, 0);
    let addr = sink.payload(&words[..len])?;
    Ok(sink
        .put(HEADER, &[mask as u32, (mask >> 32) as u32, addr])?
        .first
        + 1)
}

fn pack_bricks(items: [u32; FAN], sink: &mut impl Sink) -> Result<Node16Record, Error> {
    if (items[0] == 0 || items[0] & INLINE_BRICK != 0) && items[1..].iter().all(|&x| x == items[0])
    {
        return Ok(Node16Record::uniform(items[0] & !INLINE_BRICK));
    }
    let mut packed = [0; FAN];
    let mut mask = 0u64;
    let mut count = 0;
    for (slot, item) in items.into_iter().enumerate() {
        if item != 0 {
            mask |= 1u64 << slot;
            packed[count] = item;
            count += 1;
        }
    }
    Ok(Node16Record::branch(
        mask,
        sink.put(NODE, &packed[..count])?.first,
    ))
}

fn pack_nodes(items: [Node16Record; FAN], sink: &mut impl Sink) -> Result<Node16Record, Error> {
    if (items[0].is_empty() || items[0].kind() == UNIFORM)
        && items[1..].iter().all(|&x| x == items[0])
    {
        return Ok(items[0]);
    }
    let mut packed = [Node16Record::EMPTY; FAN];
    let mut mask = 0u64;
    let mut count = 0;
    for (slot, item) in items.into_iter().enumerate() {
        if !item.is_empty() {
            mask |= 1u64 << slot;
            packed[count] = item;
            count += 1;
        }
    }
    Ok(Node16Record::branch(
        mask,
        sink.put(NODE, bytemuck::cast_slice(&packed[..count]))?
            .first,
    ))
}

fn chunk(source: Source<'_>, at: IVec3, sink: &mut impl Sink) -> Result<Node16Record, Error> {
    if let Source::Flat(raw) = source {
        return Ok(Node16Record::uniform(validate_symbol(raw, at)?));
    }
    let mut refs = [0; FAN];
    for (i, r) in refs.iter_mut().enumerate() {
        *r = brick(source, at + digit(i) * 4, sink)?;
    }
    pack_bricks(refs, sink)
}

fn region(source: &ModelVersion, at: IVec3, sink: &mut impl Sink) -> Result<Node16Record, Error> {
    let banks: [Source<'_>; 8] = std::array::from_fn(|i| {
        let b = IVec3::new((i & 1) as i32, ((i >> 1) & 1) as i32, (i >> 2) as i32);
        Source::slot(source.block_slot((at >> 5) + b))
    });
    let mut nodes = [Node16Record::EMPTY; FAN];
    for (i, n) in nodes.iter_mut().enumerate() {
        let d = digit(i);
        let b: IVec3 = d >> 1;
        *n = chunk(banks[(b.x + 2 * b.y + 4 * b.z) as usize], at + d * 16, sink)?;
    }
    pack_nodes(nodes, sink)
}

#[derive(Default)]
pub(super) struct Roots {
    entries: BTreeMap<[i32; 3], u32>,
    directory: Option<Span>,
}

impl Roots {
    fn seal(entries: BTreeMap<[i32; 3], u32>, sink: &mut impl Sink) -> Result<Self, Error> {
        let words: Vec<u32> = entries
            .iter()
            .flat_map(|(&[x, y, z], &id)| [x as u32, y as u32, z as u32, id])
            .collect();
        let directory = if words.is_empty() {
            None
        } else {
            Some(sink.put(NODE, &words)?)
        };
        Ok(Self { entries, directory })
    }

    fn publication(&self, revision: u64) -> [u32; 4] {
        [
            self.directory.map_or(0, |span| span.first),
            self.entries.len() as u32,
            revision as u32,
            (revision >> 32) as u32,
        ]
    }
}

pub(super) struct Initial {
    pub words: [Vec<u32>; BANKS],
    pub arenas: Arenas,
    roots: Roots,
}

impl Sink for Initial {
    fn try_put(&mut self, bank: usize, words: &[u32]) -> Option<Span> {
        let span = self.arenas.alloc(bank, words.len() as u32)?;
        assert_eq!(self.words[bank].len(), span.first as usize);
        self.words[bank].extend_from_slice(words);
        Some(span)
    }
    fn free(&self, bank: usize) -> u64 {
        self.arenas.free_bytes(bank)
    }
}

impl Initial {
    pub fn build(source: &ModelVersion, cap: PoolConfig) -> Result<Self, Error> {
        cap.validate()?;
        let mut image = Self {
            words: cap
                .bytes()
                .map(|size| Vec::with_capacity(size as usize / 4)),
            arenas: Arenas::new(cap),
            roots: Roots::default(),
        };
        assert_eq!(image.put(NODE, &[0; 4])?, PUBLISH);
        let mut regions = BTreeMap::<[i32; 3], u64>::new();
        source.for_each_block(|b, _| {
            *regions.entry((b >> 3i32).to_array()).or_default() |= 1u64 << ordinal(b >> 1);
        });
        let mut entries = BTreeMap::new();
        for (key, mask) in regions {
            let at = IVec3::from_array(key) * 256;
            let mut nodes = [Node16Record::EMPTY; FAN];
            for i in bits(mask) {
                nodes[i] = region(source, at + digit(i) * 64, &mut image)?;
            }
            let node = pack_nodes(nodes, &mut image)?;
            debug_assert!(!node.is_empty());
            entries.insert(key, image.put(NODE, &node.0)?.first);
        }
        image.roots = Roots::seal(entries, &mut image)?;
        image.words[NODE][..4].copy_from_slice(&image.roots.publication(source.version()));
        image.arenas.mark_peak();
        Ok(image)
    }

    pub fn into_host(self, source: Arc<ModelVersion>) -> Host {
        let [node, header, ..] = self.words;
        Host {
            arenas: self.arenas,
            roots: self.roots,
            meta: [node, header],
            source,
        }
    }
}

#[derive(Clone, Copy)]
struct Change<'a> {
    sector: [i32; 3],
    region: usize,
    node: usize,
    at: IVec3,
    source: Source<'a>,
}

fn dirty<'a>(base: &ModelVersion, target: &'a ModelVersion) -> (usize, Vec<Change<'a>>) {
    let mut candidates = 0;
    let mut out = Vec::new();
    for edit in &target.journal().changes {
        let (lo, hi) = if edit.whole_block {
            (IVec3::ZERO, IVec3::splat(7))
        } else {
            (edit.local_aabb.min >> 2, edit.local_aabb.max >> 2)
        };
        let old = Source::slot(base.block_slot(edit.block));
        let source = Source::slot(target.block_slot(edit.block));
        for z in lo.z..=hi.z {
            for y in lo.y..=hi.y {
                for x in lo.x..=hi.x {
                    let local = IVec3::new(x, y, z) * 4;
                    candidates += 1;
                    if !old.brick_same(source, local) {
                        let at = edit.block * 32 + local;
                        out.push(Change {
                            sector: (at >> 8i32).to_array(),
                            region: ordinal(at >> 6),
                            node: ordinal(at >> 4),
                            at,
                            source,
                        });
                    }
                }
            }
        }
    }
    out.sort_unstable_by_key(|d| (d.sector, d.region, d.node, ordinal(d.at >> 2)));
    (candidates, out)
}

#[derive(Clone, Copy)]
pub(super) struct Blit {
    pub dst: Span,
    pub src: u32,
}

#[derive(Default)]
pub(super) struct Scatter {
    pub words: [Vec<u32>; BANKS],
    pub blits: [Vec<Blit>; BANKS],
}

impl Scatter {
    fn add(&mut self, dst: Span, words: &[u32]) {
        let w = &mut self.words[dst.bank];
        let src = w.len() as u32;
        w.extend_from_slice(words);
        let b = &mut self.blits[dst.bank];
        if let Some(last) = b.last_mut()
            && last.dst.end() == dst.first
        {
            last.dst.count += dst.count;
        } else {
            b.push(Blit { dst, src });
        }
    }
}

pub(super) struct Plan {
    pub scatter: Scatter,
    pub publication: [u32; 4],
    pub retired: Vec<Span>,
    pub fresh: Vec<Span>,
    pub dirty_bricks: usize,
    pub candidate_bricks: usize,
    pub traced_brick_origins: Vec<IVec3>,
    roots: Option<Roots>,
}

struct Builder<'a> {
    arenas: &'a mut Arenas,
    meta: &'a [Vec<u32>; 2],
    scatter: Scatter,
    allocated: Vec<Span>,
    retired: Vec<Span>,
}

impl Drop for Builder<'_> {
    fn drop(&mut self) {
        for span in self.allocated.drain(..).rev() {
            self.arenas.release(span);
        }
    }
}

impl Sink for Builder<'_> {
    fn try_put(&mut self, bank: usize, words: &[u32]) -> Option<Span> {
        let s = self.arenas.alloc(bank, words.len() as u32)?;
        self.allocated.push(s);
        self.scatter.add(s, words);
        Some(s)
    }
    fn free(&self, bank: usize) -> u64 {
        self.arenas.free_bytes(bank)
    }
}

fn node(words: &[u32], first: u32) -> Node16Record {
    let p = first as usize;
    Node16Record(words[p..p + 4].try_into().expect("four node words"))
}

impl Builder<'_> {
    fn expand_nodes(&mut self, parent: Node16Record) -> [Node16Record; FAN] {
        if parent.kind() == UNIFORM {
            return [parent; FAN];
        }
        let mut items = [Node16Record::EMPTY; FAN];
        if parent.is_empty() {
            return items;
        }
        for (rank, slot) in bits(parent.mask()).enumerate() {
            items[slot] = node(&self.meta[NODE], parent.base() + rank as u32 * 4);
        }
        self.retired.push(Span {
            bank: NODE,
            first: parent.base(),
            count: parent.mask().count_ones() * 4,
        });
        items
    }

    fn patch_chunk(
        &mut self,
        old: Node16Record,
        changes: &[Change<'_>],
    ) -> Result<Node16Record, Error> {
        let mut refs = [0u32; FAN];
        if old.kind() == UNIFORM {
            refs.fill(INLINE_BRICK | old.base());
        } else if !old.is_empty() {
            let first = old.base() as usize;
            for (i, slot) in bits(old.mask()).enumerate() {
                refs[slot] = self.meta[NODE][first + i];
            }
            self.retired.push(Span {
                bank: NODE,
                first: old.base(),
                count: old.mask().count_ones(),
            });
        }
        for change in changes {
            let r = &mut refs[ordinal(change.at >> 2)];
            if *r != 0 && *r & INLINE_BRICK == 0 {
                let first = *r - 1;
                let h = first as usize;
                let [lo, hi, addr] = self.meta[HEADER][h..h + 3]
                    .try_into()
                    .expect("three header words");
                self.retired.push(Span {
                    bank: HEADER,
                    first,
                    count: 3,
                });
                self.retired.push(Span {
                    bank: PAYLOAD + (addr >> PAYLOAD_SHIFT) as usize,
                    first: addr & PAYLOAD_MASK,
                    count: u32::count_ones(lo) + u32::count_ones(hi),
                });
            }
            *r = brick(change.source, change.at, self)?;
        }
        pack_bricks(refs, self)
    }

    fn patch_region(
        &mut self,
        old: Node16Record,
        changes: &[Change<'_>],
    ) -> Result<Node16Record, Error> {
        let mut items = self.expand_nodes(old);
        for group in changes.chunk_by(|a, b| a.node == b.node) {
            let i = group[0].node;
            items[i] = self.patch_chunk(items[i], group)?;
        }
        pack_nodes(items, self)
    }

    fn patch_sector(
        &mut self,
        old: Node16Record,
        changes: &[Change<'_>],
    ) -> Result<Node16Record, Error> {
        let mut items = self.expand_nodes(old);
        for group in changes.chunk_by(|a, b| a.region == b.region) {
            let i = group[0].region;
            items[i] = self.patch_region(items[i], group)?;
        }
        pack_nodes(items, self)
    }
}

pub(super) struct Host {
    pub arenas: Arenas,
    roots: Roots,
    // Metadata only, never a second payload mirror or writable voxel model.
    meta: [Vec<u32>; 2],
    pub source: Arc<ModelVersion>,
}

pub(super) struct Undo {
    source: Arc<ModelVersion>,
    roots: Option<Roots>,
    owned: Vec<Span>,
}

impl Host {
    pub fn derive(&mut self, target: &Arc<ModelVersion>) -> Result<Option<Plan>, Error> {
        self.derive_impl(target, false)
    }

    pub(super) fn derive_traced(&mut self, target: &Arc<ModelVersion>) -> Result<Option<Plan>, Error> {
        self.derive_impl(target, true)
    }

    fn derive_impl(&mut self, target: &Arc<ModelVersion>, trace: bool) -> Result<Option<Plan>, Error> {
        if Arc::ptr_eq(&self.source, target) {
            return Ok(None);
        }
        let resident = self.source.version();
        let journal_base = target.journal().source_revision;
        let revision = target.version();
        if journal_base != resident || resident.checked_add(1) != Some(revision) {
            return Err(Error::InvalidRevision {
                resident,
                target: revision,
                journal_base,
            });
        }
        let (candidate_bricks, changes) = dirty(&self.source, target);
        let mut b = Builder {
            arenas: &mut self.arenas,
            meta: &self.meta,
            scatter: Scatter::default(),
            allocated: Vec::new(),
            retired: Vec::new(),
        };
        let roots = if changes.is_empty() {
            None
        } else {
            let mut entries = self.roots.entries.clone();
            for group in changes.chunk_by(|a, b| a.sector == b.sector) {
                let key = group[0].sector;
                let old = entries.remove(&key).map_or(Node16Record::EMPTY, |first| {
                    b.retired.push(Span {
                        bank: NODE,
                        first,
                        count: 4,
                    });
                    node(&self.meta[NODE], first)
                });
                let new = b.patch_sector(old, group)?;
                if !new.is_empty() {
                    entries.insert(key, b.put(NODE, &new.0)?.first);
                }
            }
            b.retired.extend(self.roots.directory);
            Some(Roots::seal(entries, &mut b)?)
        };
        let publication = roots.as_ref().unwrap_or(&self.roots).publication(revision);
        Ok(Some(Plan {
            scatter: std::mem::take(&mut b.scatter),
            publication,
            retired: std::mem::take(&mut b.retired),
            fresh: std::mem::take(&mut b.allocated),
            roots,
            dirty_bricks: changes.len(),
            candidate_bricks,
            traced_brick_origins: if trace { changes.iter().map(|c| c.at).collect() } else { Vec::new() },
        }))
    }

    pub(super) fn publication(&self) -> [u32; 4] {
        self.roots.publication(self.source.version())
    }

    pub fn cancel(&mut self, plan: &mut Plan) {
        for span in plan.fresh.drain(..).rev() {
            self.arenas.release(span);
        }
    }

    fn apply_words(&mut self, plan: &Plan) {
        for (i, bank) in self.meta.iter_mut().enumerate() {
            for b in &plan.scatter.blits[i] {
                let dst = b.dst;
                let end = dst.end() as usize;
                if bank.len() < end {
                    bank.resize(end, 0);
                }
                bank[dst.first as usize..end].copy_from_slice(
                    &plan.scatter.words[i][b.src as usize..(b.src + dst.count) as usize],
                );
            }
        }
        self.meta[NODE][..4].copy_from_slice(&plan.publication);
        self.arenas.mark_peak();
    }

    pub fn commit(&mut self, plan: &mut Plan, source: Arc<ModelVersion>) {
        self.apply_words(plan);
        if let Some(roots) = plan.roots.take() {
            self.roots = roots;
        }
        self.source = source;
    }

    pub(super) fn commit_guarded(&mut self, plan: &mut Plan, source: Arc<ModelVersion>) -> Undo {
        self.apply_words(plan);
        Undo {
            source: std::mem::replace(&mut self.source, source),
            roots: plan
                .roots
                .take()
                .map(|r| std::mem::replace(&mut self.roots, r)),
            owned: std::mem::take(&mut plan.fresh),
        }
    }

    pub(super) fn undo(&mut self, old: Undo) {
        for span in old.owned.into_iter().rev() {
            self.arenas.release(span);
        }
        if let Some(roots) = old.roots {
            self.roots = roots;
        }
        self.source = old.source;
        self.meta[NODE][..4].copy_from_slice(&self.roots.publication(self.source.version()));
    }

    pub fn locate_node16(&self, at: IVec3) -> LocatedNode16 {
        let mut address = self.roots.entries.get(&(at >> 8i32).to_array()).copied();
        for shift in [6, 4] {
            let n = address.map_or(Node16Record::EMPTY, |i| node(&self.meta[NODE], i));
            if n.kind() == UNIFORM {
                return LocatedNode16 {
                    record: n,
                    parent_word: None,
                };
            }
            address = n.child_at(ordinal(at >> shift));
        }
        LocatedNode16 {
            record: address.map_or(Node16Record::EMPTY, |i| node(&self.meta[NODE], i)),
            parent_word: address,
        }
    }
}
