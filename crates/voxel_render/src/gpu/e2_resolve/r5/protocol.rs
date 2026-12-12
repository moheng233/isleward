//! Checked R5 wire layout and a CPU oracle independent of bucket/ticket order.
//! This module intentionally builds without wgpu (including its unit tests).

use std::fmt;

pub const MAX_ENTITIES: u32 = 128;
pub const MAX_PIXELS: u32 = 1 << 24;
pub const TILE_WIDTH: u32 = 8;
pub const LANES: u32 = 64;
pub const STRIPES: u32 = 64;
pub const SKY: u32 = u32::MAX;
pub const FRONTEND_BIT: u32 = 1 << 31;
pub const SLOPE_BIT: u32 = 1 << 30;
pub const ORDINAL_MASK: u32 = SLOPE_BIT - 1;
pub const KEY_INVALID: u32 = FRONTEND_BIT;
pub const KEY_TICKET_MASK: u32 = MAX_PIXELS - 1;

pub const MAP_WORDS: u32 = 16;
pub const CULL_STATUS: usize = 8;
pub const CULL_TOTAL: usize = 9;
pub const CULL_NEXT_ENTITY: usize = 10;
/// Sticky across all warm-up/measured repeats on one frame slot. Neither N
/// cull init nor per-Resolve classification clears it.
pub const BATCH_STATUS_WORD: usize = 11;
pub const BATCH_STATUS_OFFSET: u64 = BATCH_STATUS_WORD as u64 * 4;
pub const R1_TRAILER_WORDS: u32 = 4;
pub const CLASS_HEADER_WORDS: u32 = 16;
pub const ENTITY_WORDS: u32 = 4;
pub const SCRATCH_HEADER_WORDS: u32 = 16;
pub const INDIRECT_WORDS: u32 = 4;
pub const CONFIG_WORDS: u32 = 8;

pub const CLASS_STATUS: u32 = 0;
pub const CLASS_TOTAL: u32 = 1;
pub const CLASS_ENTITIES: u32 = 2;
pub const CLASS_JOB_CAP: u32 = 3;
pub const CLASS_RUN: u32 = 4;
pub const UNARMED: u32 = FRONTEND_BIT;
pub const FAULT_ABI: u32 = 1 << 0;
pub const FAULT_RANGE: u32 = 1 << 1;
pub const FAULT_VIS: u32 = 1 << 2;
pub const FAULT_CAPACITY: u32 = 1 << 3;
pub const FAULT_SCATTER: u32 = 1 << 4;
pub const FAULT_INDIRECT: u32 = 1 << 5;
pub const FAULT_CULL: u32 = 1 << 6;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Error {
    Limit(&'static str),
    Layout(&'static str),
    Roster(&'static str),
    Allocate(&'static str),
    DeviceFault(u32),
    Pixel { linear: u32, reason: &'static str },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "E2 R5: {self:?}")
    }
}
impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Limits {
    pub max_buffer_bytes: u64,
    pub max_storage_binding_bytes: u64,
    pub max_texture_side: u32,
    pub max_groups: u32,
    pub max_group_size_x: u32,
    pub max_group_size_y: u32,
    pub max_group_invocations: u32,
    pub max_group_storage_bytes: u32,
    /// Caller-supplied budget for one frame buffer plus class-only buffers.
    /// Common attachments, cull/draw resources and other in-flight slots are extra.
    pub frame_and_class_budget: u64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Request {
    pub width: u32,
    pub height: u32,
    pub entities: u32,
    /// Published primitive bound, including each draw instance, not just assets.
    pub ordinal_capacity: u32,
    pub reserve_r1_trailer: bool,
    /// None reserves all pixels; a smaller cap is useful for rejection tests.
    pub job_capacity: Option<u32>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Layout {
    config: [u32; CONFIG_WORDS as usize],
    pixels: u32,
    class_base: u32,
    jobs_base: u32,
    frame_words: u32,
}

impl Layout {
    pub fn new(r: Request, l: Limits) -> Result<Self> {
        if !(1..=MAX_ENTITIES).contains(&r.entities) {
            return Err(Error::Limit("1..=128 entities"));
        }
        if !(1..=ORDINAL_MASK).contains(&r.ordinal_capacity) {
            return Err(Error::Limit("30-bit ordinal capacity"));
        }
        let pixels = u64::from(r.width) * u64::from(r.height);
        if pixels == 0 || pixels > u64::from(MAX_PIXELS) {
            return Err(Error::Limit("1..=2^24 pixels"));
        }
        if r.width.max(r.height) > l.max_texture_side {
            return Err(Error::Limit("texture extent"));
        }
        if l.max_group_size_x < MAX_ENTITIES
            || l.max_group_size_y < TILE_WIDTH
            || l.max_group_invocations < MAX_ENTITIES
            || l.max_group_storage_bytes < 4 * MAX_ENTITIES
        {
            return Err(Error::Limit("classification workgroup limits"));
        }
        let pixels = pixels as u32;
        let capacity = r.job_capacity.unwrap_or(pixels);
        if capacity > pixels {
            return Err(Error::Layout("job capacity exceeds pixel domain"));
        }
        if r.width
            .div_ceil(TILE_WIDTH)
            .max(r.height.div_ceil(TILE_WIDTH))
            > l.max_groups
        {
            return Err(Error::Limit("screen classification grid"));
        }
        Dispatch::new(capacity, l.max_groups)?;

        let trailer = if r.reserve_r1_trailer {
            R1_TRAILER_WORDS
        } else {
            0
        };
        let class_base =
            u64::from(MAP_WORDS) + 2 * u64::from(r.ordinal_capacity) + u64::from(trailer);
        let jobs_base = class_base + u64::from(CLASS_HEADER_WORDS + ENTITY_WORDS * r.entities);
        let frame_words = jobs_base + u64::from(capacity);
        let layout = Self {
            config: [
                r.width,
                r.height,
                r.entities,
                r.ordinal_capacity,
                trailer,
                capacity,
                l.max_groups,
                0,
            ],
            pixels,
            class_base: u32::try_from(class_base).map_err(|_| Error::Limit("class base"))?,
            jobs_base: u32::try_from(jobs_base).map_err(|_| Error::Limit("jobs base"))?,
            frame_words: u32::try_from(frame_words)
                .map_err(|_| Error::Limit("frame word count"))?,
        };
        let bound = l.max_buffer_bytes.min(l.max_storage_binding_bytes);
        for (size, name) in [
            (layout.frame_bytes(), "frame storage binding"),
            (layout.key_bytes(), "ticket storage binding"),
            (layout.scratch_bytes(), "bucket storage binding"),
            (layout.args_bytes(), "indirect storage binding"),
        ] {
            if size > bound {
                return Err(Error::Limit(name));
            }
        }
        if layout.total_buffer_bytes() > l.frame_and_class_budget {
            return Err(Error::Limit("frame plus classification budget"));
        }
        Ok(layout)
    }

    pub const fn config_words(self) -> [u32; CONFIG_WORDS as usize] {
        self.config
    }
    pub const fn cull_words(self) -> [u32; 4] {
        [self.entities(), self.job_capacity(), self.frame_words(), 0]
    }
    pub const fn extent(self) -> [u32; 2] {
        [self.config[0], self.config[1]]
    }
    pub const fn entities(self) -> u32 {
        self.config[2]
    }
    pub const fn ordinal_capacity(self) -> u32 {
        self.config[3]
    }
    pub const fn trailer_words(self) -> u32 {
        self.config[4]
    }
    pub const fn job_capacity(self) -> u32 {
        self.config[5]
    }
    pub const fn max_groups(self) -> u32 {
        self.config[6]
    }
    pub const fn pixels(self) -> u32 {
        self.pixels
    }
    pub const fn class_base(self) -> u32 {
        self.class_base
    }
    pub const fn jobs_base(self) -> u32 {
        self.jobs_base
    }
    pub const fn frame_words(self) -> u32 {
        self.frame_words
    }
    pub const fn frame_bytes(self) -> u64 {
        self.frame_words as u64 * 4
    }
    pub const fn key_bytes(self) -> u64 {
        self.pixels as u64 * 4
    }
    pub const fn scratch_bytes(self) -> u64 {
        (SCRATCH_HEADER_WORDS + 2 * STRIPES * self.entities()) as u64 * 4
    }
    pub const fn args_bytes(self) -> u64 {
        (INDIRECT_WORDS * self.entities()) as u64 * 4
    }
    pub const fn total_buffer_bytes(self) -> u64 {
        self.frame_bytes()
            + self.key_bytes()
            + self.scratch_bytes()
            + self.args_bytes()
            + CONFIG_WORDS as u64 * 4
    }

    pub fn entity_record(self, entity: u32) -> Option<u32> {
        (entity < self.entities())
            .then(|| self.class_base + CLASS_HEADER_WORDS + ENTITY_WORDS * entity)
    }

    pub fn indirect_offset(self, entity: u32) -> Option<u64> {
        (entity < self.entities()).then(|| u64::from(entity) * u64::from(INDIRECT_WORDS) * 4)
    }

    pub fn screen_grid(self) -> [u32; 2] {
        self.extent().map(|d| d.div_ceil(TILE_WIDTH))
    }

    pub fn stripe(self, linear: u32) -> Option<u32> {
        if linear >= self.pixels {
            return None;
        }
        let [width, _] = self.extent();
        let tile =
            (linear % width) / TILE_WIDTH + ((linear / width) / TILE_WIDTH) * self.screen_grid()[0];
        Some(tile % STRIPES)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Dispatch(pub [u32; 3]);

impl Dispatch {
    pub const ZERO: Self = Self([0, 1, 1]);

    pub fn new(jobs: u32, limit: u32) -> Result<Self> {
        if limit == 0 || jobs > MAX_PIXELS {
            return Err(Error::Limit("indirect extent"));
        }
        if jobs == 0 {
            return Ok(Self::ZERO);
        }
        let groups = jobs.div_ceil(LANES);
        let x = groups.min(limit);
        let y = groups.div_ceil(x);
        if y > limit || u64::from(x) * u64::from(y) * u64::from(LANES) > u64::from(u32::MAX) {
            return Err(Error::Limit("indirect grid or index"));
        }
        Ok(Self([x, y, 1]))
    }
}

pub fn pack_key(owner: u32, ticket: u32) -> Option<u32> {
    (owner < MAX_ENTITIES && ticket < MAX_PIXELS).then(|| (owner << 24) | ticket)
}

pub fn unpack_key(key: u32) -> Option<(u32, u32)> {
    (key & KEY_INVALID == 0).then(|| (key >> 24, key & KEY_TICKET_MASK))
}

fn reserve<T>(len: usize, what: &'static str) -> Result<Vec<T>> {
    let mut out = Vec::new();
    out.try_reserve_exact(len)
        .map_err(|_| Error::Allocate(what))?;
    Ok(out)
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Ranges {
    ends: Vec<u32>,
}

impl Ranges {
    pub fn from_counts(layout: Layout, counts: &[u32]) -> Result<Self> {
        if counts.len() != layout.entities() as usize {
            return Err(Error::Layout("one count per entity"));
        }
        let mut ends = reserve(counts.len(), "range ends")?;
        let mut end = 0u32;
        for &count in counts {
            end = end
                .checked_add(count)
                .filter(|&v| v <= layout.ordinal_capacity())
                .ok_or(Error::Limit("ordinal prefix capacity"))?;
            ends.push(end);
        }
        Ok(Self { ends })
    }

    pub fn from_ends(layout: Layout, ends: &[u32]) -> Result<Self> {
        validate_ends(layout, ends)?;
        let mut out = reserve(ends.len(), "range ends")?;
        out.extend_from_slice(ends);
        Ok(Self { ends: out })
    }

    pub fn ends(&self) -> &[u32] {
        &self.ends
    }
    pub fn total(&self) -> u32 {
        self.ends.last().copied().unwrap_or(0)
    }

    /// Sky is recognized before the reserved front-end bit is checked.
    pub fn visible_owner(&self, visibility: u32, linear: u32) -> Result<Option<u32>> {
        if visibility == SKY {
            return Ok(None);
        }
        if visibility & FRONTEND_BIT != 0 {
            return Err(Error::Pixel {
                linear,
                reason: "reserved visibility front-end bit",
            });
        }
        let ordinal = visibility & ORDINAL_MASK;
        if ordinal >= self.total() {
            return Err(Error::Pixel {
                linear,
                reason: "ordinal outside live frame",
            });
        }
        Ok(Some(self.ends.partition_point(|&end| end <= ordinal) as u32))
    }

    /// Write only the frozen cull status/count and the R5 header/owner metadata.
    /// Geometry/map contents are supplied by the caller; R1 trailer and sticky
    /// batch status are preserved.
    /// All checks precede the first write, even for externally supplied slices.
    pub fn seed_directory(&self, layout: Layout, frame: &mut [u32]) -> Result<()> {
        validate_ends(layout, &self.ends)?;
        if frame.len() != layout.frame_words() as usize {
            return Err(Error::Layout("frame word count"));
        }
        frame[CULL_STATUS] = 0;
        frame[CULL_TOTAL] = self.total();
        frame[CULL_NEXT_ENTITY] = layout.entities();
        let base = layout.class_base() as usize;
        frame[base..layout.jobs_base() as usize].fill(0);
        frame[base + CLASS_STATUS as usize] = UNARMED;
        frame[base + CLASS_ENTITIES as usize] = layout.entities();
        frame[base + CLASS_JOB_CAP as usize] = layout.job_capacity();
        for (index, record) in frame
            [base + CLASS_HEADER_WORDS as usize..layout.jobs_base() as usize]
            .chunks_exact_mut(ENTITY_WORDS as usize)
            .enumerate()
        {
            record[0] = self.ends[index];
        }
        Ok(())
    }
}

fn validate_ends(layout: Layout, ends: &[u32]) -> Result<()> {
    if ends.len() != layout.entities() as usize || ends.windows(2).any(|w| w[0] > w[1]) {
        return Err(Error::Layout("non-monotone or missing ordinal ends"));
    }
    if ends.last().copied().unwrap_or(0) > layout.ordinal_capacity() {
        return Err(Error::Limit("ordinal prefix capacity"));
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Segment {
    pub base: u32,
    pub count: u32,
    pub dispatch: Dispatch,
}

#[derive(Debug, Eq, PartialEq)]
pub struct Classification {
    pub segments: Vec<Segment>,
    pub jobs: Vec<u32>,
}

#[derive(Debug, Eq, PartialEq)]
pub struct Decoded<'a> {
    pub ranges: Ranges,
    pub segments: Vec<Segment>,
    pub jobs: &'a [u32],
}

/// Call after the batch's recorded submissions complete, with one word for
/// each slot used. A successful final frame receipt is not a substitute.
pub fn check_batch_status(expected_slots: usize, words: &[u32]) -> Result<()> {
    if expected_slots == 0 || words.len() != expected_slots {
        return Err(Error::Layout("missing or extra batch fault receipts"));
    }
    let bits = words.iter().fold(0, |a, &b| a | b);
    if bits != 0 {
        return Err(Error::DeviceFault(bits));
    }
    Ok(())
}

/// Reads the already completed frame's 16-word cull header, class tail at
/// `class_base`, and indirect records. The tail may end after the live jobs;
/// no readback of the full-capacity geometry map or job allocation is needed.
/// The caller must obtain these from the candidate submission's own ticket.
pub fn decode_device<'a>(
    layout: Layout,
    cull_header: &[u32],
    class_tail: &'a [u32],
    commands: &[u32],
) -> Result<Decoded<'a>> {
    let meta = (layout.jobs_base() - layout.class_base()) as usize;
    let stride = INDIRECT_WORDS as usize;
    if cull_header.len() != MAP_WORDS as usize
        || class_tail.len() < meta
        || commands.len() != stride * layout.entities() as usize
    {
        return Err(Error::Layout("incomplete device receipt"));
    }
    let status = class_tail[CLASS_STATUS as usize];
    if status != 0 {
        if commands.chunks_exact(stride).any(|a| a != [0, 1, 1, 0]) {
            return Err(Error::Layout(
                "faulted classifier left an armed or malformed command",
            ));
        }
        return Err(Error::DeviceFault(status));
    }
    let total = class_tail[CLASS_TOTAL as usize];
    if cull_header[CULL_STATUS] != 0
        || cull_header[CULL_NEXT_ENTITY] != layout.entities()
        || class_tail[CLASS_ENTITIES as usize] != layout.entities()
        || class_tail[CLASS_JOB_CAP as usize] != layout.job_capacity()
        || class_tail[CLASS_RUN as usize] != 2
        || total > layout.job_capacity()
    {
        return Err(Error::Layout("invalid device directory header"));
    }
    let jobs = class_tail
        .get(meta..meta + total as usize)
        .ok_or(Error::Layout("short live job readback"))?;
    let mut ends = reserve(layout.entities() as usize, "readback range ends")?;
    let mut segments = reserve(layout.entities() as usize, "readback segments")?;
    let mut prior = 0;
    let records = class_tail[CLASS_HEADER_WORDS as usize..meta].chunks_exact(ENTITY_WORDS as usize);
    for (record, raw) in records.zip(commands.chunks_exact(stride)) {
        let base = record[1];
        let count = record[2];
        if base != prior || count > total - prior {
            return Err(Error::Layout("non-contiguous device pixel segments"));
        }
        let dispatch = Dispatch::new(count, layout.max_groups())?;
        if raw[..3] != dispatch.0 || raw[3] != 0 {
            return Err(Error::Layout("unexpected device indirect command"));
        }
        ends.push(record[0]);
        segments.push(Segment {
            base,
            count,
            dispatch,
        });
        prior += count;
    }
    validate_ends(layout, &ends)?;
    let ranges = Ranges { ends };
    if ranges.total() != cull_header[CULL_TOTAL] || prior != total {
        return Err(Error::Layout("device ordinal or pixel totals disagree"));
    }
    Ok(Decoded {
        ranges,
        segments,
        jobs,
    })
}

/// CPU oracle deliberately uses no tile buckets or tickets. Jobs returned by the
/// GPU may have a different order within a segment.
pub fn classify_reference(layout: Layout, ranges: &Ranges, vis: &[u32]) -> Result<Classification> {
    validate_ends(layout, ranges.ends())?;
    if vis.len() != layout.pixels() as usize {
        return Err(Error::Layout("visibility word count"));
    }
    let mut count = [0u32; MAX_ENTITIES as usize];
    let mut live = 0u32;
    for (linear, &id) in vis.iter().enumerate() {
        if let Some(owner) = ranges.visible_owner(id, linear as u32)? {
            count[owner as usize] += 1;
            live += 1;
            if live > layout.job_capacity() {
                return Err(Error::DeviceFault(FAULT_CAPACITY));
            }
        }
    }
    let mut segments = reserve(layout.entities() as usize, "segments")?;
    let mut cursor = [0u32; MAX_ENTITIES as usize];
    let mut base = 0;
    for (owner, &n) in count[..layout.entities() as usize].iter().enumerate() {
        cursor[owner] = base;
        segments.push(Segment {
            base,
            count: n,
            dispatch: Dispatch::new(n, layout.max_groups())?,
        });
        base += n;
    }
    let mut jobs = reserve(live as usize, "reference jobs")?;
    jobs.resize(live as usize, 0);
    for (linear, &id) in vis.iter().enumerate() {
        if let Some(owner) = ranges.visible_owner(id, linear as u32)? {
            let at = &mut cursor[owner as usize];
            jobs[*at as usize] = linear as u32;
            *at += 1;
        }
    }
    Ok(Classification { segments, jobs })
}

/// Audit a device readback without requiring atomic-ticket ordering.
pub fn verify_device(
    layout: Layout,
    ranges: &Ranges,
    vis: &[u32],
    status: u32,
    segments: &[Segment],
    jobs: &[u32],
) -> Result<()> {
    if status != 0 {
        return Err(Error::DeviceFault(status));
    }
    let reference = classify_reference(layout, ranges, vis)?;
    if reference.segments != segments || reference.jobs.len() != jobs.len() {
        return Err(Error::Layout(
            "unexpected pixel segments, indirect grids or live count",
        ));
    }
    let words = layout.pixels().div_ceil(32) as usize;
    let mut seen = reserve(words, "audit dedup bitmap")?;
    seen.resize(words, 0u32);
    for (owner, segment) in segments.iter().enumerate() {
        for &linear in &jobs[segment.base as usize..(segment.base + segment.count) as usize] {
            let Some(&id) = vis.get(linear as usize) else {
                return Err(Error::Pixel {
                    linear,
                    reason: "job outside screen",
                });
            };
            if ranges.visible_owner(id, linear)? != Some(owner as u32) {
                return Err(Error::Pixel {
                    linear,
                    reason: "job points to sky or another owner",
                });
            }
            let word = &mut seen[linear as usize / 32];
            let bit = 1 << (linear % 32);
            if *word & bit != 0 {
                return Err(Error::Pixel {
                    linear,
                    reason: "duplicate device job",
                });
            }
            *word |= bit;
        }
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct Generation {
    pub asset_id: u64,
    pub resident_id: u64,
    pub revision: u64,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct EntityVersion {
    pub stable_id: u64,
    pub geometry: Generation,
    pub edges: Generation,
    pub pose_epoch: u64,
}

#[derive(Debug, Eq, PartialEq)]
pub struct Roster {
    epoch: u64,
    entries: Vec<EntityVersion>,
}

impl Roster {
    pub fn new(epoch: u64, layout: Layout, entries: &[EntityVersion]) -> Result<Self> {
        if entries.len() != layout.entities() as usize {
            return Err(Error::Roster("roster count differs from frame ABI"));
        }
        let mut ordered = reserve(entries.len(), "frame roster")?;
        ordered.extend_from_slice(entries);
        ordered.sort_unstable_by_key(|e| e.stable_id);
        if ordered.windows(2).any(|w| w[0].stable_id == w[1].stable_id) {
            return Err(Error::Roster("duplicate stable entity"));
        }
        if ordered.iter().any(|e| e.geometry != e.edges) {
            return Err(Error::Roster(
                "edge data does not belong to this asset/Resident/revision",
            ));
        }
        let mut by_resident = [0usize; MAX_ENTITIES as usize];
        let active = &mut by_resident[..ordered.len()];
        for (i, slot) in active.iter_mut().enumerate() {
            *slot = i;
        }
        active.sort_unstable_by_key(|&i| ordered[i].geometry.resident_id);
        if active.windows(2).any(|w| {
            let (a, b) = (ordered[w[0]].geometry, ordered[w[1]].geometry);
            a.resident_id == b.resident_id && a != b
        }) {
            return Err(Error::Roster(
                "one Resident cannot supply different active generations",
            ));
        }
        Ok(Self {
            epoch,
            entries: ordered,
        })
    }

    pub fn epoch(&self) -> u64 {
        self.epoch
    }
    pub fn entries(&self) -> &[EntityVersion] {
        &self.entries
    }
}

/// Staging is owned and private. Drop on allocation/error; a successful switch
/// returns the old handles so the caller can keep them through completion/H=2.
#[derive(Debug)]
pub struct Staged<T> {
    roster: Roster,
    resources: T,
}

impl<T> Staged<T> {
    pub fn prepare<F>(roster: Roster, allocate: F) -> Result<Self>
    where
        F: FnOnce(&Roster) -> Result<T>,
    {
        let resources = allocate(&roster)?;
        Ok(Self { roster, resources })
    }

    pub fn roster(&self) -> &Roster {
        &self.roster
    }
    pub fn resources(&self) -> &T {
        &self.resources
    }
}

/// The caller reads this from the completed submission, never from anticipated
/// CPU state. A submission-index/ticket check is an external integration duty.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Receipt {
    pub epoch: u64,
    pub status: u32,
}

#[derive(Debug)]
pub struct Publication<T> {
    active: Staged<T>,
}

impl<T> Publication<T> {
    pub fn new(candidate: Staged<T>, receipt: Receipt) -> Result<Self> {
        accept(&candidate.roster, receipt)?;
        Ok(Self { active: candidate })
    }

    pub fn active(&self) -> &Staged<T> {
        &self.active
    }

    pub fn publish(&mut self, candidate: Staged<T>, receipt: Receipt) -> Result<Staged<T>> {
        accept(&candidate.roster, receipt)?;
        if candidate.roster.epoch() <= self.active.roster.epoch() {
            return Err(Error::Roster("non-increasing frame epoch"));
        }
        Ok(std::mem::replace(&mut self.active, candidate))
    }
}

fn accept(roster: &Roster, receipt: Receipt) -> Result<()> {
    if receipt.epoch != roster.epoch() {
        return Err(Error::Roster("receipt is for another candidate"));
    }
    if receipt.status != 0 {
        return Err(Error::DeviceFault(receipt.status));
    }
    Ok(())
}

#[cfg(test)]
#[path = "protocol_tests.rs"]
mod tests;
