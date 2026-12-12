use voxel::ModelVersion;

use super::{
    BANKS, Error, GpuTree, HEADER, NODE, PAYLOAD,
    arena::Span,
    device::{receive_map, request_map, wait},
    image::{INLINE_BRICK, Initial, PAYLOAD_MASK, PAYLOAD_SHIFT, PUBLISH, UNIFORM},
};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Audit {
    pub revision: u64,
    pub sectors: u32,
    pub branch_nodes: u64,
    pub uniform_nodes: u64,
    pub uniform_bricks: u64,
    pub mixed_bricks: u64,
    pub occupied_voxels: u64,
    pub fingerprint: u64,
    pub reachable_bytes: [u64; BANKS],
}

fn fail(why: impl Into<String>) -> Error {
    Error::Audit(why.into())
}

fn part(words: &[u32], first: u32, count: u32) -> Result<&[u32], Error> {
    let a = first as usize;
    words.get(a..a + count as usize).ok_or_else(|| {
        fail(format!(
            "range {first}+{count} exceeds {} words",
            words.len()
        ))
    })
}

pub(super) struct Walker<'a> {
    actual: [&'a [u32]; BANKS],
    expected: [&'a [u32]; BANKS],
    pub spans: [Vec<(u32, u32)>; BANKS],
    pub audit: Audit,
}

impl<'a> Walker<'a> {
    fn mark(&mut self, bank: usize, start: u32, count: u32) {
        if count == 0 {
            return;
        }
        self.spans[bank].push((start, count));
        self.audit.reachable_bytes[bank] += u64::from(count) * 4;
    }

    fn hash(&mut self, words: &[u32]) {
        for &w in words {
            self.audit.fingerprint =
                (self.audit.fingerprint ^ u64::from(w)).wrapping_mul(0x100000001b3);
        }
    }

    pub fn compare(
        actual: [&'a [u32]; BANKS],
        expected: [&'a [u32]; BANKS],
    ) -> Result<Self, Error> {
        let mut walker = Self {
            actual,
            expected,
            spans: Default::default(),
            audit: Audit {
                fingerprint: 0xcbf29ce484222325,
                ..Default::default()
            },
        };
        let a = part(actual[NODE], 0, 4)?;
        let b = part(expected[NODE], 0, 4)?;
        if a[1..] != b[1..] {
            return Err(fail(format!("publication mismatch: {a:?} != {b:?}")));
        }
        walker.audit.revision = u64::from(a[2]) | (u64::from(a[3]) << 32);
        walker.audit.sectors = a[1];
        walker.mark(NODE, PUBLISH.first, PUBLISH.count);
        if a[1] == 0 {
            if a[0] != 0 {
                return Err(fail("empty publication has a directory"));
            }
            return Ok(walker);
        }
        let count = a[1]
            .checked_mul(4)
            .ok_or_else(|| fail("root count overflow"))?;
        walker.mark(NODE, a[0], count);
        let lhs = part(actual[NODE], a[0], count)?;
        let rhs = part(expected[NODE], b[0], count)?;
        for (l, r) in lhs.chunks_exact(4).zip(rhs.chunks_exact(4)) {
            if l[..3] != r[..3] {
                return Err(fail(format!("Sector key mismatch: {l:?} != {r:?}")));
            }
            walker.hash(&l[..3]);
            walker.mark(NODE, l[3], 4);
            walker.node(l[3], r[3], 256).map_err(|e| {
                fail(format!(
                    "Sector {:?}: {e}",
                    l[..3].iter().map(|&x| x as i32).collect::<Vec<_>>()
                ))
            })?;
        }
        Ok(walker)
    }

    fn node(&mut self, left: u32, right: u32, edge: u32) -> Result<(), Error> {
        let a = part(self.actual[NODE], left, 4)?;
        let b = part(self.expected[NODE], right, 4)?;
        if a[..2] != b[..2] || a[3] != b[3] {
            return Err(fail(format!("node {edge}³ {left}: {a:?} != {b:?}")));
        }
        self.hash(&[a[0], a[1], a[3]]);
        if a[3] == UNIFORM {
            if a[2] != b[2] {
                return Err(fail(format!("uniform {edge}³ {left}: {a:?} != {b:?}")));
            }
            self.hash(&[a[2]]);
            let voxels = u64::from(edge).pow(3);
            self.audit.uniform_nodes += 1;
            self.audit.uniform_bricks += voxels / 64;
            self.audit.occupied_voxels += voxels;
            return Ok(());
        }
        self.audit.branch_nodes += 1;
        let n = a[0].count_ones() + a[1].count_ones();
        if n == 0 {
            return Err(fail("reachable non-uniform node with zero children"));
        }
        if edge == 16 {
            self.mark(NODE, a[2], n);
            for (&lhs, &rhs) in
                part(self.actual[NODE], a[2], n)?
                    .iter()
                    .zip(part(self.expected[NODE], b[2], n)?)
            {
                self.brick(lhs, rhs)?;
            }
        } else {
            self.mark(NODE, a[2], n * 4);
            for child in 0..n {
                let delta = child * 4;
                let l = a[2]
                    .checked_add(delta)
                    .ok_or_else(|| fail("node pointer overflow"))?;
                self.node(l, b[2] + delta, edge / 4)?;
            }
        }
        Ok(())
    }

    fn brick(&mut self, left: u32, right: u32) -> Result<(), Error> {
        if right & INLINE_BRICK != 0 {
            if left != right {
                return Err(fail(format!("uniform Brick4 {left:#x} != {right:#x}")));
            }
            self.hash(&[left]);
            self.audit.uniform_bricks += 1;
            self.audit.occupied_voxels += 64;
            return Ok(());
        }
        if left == 0 || left & INLINE_BRICK != 0 {
            return Err(fail(format!("invalid mixed Brick4 ref {left:#x}")));
        }
        let l = part(self.actual[HEADER], left - 1, 3)?;
        let r = part(self.expected[HEADER], right - 1, 3)?;
        if l[..2] != r[..2] {
            return Err(fail(format!(
                "brick occupancy differs: header {left} {l:?} != {r:?}"
            )));
        }
        let lb = PAYLOAD + (l[2] >> PAYLOAD_SHIFT) as usize;
        let rb = PAYLOAD + (r[2] >> PAYLOAD_SHIFT) as usize;
        let la = l[2] & PAYLOAD_MASK;
        let ra = r[2] & PAYLOAD_MASK;
        let len = l[0].count_ones() + l[1].count_ones();
        if lb >= BANKS || len == 0 {
            return Err(fail(format!("invalid payload: header {left}, {l:?}")));
        }
        self.mark(HEADER, left - 1, 3);
        self.mark(lb, la, len);
        let lwords = part(self.actual[lb], la, len)?;
        let rwords = part(self.expected[rb], ra, len)?;
        if lwords != rwords {
            return Err(fail(format!(
                "brick symbols differ: header {left}, bank {lb}, word {la}"
            )));
        }
        self.hash(&[0, l[0], l[1]]);
        self.hash(lwords);
        self.audit.mixed_bricks += 1;
        self.audit.occupied_voxels += u64::from(len);
        Ok(())
    }

    pub fn mark_retired(&mut self, s: Span) {
        self.spans[s.bank].push((s.first, s.count));
    }
}

impl GpuTree {
    /// Blocking diagnostic: compare actual GPU bytes to a fresh full compile from
    /// the authoritative revision, ignoring physical CoW placement, and verify all
    /// live + retired ranges against both allocator indexes and every physical page.
    pub fn audit(&self, expected: &ModelVersion) -> Result<Audit, Error> {
        let full = Initial::build(expected, self.cap)?;
        let mut enc = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("E2 full tree audit readback"),
            });
        let readback: [Option<wgpu::Buffer>; BANKS] = std::array::from_fn(|i| {
            let size = self.host.arenas.used_prefix(i);
            if size == 0 {
                return None;
            }
            let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("E2 arena readback"),
                size,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            enc.copy_buffer_to_buffer(&self.buffers[i], 0, &buffer, 0, Some(size));
            Some(buffer)
        });
        let index = crate::gpu::submit_native(&self.queue, [enc.finish()], "E2 full tree audit")?;
        let callbacks = readback.each_ref().map(|b| b.as_ref().map(request_map));
        wait(&self.device, index)?;
        for rx in callbacks.into_iter().flatten() {
            receive_map(rx)?;
        }
        let views: Vec<_> = readback
            .iter()
            .map(|b| {
                b.as_ref()
                    .map(|b| b.slice(..).get_mapped_range())
                    .transpose()
            })
            .collect::<Result<_, _>>()
            .map_err(|e| Error::Gpu(e.to_string()))?;
        let actual = std::array::from_fn(|i| {
            views[i]
                .as_ref()
                .map_or(&[] as &[u32], |v| bytemuck::cast_slice(v))
        });
        let mut walk = Walker::compare(actual, full.words.each_ref().map(Vec::as_slice))?;
        if walk.audit.reachable_bytes != self.usage().live_bytes {
            return Err(fail(format!(
                "live byte census mismatch: GPU {:?}, allocator {:?}",
                walk.audit.reachable_bytes,
                self.usage().live_bytes
            )));
        }
        for span in self.retired_spans() {
            walk.mark_retired(span);
        }
        if let Some(bank) = self.host.arenas.verify(&mut walk.spans) {
            return Err(fail(format!(
                "allocated / retired / free range or page mismatch, bank {bank}"
            )));
        }
        let audit = walk.audit;
        drop(walk);
        drop(views);
        for b in readback.iter().flatten() {
            b.unmap();
        }
        Ok(audit)
    }
}
