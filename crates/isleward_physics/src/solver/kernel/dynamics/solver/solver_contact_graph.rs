// Adapted by Isleward from Rapier b0f27467, src/dynamics/solver/solver_contact_graph.rs (Apache-2.0, see LICENSE-RAPIER).
pub(crate) const NUM_SOLVER_COLORS: usize = 129;

const NUM_BUCKETS: usize = NUM_SOLVER_COLORS;

const _: () = assert!(NUM_BUCKETS < 1 << (32 - GraphPos::BUCKET_SHIFT));

#[inline]
pub(crate) fn bucket_id(color: u8) -> u16 {
    color as u16
}

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub(crate) struct ContactRef {
    pub edge: u32,
    pub manifold: u32,
}

impl ContactRef {
    pub(crate) const PADDING: ContactRef = ContactRef {
        edge: u32::MAX,
        manifold: u32::MAX,
    };

    #[inline]
    pub(crate) fn is_padding(self) -> bool {
        self.edge == u32::MAX
    }
}

impl Default for ContactRef {
    fn default() -> Self {
        Self::PADDING
    }
}

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub(crate) struct GraphPos(u32);

impl GraphPos {
    pub(crate) const NONE: GraphPos = GraphPos(u32::MAX);
    const BUCKET_SHIFT: u32 = 22;
    const LOCAL_MASK: u32 = (1 << Self::BUCKET_SHIFT) - 1;

    #[inline]
    pub(crate) fn new(bucket: u16, local: u32) -> Self {
        debug_assert!(local < (1 << Self::BUCKET_SHIFT));
        debug_assert!((bucket as u32) < (1 << (32 - Self::BUCKET_SHIFT)));
        let pos = GraphPos(((bucket as u32) << Self::BUCKET_SHIFT) | local);
        debug_assert!(pos.is_some());
        pos
    }

    #[inline]
    pub(crate) fn is_some(self) -> bool {
        self.0 != u32::MAX
    }

    #[inline]
    pub(crate) fn bucket(self) -> u16 {
        (self.0 >> Self::BUCKET_SHIFT) as u16
    }

    #[inline]
    pub(crate) fn local(self) -> u32 {
        self.0 & Self::LOCAL_MASK
    }
}

impl Default for GraphPos {
    fn default() -> Self {
        GraphPos::NONE
    }
}

#[derive(Clone, Default)]
pub(crate) struct SolverContactGraph {
    buckets: Vec<Vec<ContactRef>>,
}

impl SolverContactGraph {
    pub(crate) fn new() -> Self {
        Self {
            buckets: std::vec![Vec::new(); NUM_BUCKETS],
        }
    }

    pub(crate) fn refill(&mut self, ordered: &[(GraphPos, ContactRef)]) {
        for bucket in &mut self.buckets {
            bucket.clear();
        }
        for &(pos, id) in ordered {
            let bucket = pos.bucket() as usize;
            if bucket >= self.buckets.len() {
                self.buckets.resize_with(bucket + 1, Vec::new);
            }
            self.buckets[bucket].push(id);
        }
    }

    #[inline]
    pub(crate) fn insert(&mut self, color: u8, contact: ContactRef) -> GraphPos {
        let bucket = bucket_id(color);
        let arr = &mut self.buckets[bucket as usize];
        let local = arr.len() as u32;
        arr.push(contact);
        GraphPos::new(bucket, local)
    }

    pub(crate) fn resize_for_bulk_rebuild(&mut self, lens: &[u32]) -> Vec<*mut ContactRef> {
        if self.buckets.is_empty() {
            self.buckets.resize_with(NUM_BUCKETS, Vec::new);
        }
        debug_assert_eq!(lens.len(), self.buckets.len());
        self.buckets
            .iter_mut()
            .zip(lens.iter())
            .map(|(b, len)| {
                b.clear();
                b.resize(*len as usize, ContactRef::PADDING);
                b.as_mut_ptr()
            })
            .collect()
    }

    #[inline]
    pub(crate) fn rewrite_edge(&mut self, pos: GraphPos, new_edge: u32) {
        debug_assert!(pos.is_some());
        self.buckets[pos.bucket() as usize][pos.local() as usize].edge = new_edge;
    }

    #[inline]
    pub(crate) fn remove(&mut self, pos: GraphPos) -> Option<ContactRef> {
        debug_assert!(pos.is_some());
        let arr = &mut self.buckets[pos.bucket() as usize];
        let local = pos.local() as usize;
        let last = arr.len() - 1;
        arr.swap_remove(local);
        if local != last {
            // The previously-last entry now lives at `local`; its owner's
            // back-ref must be fixed to `pos`.
            Some(arr[local])
        } else {
            None
        }
    }

    // Sizes the staged solver's worker-count clamp; the single-threaded path
    // doesn't need totals.

    pub(crate) fn len(&self) -> usize {
        self.buckets.iter().map(|b| b.len()).sum()
    }

    pub(crate) fn buckets(&self) -> impl Iterator<Item = (u8, &[ContactRef])> {
        self.buckets.iter().enumerate().filter_map(|(id, arr)| {
            if arr.is_empty() {
                None
            } else {
                Some((id as u8, arr.as_slice()))
            }
        })
    }
}
