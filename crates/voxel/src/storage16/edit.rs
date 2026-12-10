use std::collections::{BTreeMap, btree_map::Entry};
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Instant;

use super::directory::{self, Patch, Path};
use super::leaf::{Body, BrickView, FAN, Flat, Leaf, View, index4};
use super::{ChunkDelta16, Diff16, EditMetrics16, Publish16, Snapshot16};
use crate::{Aabb, I3, Symbol};

/// 已展开就不再丢弃/重建工作体，包括 `set → 整块 fill → set`。
enum Working {
    Flat(Flat),
    Body(Arc<Body>),
}

impl Working {
    fn view(&self) -> View<'_> {
        match self {
            Self::Flat(f) => View::Flat(*f),
            Self::Body(d) => View::Dense(d),
        }
    }

    fn body(&mut self, metrics: &mut EditMetrics16) -> &mut Body {
        if let Self::Flat(f) = self {
            *self = Self::Body(View::Flat(*f).expand(metrics));
        }
        let Self::Body(arc) = self else {
            unreachable!()
        };
        Arc::get_mut(arc).expect("私有工作体直到封存都不共享")
    }
}

struct Draft {
    value: Working,
    candidates: u64,
}

/// 单实体私有覆盖层；丢弃对象即撤销。所有读取优先看本事务已写入的块。
pub struct Edit16 {
    base: Snapshot16,
    transaction_id: u64,
    work: BTreeMap<[i32; 3], Draft>,
    metrics: EditMetrics16,
}

impl Edit16 {
    pub(super) fn new(base: Snapshot16, transaction_id: u64) -> Self {
        Self {
            base,
            transaction_id,
            work: BTreeMap::new(),
            metrics: EditMetrics16::default(),
        }
    }

    #[inline]
    pub fn get(&self, p: I3) -> Symbol {
        let chunk: I3 = p >> 4;
        let view = self
            .work
            .get(&chunk.to_array())
            .map_or_else(|| self.base.view(chunk), |d| d.value.view());
        view.get(index4(p >> 2), index4(p))
    }

    pub fn set(&mut self, p: I3, sym: Symbol) {
        let chunk: I3 = p >> 4;
        let (b, i) = (index4(p >> 2), index4(p));
        let d = match self.work.entry(chunk.to_array()) {
            Entry::Occupied(e) => {
                let d = e.into_mut();
                if d.value.view().get(b, i) == sym {
                    return;
                }
                d
            }
            Entry::Vacant(e) => {
                let old = self.base.view(chunk);
                if old.get(b, i) == sym {
                    return;
                }
                e.insert(Draft {
                    value: Working::Body(old.expand(&mut self.metrics)),
                    candidates: 0,
                })
            }
        };
        d.value.body(&mut self.metrics)[b][i] = sym.0;
        d.candidates |= 1 << b;
    }

    /// 含两端；空盒无操作。整块空气或同一完整方块无需展开；
    /// 同一斜面填满仍封存为混合叶，不借用均质槽作为旁门。
    pub fn fill(&mut self, bounds: Aabb, sym: Symbol) {
        if bounds.is_empty() {
            return;
        }
        if bounds.min == bounds.max {
            return self.set(bounds.min, sym);
        }
        if sym.is_air() && self.work.is_empty() && self.base.roots.is_none() {
            return;
        }
        let lo: I3 = bounds.min >> 4;
        let hi: I3 = bounds.max >> 4;
        for z in lo.z..=hi.z {
            for y in lo.y..=hi.y {
                for x in lo.x..=hi.x {
                    let c = I3::new(x, y, z);
                    let origin = c * 16;
                    // 先夹到本块再减原点；整个 i32 域（含两端）均无溢出。
                    let min = bounds.min.max(origin) - origin;
                    let max = bounds.max.min(origin + I3::splat(15)) - origin;
                    if min == I3::ZERO
                        && max == I3::splat(15)
                        && let Some(f) = Flat::of(sym)
                    {
                        self.fill_whole(c, f);
                    } else {
                        self.fill_partial(c, Area { min, max }, sym);
                    }
                }
            }
        }
    }

    fn fill_whole(&mut self, c: I3, target: Flat) {
        match self.work.entry(c.to_array()) {
            Entry::Vacant(e) => {
                if matches!(self.base.view(c), View::Flat(f) if f == target) {
                    return;
                }
                e.insert(Draft {
                    value: Working::Flat(target),
                    candidates: u64::MAX,
                });
            }
            Entry::Occupied(mut e) => {
                let d = e.get_mut();
                match &mut d.value {
                    Working::Flat(f) if *f == target => return,
                    Working::Flat(f) => *f = target,
                    Working::Body(arc) => Arc::get_mut(arc).unwrap().fill([target.symbol().0; FAN]),
                }
                d.candidates = u64::MAX;
            }
        }
    }

    fn fill_partial(&mut self, c: I3, area: Area, sym: Symbol) {
        let (d, mask) = match self.work.entry(c.to_array()) {
            Entry::Vacant(e) => {
                let old = self.base.view(c);
                let mask = area.differences(old, sym.0);
                if mask == 0 {
                    return;
                }
                (
                    e.insert(Draft {
                        value: Working::Body(old.expand(&mut self.metrics)),
                        candidates: 0,
                    }),
                    mask,
                )
            }
            Entry::Occupied(e) => {
                let d = e.into_mut();
                let mask = area.differences(d.value.view(), sym.0);
                if mask == 0 {
                    return;
                }
                (d, mask)
            }
        };
        let body = d.value.body(&mut self.metrics);
        area.rows(|b, lo, hi| {
            if mask & (1 << b) != 0 {
                body[b][lo..=hi].fill(sym.0);
            }
        });
        d.candidates |= mask;
    }

    /// 一次产生目标快照与相对 `base` 的净增量；无内容变化时连根表都不复制。
    pub fn publish(self) -> Publish16 {
        let Self {
            base,
            transaction_id,
            work,
            mut metrics,
        } = self;
        let mut chunks = Vec::new();
        let mut patches = Vec::new();
        if !work.is_empty() {
            let start = Instant::now();
            for (key, d) in work {
                let chunk = I3::from_array(key);
                metrics.compared_bricks += d.candidates.count_ones() as usize;
                let mask = base.view(chunk).net(d.value.view(), d.candidates);
                if mask == 0 {
                    continue;
                }
                let leaf = match d.value {
                    Working::Flat(f) => Leaf::Flat(f),
                    Working::Body(body) => Leaf::seal(base.layout, body),
                };
                metrics.sealed_chunks += 1;
                metrics.sealed_payload_bytes += leaf.view().payload_bytes();
                if let Leaf::Sparse(s) = &leaf {
                    metrics.packed_bytes += size_of_val(&*s.data);
                }
                chunks.push(ChunkDelta16 {
                    chunk,
                    dirty_brick_mask: mask,
                });
                patches.push(Patch {
                    path: Path::new(chunk),
                    leaf,
                });
            }
            metrics.seal_time = start.elapsed();
        }
        let base_revision = base.revision;
        let entity = base.entity;
        let mut snapshot = base;
        if !patches.is_empty() {
            let start = Instant::now();
            snapshot.roots = directory::rebuild(
                snapshot.roots.as_deref().unwrap_or_default(),
                patches,
                &mut metrics,
            );
            metrics.directory_time = start.elapsed();
            let prev = snapshot
                .clock
                .try_update(Ordering::Relaxed, Ordering::Relaxed, |r| r.checked_add(1))
                .expect("实体 revision 已耗尽");
            snapshot.revision = prev + 1;
        }
        let diff = Diff16 {
            entity,
            transaction_id,
            base_revision,
            target_revision: snapshot.revision,
            chunks,
        };
        Publish16 {
            snapshot,
            diff,
            metrics,
        }
    }
}

#[derive(Clone, Copy)]
struct Area {
    min: I3,
    max: I3,
}

impl Area {
    /// 与盒相交的每个砖内连续 X 段；块内 0–15，砖内 0–63。
    fn rows(self, mut f: impl FnMut(usize, usize, usize)) {
        for z in self.min.z..=self.max.z {
            for y in self.min.y..=self.max.y {
                for xbrick in (self.min.x >> 2)..=(self.max.x >> 2) {
                    let x = xbrick * 4;
                    let b = index4(I3::new(xbrick, y >> 2, z >> 2));
                    let row = index4(I3::new(0, y, z));
                    let lo = (self.min.x.max(x) - x) as usize;
                    let hi = (self.max.x.min(x + 3) - x) as usize;
                    f(b, row + lo, row + hi);
                }
            }
        }
    }

    fn differences(self, view: View<'_>, value: u16) -> u64 {
        if matches!(view, View::Flat(f) if f.symbol().0 == value) {
            return 0;
        }
        let mut mask = 0u64;
        self.rows(|b, lo, hi| {
            let bit = 1 << b;
            if mask & bit != 0 {
                return;
            }
            let differs = match view.brick(b) {
                BrickView::Constant(v) => v != value,
                BrickView::Data(d) => d[lo..=hi].iter().any(|&v| v != value),
            };
            if differs {
                mask |= bit;
            }
        });
        mask
    }
}
