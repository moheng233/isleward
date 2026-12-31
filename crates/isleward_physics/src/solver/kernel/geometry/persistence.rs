use super::{ContactData, ContactManifold};
use crate::{
    Pose,
    broad_phase::Aabb,
    geometry::{
        boundary::{Generation, Raw, Snapshot, SourceSpan, Sources, View},
        contact::{Exclusion, Feature, Housing, Response, RowKey, Site, Witness},
        convex, patch,
    },
    precision::RIGID_CONTACT_M,
    solver::kernel::math::Vector,
};
use glam::{DQuat, DVec3};
use std::sync::{Arc, Weak};

#[cfg(test)]
mod tests;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Seed {
    pub loaded: bool,
    pub normal: f64,
    pub tangent_world: DVec3,
    #[cfg(feature = "avbd")]
    pub memory: super::contact_pair::ContactMemory,
}

impl Seed {
    pub(crate) fn from_solved(data: &ContactData) -> Self {
        // 已组行但未实解的槽中可以只有热启动值；它不是下一片的载荷来源。
        if !data.impulse.is_finite() || data.impulse <= 0. {
            return Self::default();
        }
        Self {
            loaded: true,
            normal: data.warmstart_impulse,
            tangent_world: DVec3::from_array(data.warmstart_tangent_world.to_array()),
            #[cfg(feature = "avbd")]
            memory: data.memory,
        }
    }

    pub(crate) fn contact_data(self) -> ContactData {
        ContactData {
            warmstart_impulse: self.normal,
            warmstart_tangent_world: Vector::from_array(self.tangent_world.to_array()),
            #[cfg(feature = "avbd")]
            memory: self.memory,
            ..ContactData::default()
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct SolvedSite {
    pub key: RowKey,
    pub seed: Seed,
}

#[derive(Clone)]
struct Origin {
    sources: Weak<Sources>,
    motion: Generation,
    centered: Option<Box<(DVec3, SourceSpan)>>,
}

#[derive(Clone)]
pub(super) struct Publication([Option<Origin>; 2]);

fn sources(view: View<'_>) -> Option<&Arc<Sources>> {
    match view {
        View::One(_) => None,
        View::Tree(tree) => tree.sources.as_ref(),
    }
}

impl Publication {
    pub(super) fn record(sides: [View<'_>; 2]) -> Option<Box<Self>> {
        if sides.iter().all(|&v| sources(v).is_none()) {
            return None;
        }
        let plain = sides.iter().all(|v| match v {
            View::One(c) => c.hull.is_none(),
            View::Tree(t) => t.len() == 1 && t.raw(Raw(0)).hull.is_none(),
        });
        Some(Box::new(Self(sides.map(|side| {
            let View::Tree(tree) = side else { return None };
            let snapshot = tree.snapshot()?;
            let centered = plain.then(|| {
                let leaf = tree.raw(Raw(0));
                let span = tree.source_span(Raw(0)).expect("single sourced leaf");
                Box::new(((leaf.min + leaf.max) * 0.5, span))
            });
            Some(Origin {
                sources: Arc::downgrade(tree.sources.as_ref()?),
                motion: snapshot.motion,
                centered,
            })
        }))))
    }

    pub(super) fn matches(&self, side: usize, view: View<'_>) -> bool {
        match (&self.0[side], sources(view)) {
            (Some(origin), Some(now)) => origin.sources.as_ptr() == Arc::as_ptr(now),
            (None, None) => true,
            _ => false,
        }
    }

    pub(super) fn current(&self, sides: [View<'_>; 2]) -> bool {
        self.matches(0, sides[0]) && self.matches(1, sides[1])
    }

    // 休眠期可跳过多次重排。只恢复当前可见的来源，绝不把这条路径当作承载证明。
    pub(super) fn remap(
        &self,
        sides: [View<'_>; 2],
        mask: Option<&Exclusion>,
        mut key: RowKey,
    ) -> Option<RowKey> {
        for (i, side) in sides.into_iter().enumerate() {
            if self.matches(i, side) {
                continue;
            }
            let View::Tree(tree) = side else { return None };
            if tree.snapshot()?.motion != self.0[i].as_ref()?.motion {
                return None;
            }
            if let Some(mask) = mask
                && mask.parent == i
                && !matches!(mask.housing, Housing::Source(h) if tree.raw_for(h).is_some())
            {
                return None;
            }
            let source = key.site.source[i]?;
            let raw = tree.raw_for(source)?;
            let p = key.site.point.local[i];
            if tree.source_span(raw)?.key_at(p) != source
                || !patch::visible(&side, raw, p, key.normals[i])
            {
                return None;
            }
            key.site.raw[i] = raw;
            key.site.point.feature[i] = Some(convex::feature(tree.raw(raw), p)?);
        }
        Some(key)
    }

    pub(super) fn prior_plain(
        &self,
        sides: [View<'_>; 2],
        m: &ContactManifold,
        point: usize,
    ) -> Option<RowKey> {
        let p = &m.points[point];
        let mut local = [p.local_p1, p.local_p2].map(|v| DVec3::from_array(v.to_array()));
        let mut source = [None; 2];
        let mut feature = [None; 2];
        for i in 0..2 {
            if let Some(origin) = &self.0[i] {
                let &(center, span) = origin.centered.as_deref()?;
                local[i] += center;
                source[i] = Some(span.key_at(local[i]));
            } else {
                let leaf = sides[i].raw(Raw(0));
                local[i] += (leaf.min + leaf.max) * 0.5;
            }
            if self.matches(i, sides[i]) {
                feature[i] = convex::feature(sides[i].raw(Raw(0)), local[i]);
            }
        }
        let normals = [m.local_n1, m.local_n2].map(|n| DVec3::from_array(n.to_array()));
        Some(RowKey {
            site: Site {
                point: Witness {
                    local,
                    n_a: normals[0],
                    gap: p.dist,
                    feature,
                },
                raw: [Raw(0); 2],
                source,
            },
            normals,
            response: Response(0),
        })
    }
}

pub(super) fn plain_key(sides: [View<'_>; 2], m: &ContactManifold, point: usize) -> RowKey {
    let p = &m.points[point];
    centered_key(
        sides,
        [p.local_p1, p.local_p2],
        [m.local_n1, m.local_n2],
        p.dist,
    )
}

pub(super) fn centered_key(
    sides: [View<'_>; 2],
    centered: [Vector; 2],
    normals: [Vector; 2],
    gap: f64,
) -> RowKey {
    let leaves = sides.map(|side| side.raw(Raw(0)));
    let local = std::array::from_fn(|i| {
        (leaves[i].min + leaves[i].max) * 0.5 + DVec3::from_array(centered[i].to_array())
    });
    let normals = normals.map(|n| DVec3::from_array(n.to_array()));
    RowKey {
        site: Site {
            point: Witness {
                local,
                n_a: normals[0],
                gap,
                feature: std::array::from_fn(|i| convex::feature(leaves[i], local[i])),
            },
            raw: [Raw(0); 2],
            source: std::array::from_fn(|i| {
                sides[i].source_span(Raw(0)).map(|s| s.key_at(local[i]))
            }),
        },
        normals,
        response: Response(0),
    }
}

impl SolvedSite {
    pub(crate) fn flipped(mut self) -> Self {
        self.key.normals.swap(0, 1);
        let site = &mut self.key.site;
        site.point.n_a = self.key.normals[0];
        site.point.local.swap(0, 1);
        site.point.feature.swap(0, 1);
        site.raw.swap(0, 1);
        site.source.swap(0, 1);
        self.seed.tangent_world = -self.seed.tangent_world;
        #[cfg(feature = "avbd")]
        if let Some(anchors) = &mut self.seed.memory.anchors {
            anchors.swap(0, 1);
        }
        self
    }

    pub(crate) fn rebind(
        mut self,
        side: usize,
        old: Snapshot<'_>,
        new: Snapshot<'_>,
    ) -> Option<Self> {
        if old.motion != new.motion {
            return None;
        }
        let site = &mut self.key.site;
        let local = site.point.local[side];
        let source = site.source[side]?;
        if !old.tree.same(new.tree) {
            let change = new.change?;
            if change.base != old.revision || change.next != new.revision {
                return None;
            }
            // 编译跨度变化不等于锚点受损；撤撑与新增遮挡才会切断该处历史。
            let point = Aabb {
                min: local,
                max: local,
            }
            .expanded(RIGID_CONTACT_M);
            if change
                .old
                .iter()
                .chain(change.new)
                .any(|b| b.intersects(point))
            {
                return None;
            }
        }
        let raw = site.raw[side];
        if old.tree.source_span(raw)?.key_at(local) != source {
            return None;
        }
        let feature = convex::feature(old.tree.raw(raw), local)?;
        if site.point.feature[side].is_some_and(|f| f != feature) {
            return None;
        }
        let current = new.tree.raw_for(source)?;
        let span = new.tree.source_span(current)?;
        if span.key_at(local) != source {
            return None;
        }
        site.raw[side] = current;
        site.point.feature[side] = Some(convex::feature(new.tree.raw(current), local)?);
        Some(self)
    }

    pub(crate) fn projected(self, b_in_a: Pose) -> Projected {
        let [a, b] = self.key.site.point.local;
        Projected {
            solved: self,
            rotation: b_in_a.rotation,
            offset: b_in_a.point(b) - a,
        }
    }
}

pub(crate) struct Projected {
    solved: SolvedSite,
    rotation: DQuat,
    offset: DVec3,
}

const MIN_NORMAL_DOT: f64 = 0.98;

fn valid(key: &RowKey) -> bool {
    let p = &key.site.point;
    p.gap.is_finite()
        && p.gap <= RIGID_CONTACT_M
        && p.local.iter().all(|x| x.is_finite())
        && key.normals.iter().all(|n| n.is_normalized())
        && p.n_a.abs_diff_eq(key.normals[0], RIGID_CONTACT_M)
}

#[derive(Clone, Copy)]
struct Score {
    exact: u8,
    residual: f64,
}

impl Projected {
    fn score(&self, new: &RowKey) -> Option<Score> {
        let old = &self.solved.key;
        if old.response != new.response
            || old.normals[0].dot(new.normals[0]) < MIN_NORMAL_DOT
            || old.normals[1].dot(new.normals[1]) < MIN_NORMAL_DOT
        {
            return None;
        }

        let [a, b] = old.site.point.local;
        let [x, y] = new.site.point.local;
        let da = x - a;
        let db = self.rotation * (y - b);
        let n = new.normals[0];
        let gap = new.site.point.gap;
        let separation = self.offset + db - da;
        if !separation.abs_diff_eq(n * gap, RIGID_CONTACT_M)
            || !(self.rotation * new.normals[1]).abs_diff_eq(-n, RIGID_CONTACT_M)
            || self.offset.dot(n) > RIGID_CONTACT_M
        {
            return None;
        }

        // 两锚位移之差是本片相对运动。允许固定一端或两条棱分担滑移，
        // 但不接受两锚一起跳到另一支点，法向预测距离也不限制切向滑速。
        let da2 = da.length_squared();
        let db2 = db.length_squared();
        let common = da.dot(db);
        if common > 0. && common * common > RIGID_CONTACT_M * RIGID_CONTACT_M * (da2 + db2) {
            return None;
        }

        let mut exact = 0;
        for (i, shift) in [da, db].into_iter().enumerate() {
            let same = match (old.site.source[i], new.site.source[i]) {
                (Some(before), Some(after)) => before == after,
                (None, None) => old.site.raw[i] == new.site.raw[i],
                _ => return None,
            };
            let moved = shift.length_squared() > RIGID_CONTACT_M * RIGID_CONTACT_M;
            if !same && !moved {
                return None;
            }
            if same
                && let Some(feature) = old.site.point.feature[i]
                && new.site.point.feature[i] == Some(feature)
            {
                if moved && matches!(feature, Feature::Vertex(_)) {
                    return None;
                }
                exact += 1;
            }
        }
        Some(Score {
            exact,
            residual: (da2 + db2).sqrt(),
        })
    }
}

#[derive(Clone, Copy)]
struct Choice {
    best: Score,
    second: f64,
}

impl Choice {
    const EMPTY: Self = Self {
        best: Score {
            exact: 0,
            residual: f64::INFINITY,
        },
        second: f64::INFINITY,
    };

    fn prefer(&mut self, score: Score) -> bool {
        if score.exact < self.best.exact {
            return false;
        }
        if score.exact > self.best.exact {
            self.second = f64::INFINITY;
        } else if score.residual < self.best.residual {
            self.second = self.best.residual;
        } else {
            self.second = self.second.min(score.residual);
            return false;
        }
        self.best = score;
        true
    }

    fn unique(&self) -> bool {
        self.second - self.best.residual > RIGID_CONTACT_M
    }
}

pub(crate) fn transfer(
    previous: impl IntoIterator<Item = Projected>,
    next: &[RowKey],
    permits: impl Fn(&RowKey, &RowKey) -> bool,
    out: &mut [Seed],
) {
    assert_eq!(out.len(), next.len());
    out.fill(Seed::default());
    let previous = previous.into_iter();
    if next.is_empty() || previous.size_hint().1 == Some(0) {
        return;
    }
    let mut inline = [Choice::EMPTY; 8];
    let mut overflow;
    let claims = if let Some(small) = inline.get_mut(..next.len()) {
        small
    } else {
        overflow = vec![Choice::EMPTY; next.len()];
        &mut overflow[..]
    };

    for old in previous {
        let SolvedSite { key, seed } = &old.solved;
        if !valid(key) || !old.offset.is_finite() {
            continue;
        }
        let mut choice = Choice::EMPTY;
        let mut winner = None;
        for (i, new) in next.iter().enumerate() {
            let Some(score) = old.score(new) else {
                continue;
            };
            if !valid(new) || !permits(key, new) {
                continue;
            }
            let claimed = claims[i].prefer(score);
            if claimed {
                // 新行改选了旧行，即使该旧行更偏好别处也不能留下先到的种子。
                out[i] = Seed::default();
            }
            if choice.prefer(score) {
                winner = claimed.then_some(i);
            }
        }
        if let Some(i) = winner
            && choice.unique()
            && seed.normal.is_finite()
            && seed.normal >= 0.
            && seed.tangent_world.is_finite()
        {
            out[i] = *seed;
        }
    }

    for (seed, claim) in out.iter_mut().zip(claims) {
        if !claim.unique() {
            *seed = Seed::default();
        }
    }
}
