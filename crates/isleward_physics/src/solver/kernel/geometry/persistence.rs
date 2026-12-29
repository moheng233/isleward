use super::ContactManifold;
use crate::{
    geometry::{
        boundary::{Generation, Raw, SourceSpan, Sources, View},
        contact::{Exclusion, Housing, Response, RowKey, Site, Witness},
        convex, patch,
    },
    solver::kernel::math::Vector,
};
use glam::DVec3;
use std::sync::{Arc, Weak};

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
