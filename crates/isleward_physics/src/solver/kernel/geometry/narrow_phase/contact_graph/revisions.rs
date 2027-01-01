use super::super::surface::body_pose;
use super::{
    ColliderGraphIndex, ColliderHandle, ColliderSet, ContactEdges, ContactPair, InteractionGraph,
    RigidBodyHandle,
};
use crate::solver::kernel::{
    dynamics::RigidBodySet,
    geometry::{Collider, ColliderChanges},
};
use crate::{broad_phase::LocalTree, geometry::contact::BoundGeometry};
use glam::{DQuat, DVec3};
use std::sync::{Arc, Weak};

#[cfg(test)]
mod tests;

#[derive(Clone, Default)]
enum Geometry {
    #[default]
    Unbound,
    One(Weak<[crate::Collider]>),
    Tree(Weak<LocalTree>),
}

impl Geometry {
    fn refresh(&mut self, next: Option<&BoundGeometry>) -> bool {
        match (&*self, next) {
            (Self::One(old), Some(BoundGeometry::One(raw)))
                if std::ptr::eq(old.as_ptr(), Arc::as_ptr(raw)) =>
            {
                return false;
            }
            (Self::Tree(old), Some(BoundGeometry::Tree(tree)))
                if old.as_ptr() == Arc::as_ptr(tree) =>
            {
                return false;
            }
            (_, Some(BoundGeometry::One(raw))) => *self = Self::One(Arc::downgrade(raw)),
            (_, Some(BoundGeometry::Tree(tree))) => *self = Self::Tree(Arc::downgrade(tree)),
            (_, None) => *self = Self::Unbound,
        }
        true
    }
}

#[derive(Clone, Default)]
struct Node {
    sampled: u32,
    geometry_changed: u32,
    moved: u32,
    prior_move: u32,
    parent: RigidBodyHandle,
    geometry: Geometry,
    rotation: DQuat,
    translation: DVec3,
    before: DVec3,
}

fn bits(v: DVec3) -> [u64; 3] {
    v.to_array().map(f64::to_bits)
}

impl Node {
    fn sample(&mut self, now: u32, collider: &Collider, bodies: &RigidBodySet) {
        self.sampled = now;
        let parent = collider.parent().unwrap_or_else(RigidBodyHandle::invalid);
        if self.geometry.refresh(collider.geometry.as_ref())
            || self.parent != parent
            || collider
                .changes
                .intersects(ColliderChanges::PARENT | ColliderChanges::SHAPE)
        {
            self.parent = parent;
            self.geometry_changed = now;
        }
        let Some(body) = bodies.get(parent) else {
            return;
        };
        let pose = body_pose(body);
        if pose.rotation.to_array().map(f64::to_bits) != self.rotation.to_array().map(f64::to_bits)
        {
            self.prior_move = now;
        } else if bits(pose.translation) == bits(self.translation) {
            return;
        } else {
            self.prior_move = self.moved;
        }
        self.before = self.translation;
        self.translation = pose.translation;
        self.rotation = pose.rotation;
        self.moved = now;
    }

    fn unchanged_since(a: &Self, b: &Self, since: u32) -> bool {
        if since == 0 || a.geometry_changed > since || b.geometry_changed > since {
            return false;
        }
        if a.moved <= since && b.moved <= since {
            return true;
        }
        // 仅保留前一次平移。休眠边跨过更多移动或任一转动就必须重验。
        a.moved == b.moved
            && a.prior_move <= since
            && b.prior_move <= since
            && bits(b.before - a.before) == bits(b.translation - a.translation)
    }
}

const MOTION_REQUIRED: u32 = 1 << 31;

#[derive(Clone, Default)]
pub(super) struct Revisions {
    batch: u32,
    nodes: Vec<Node>,
    verified: Vec<u32>,
}

impl Revisions {
    pub(super) fn insert(&mut self, nodes: usize) {
        self.nodes.resize_with(nodes, Node::default);
        self.verified.push(0);
    }

    pub(super) fn remove(&mut self, edge: usize) {
        self.verified.swap_remove(edge);
    }

    pub(super) fn release(&mut self, node: ColliderGraphIndex) {
        if InteractionGraph::<ColliderHandle, ()>::is_graph_index_valid(node) {
            self.nodes[node.index()] = Node::default();
        }
    }

    pub(super) fn check_lengths(&self, nodes: usize, edges: usize) {
        debug_assert_eq!(self.nodes.len(), nodes);
        debug_assert_eq!(self.verified.len(), edges);
    }

    fn advance(&mut self) {
        if self.batch == MOTION_REQUIRED - 1 {
            self.nodes.fill_with(Node::default);
            self.verified.fill(0);
            self.batch = 0;
        }
        self.batch += 1;
    }
}

pub(in super::super) struct Batch<'a> {
    nodes: &'a [Node],
    links: &'a InteractionGraph<ColliderHandle, ()>,
    now: u32,
}

impl Batch<'_> {
    pub(in super::super) fn check<'a>(&self, edge: usize, stamp: &'a mut u32) -> Check<'a> {
        let entry = std::mem::take(stamp);
        let last = entry & !MOTION_REQUIRED;
        let unchanged = last != 0 && {
            let link = &self.links.graph.edges[edge];
            let a = &self.nodes[link.source().index()];
            let b = &self.nodes[link.target().index()];
            debug_assert_eq!([a.sampled, b.sampled], [self.now; 2]);
            Node::unchanged_since(a, b, last)
        };
        Check {
            stamp,
            now: self.now,
            previous: unchanged.then_some(entry & MOTION_REQUIRED != 0),
        }
    }
}

pub(in super::super) struct Check<'a> {
    stamp: &'a mut u32,
    now: u32,
    pub(in super::super) previous: Option<bool>,
}

impl Check<'_> {
    pub(in super::super) fn record(self, requires_motion: bool) {
        *self.stamp = self.now | if requires_motion { MOTION_REQUIRED } else { 0 };
    }
}

impl ContactEdges {
    pub(in super::super) fn begin_batch(
        &mut self,
        candidates: &[u32],
        colliders: &ColliderSet,
        bodies: &RigidBodySet,
    ) -> (&mut [ContactPair], &mut [u16], &mut [u32], Batch<'_>) {
        let revisions = &mut self.revisions;
        revisions.advance();
        let now = revisions.batch;
        let graph = &self.links.graph;
        for &edge in candidates {
            let link = &graph.edges[edge as usize];
            for index in [link.source(), link.target()] {
                let node = &mut revisions.nodes[index.index()];
                if node.sampled != now {
                    node.sample(now, &colliders[graph[index]], bodies);
                }
            }
        }
        let batch = Batch {
            nodes: &revisions.nodes,
            links: &self.links,
            now,
        };
        (
            &mut self.pairs,
            &mut self.hints,
            &mut revisions.verified,
            batch,
        )
    }
}
