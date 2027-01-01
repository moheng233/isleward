use super::*;

#[test]
fn recycling_scratch_is_lazy_reused_and_dropped_on_retirement() {
    use crate::solver::kernel::{Pose, geometry::ContactRecycleState};

    let mut graph = ContactGraph::new();
    let mut a = ColliderGraphIndices::invalid();
    let mut b = ColliderGraphIndices::invalid();
    let left = ColliderHandle::from_raw_parts(0, 0);
    let right = ColliderHandle::from_raw_parts(1, 0);
    graph.insert(&mut a, &mut b, left, right);
    let contacts = &mut graph.edges.pairs[0].contacts;
    assert!(contacts.recycle_state.is_none());
    let pose = Pose::IDENTITY;
    let mut state = ContactRecycleState {
        pos12: pose,
        rot1: pose.rotation,
        rot2: pose.rotation,
        max_extent: 1.,
        max_drift: 0.01,
    };
    contacts.remember_configuration(state);
    let address = core::ptr::from_ref(contacts.recycle_state.as_deref().unwrap());
    state.max_drift = 0.02;
    contacts.remember_configuration(state);
    let current = contacts.recycle_state.as_deref().unwrap();
    assert_eq!(address, core::ptr::from_ref(current));
    assert_eq!(current.max_drift, state.max_drift);

    let edge = graph.edges.links.incident(b.contact_graph_index).unwrap();
    let old = graph.remove(edge, None);
    graph.retire(old);
    assert!(graph.retired[0].contacts.recycle_state.is_none());
    graph.release_node(b.contact_graph_index);
    b = ColliderGraphIndices::invalid();
    graph.insert(&mut a, &mut b, left, ColliderHandle::from_raw_parts(1, 1));
    assert!(graph.edges.pairs[0].contacts.recycle_state.is_none());
}

#[test]
fn column_identity_survives_independent_edge_and_subscription_swaps() {
    let mut graph = ContactGraph::new();
    let hub = ColliderHandle::from_raw_parts(0, 0);
    let mut root = ColliderGraphIndices::invalid();
    let mut leaves = [ColliderGraphIndices::invalid(); 17];
    for generation in 1..=3 {
        for (i, leaf) in leaves.iter_mut().enumerate() {
            let h = ColliderHandle::from_raw_parts(i as u32 + 1, generation);
            graph.insert(&mut root, leaf, hub, h);
            graph.insert(leaf, &mut root, h, hub);
            assert_eq!(graph.edges.pairs.len(), i + 1);
            assert_eq!(graph.edges.hints[i], 0);
            assert_eq!(graph.forces.position(i), u32::MAX);
            graph.edges.hints[i] = i as u16 + 1;
        }
        for i in (1..leaves.len()).step_by(2).rev() {
            graph.forces.positions[i] = graph.forces.subscriptions.len() as u32;
            graph.forces.subscriptions.push(i as u32);
        }
        for step in 0..leaves.len() {
            let i = step * 7 % leaves.len();
            let leaf = core::mem::replace(&mut leaves[i], ColliderGraphIndices::invalid());
            let edge = graph
                .edges
                .links
                .incident(leaf.contact_graph_index)
                .unwrap();
            let old = graph.remove(edge, None);
            assert_eq!(old.collider2.into_raw_parts(), (i as u32 + 1, generation));
            graph.release_node(leaf.contact_graph_index);
            graph.retire(old);
            let remaining = leaves.len() - step - 1;
            assert_eq!(graph.edges.pairs.len(), remaining);
            assert_eq!(
                graph.edges.neighbors(root.contact_graph_index).count(),
                remaining
            );
            let mut subscribed = 0;
            for (edge, pair) in graph.edges.neighbors(root.contact_graph_index) {
                let (slot, current) = pair.collider2.into_raw_parts();
                assert_eq!(current, generation);
                assert_eq!(graph.edges.hints[edge as usize], slot as u16);
                let node = leaves[slot as usize - 1].contact_graph_index;
                let reverse = graph
                    .edges
                    .links
                    .collider_edge(node, root.contact_graph_index)
                    .unwrap();
                assert_eq!(reverse.index(), edge as usize);
                let pos = graph.forces.position(edge as usize);
                if slot % 2 == 0 {
                    assert_eq!(graph.forces.subscriptions()[pos as usize], edge);
                    subscribed += 1;
                } else {
                    assert_eq!(pos, u32::MAX);
                }
            }
            assert_eq!(graph.forces.subscriptions().len(), subscribed);
        }
    }
}
