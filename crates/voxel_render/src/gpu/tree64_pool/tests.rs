use glam::IVec3;
use voxel::{Symbol, VoxelModel};

use super::{BANKS, Error, NODE, PoolConfig, arena::Arenas, audit::Walker, image::Initial};

const SMALL: PoolConfig = PoolConfig {
    node: 32 * 4096,
    brick_header: 4 * 4096,
    brick_payload: [4096; 3],
};

#[test]
fn wgsl_validates() {
    for code in [include_str!("query.wgsl"), include_str!("scatter.wgsl")] {
        let m = naga::front::wgsl::parse_str(code)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(code)));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        )
        .validate(&m)
        .unwrap();
    }
}

#[test]
fn holes_coalesce_across_pages_and_reuse_exact_spans() {
    let mut arenas = Arenas::new(SMALL);
    let a = arenas.alloc(NODE, 900).unwrap();
    let b = arenas.alloc(NODE, 300).unwrap();
    let c = arenas.alloc(NODE, 200).unwrap();
    let d = arenas.alloc(NODE, 10).unwrap();
    arenas.release(c);
    arenas.release(b);
    let e = arenas.alloc(NODE, 500).unwrap();
    assert_eq!(e.first, b.first);
    assert_eq!(arenas.usage([0; BANKS]).occupied_pages[NODE], 2);
    arenas.release(d);
    arenas.release(e);
    let mut occupied: [Vec<_>; BANKS] = Default::default();
    occupied[NODE].push((a.first, a.count));
    assert_eq!(arenas.verify(&mut occupied), None);
    arenas.release(a);
    assert_eq!(arenas.usage([0; BANKS]).occupied_pages, [0; BANKS]);
    assert_eq!(arenas.usage([0; BANKS]).free_bytes, SMALL.bytes());
}

#[test]
fn incremental_canonical_matches_fresh_full_and_keeps_inline_sibling() {
    let mut model = VoxelModel::empty();
    let solid = Symbol::new(1, 255);
    let slope = Symbol::new(2, 17);
    let p = IVec3::new(17, 1, 1);
    let mut edit = model.begin_edit();
    edit.set(p, slope).unwrap();
    edit.fill(IVec3::new(-32, -32, -32), IVec3::splat(-1), solid)
        .unwrap();
    edit.publish();
    let old = model.snapshot();
    let initial = Initial::build(&old, SMALL).unwrap();
    let mut mock = initial.words.clone();
    let mut host = initial.into_host(old);
    let sibling = host.locate_node16(p);
    for i in 0..12 {
        let mut e = model.begin_edit();
        e.set(
            IVec3::new(1, 1, 1),
            if i % 2 == 0 { solid } else { Symbol::AIR },
        )
        .unwrap();
        e.set(IVec3::splat(-4), if i % 2 == 0 { slope } else { solid })
            .unwrap();
        let cross = IVec3::new(-257, -16, 255);
        e.set(cross, if i % 2 == 0 { slope } else { Symbol::AIR })
            .unwrap();
        e.publish();
        let new = model.snapshot();
        let mut plan = host.derive(&new).unwrap().unwrap();
        assert_eq!(plan.dirty_bricks, 3);
        for (bank, to) in mock.iter_mut().enumerate() {
            for b in &plan.scatter.blits[bank] {
                let end = b.dst.end() as usize;
                if to.len() < end {
                    to.resize(end, 0);
                }
                to[b.dst.first as usize..end].copy_from_slice(
                    &plan.scatter.words[bank][b.src as usize..(b.src + b.dst.count) as usize],
                );
            }
        }
        mock[NODE][..4].copy_from_slice(&plan.publication);
        let full = Initial::build(&new, SMALL).unwrap();
        host.commit(&mut plan, new);
        let after = host.locate_node16(p);
        assert_eq!(after.record, sibling.record);
        if i == 0 {
            assert_ne!(after.parent_word, sibling.parent_word);
        }
        let mut walk = Walker::compare(
            mock.each_ref().map(Vec::as_slice),
            full.words.each_ref().map(Vec::as_slice),
        )
        .unwrap();
        for s in plan.retired {
            host.arenas.release(s);
        }
        assert_eq!(host.arenas.verify(&mut walk.spans), None);
    }
    assert!(host.derive(&model.snapshot()).unwrap().is_none());
    let mut e = model.begin_edit();
    e.set(IVec3::new(0, 1, 1), solid).unwrap();
    e.publish();
    let mut e = model.begin_edit();
    e.set(IVec3::new(0, 2, 1), solid).unwrap();
    e.publish();
    assert!(matches!(
        host.derive(&model.snapshot()),
        Err(Error::InvalidRevision { .. })
    ));
}
