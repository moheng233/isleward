use glam::IVec3;
use voxel::{ModelVersion, Symbol, VoxelModel};

use super::{
    image::{BRANCH, UNIFORM},
    *,
};
use crate::scene::BuildConfig;

mod frames;
mod pixels;
mod reference;

const CAP: ArenaBytes = ArenaBytes {
    node: 16 * 1024,
    brick: 32 * 1024,
    proxy: 8 * 1024,
};

#[test]
fn shader_validates() {
    let source = include_str!("../tree64.wgsl");
    let module = naga::front::wgsl::parse_str(source)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(source)));
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::empty(),
    )
    .validate(&module)
    .unwrap_or_else(|e| panic!("{}", e.emit_to_string(source)));
}

fn compile(source: &ModelVersion) -> TreeImage {
    TreeImage::compile(source, &BuildConfig::default(), CAP).unwrap()
}

// Independent CPU inspection of the GPU ABI -- not used to draw either frame.
fn sample(image: &TreeImage, p: IVec3) -> Symbol {
    let sector: IVec3 = p >> 8;
    let Ok(root) = image
        .roots
        .binary_search_by_key(&sector.to_array(), |r| [r[0], r[1], r[2]])
    else {
        return Symbol::AIR;
    };
    let mut id = image.roots[root][3] as usize;
    for shift in [6, 4, 2, 0] {
        let n = image.nodes[id];
        if n.kind == UNIFORM {
            return Symbol(n.base as u16);
        }
        let v: IVec3 = (p >> shift) & IVec3::splat(3);
        let bit = 1u64 << (v.x + 4 * v.y + 16 * v.z);
        if n.mask() & bit == 0 {
            return Symbol::AIR;
        }
        id = (n.base + (n.mask() & (bit - 1)).count_ones()) as usize;
        if n.kind != BRANCH {
            assert_eq!(shift, 0);
            return Symbol(image.bricks[id] as u16);
        }
    }
    panic!("three branches must terminate at or before the brick");
}

#[test]
fn sparse_directory_ranks_uniform_collapse_and_capacity_errors() {
    let mut model = VoxelModel::empty();
    let empty = compile(&model.snapshot());
    assert_eq!(empty.stats().bytes, ArenaBytes::default());
    let mut edit = model.begin_edit();
    let solid = Symbol::new(1, 255);
    let ramp = Symbol::new(2, 255);
    for z in 0..16 {
        for y in 0..16 {
            for x in -16..0 {
                edit.set(IVec3::new(x, y, z), solid).unwrap();
            }
        }
    }
    for z in 0..4 {
        for y in 0..4 {
            for x in 0..4 {
                edit.set(IVec3::new(x, y, z), ramp).unwrap();
            }
        }
    }
    for x in [-257, -256, -65, -64, 4, 63, 64, 255, 256] {
        edit.set(IVec3::new(x, 9, 9), ramp).unwrap();
    }
    edit.publish();
    // The -16..-1 16-cube remains strictly uniform; a full brick of the same
    // material AND same ramp shape is deliberately not a Uniform solid.
    let snap = model.snapshot();
    let image = compile(&snap);
    assert_eq!(image.stats().sectors, 4);
    assert_eq!(image.stats().uniform_nodes, 1);
    assert!(image.stats().mixed_bricks > 1);
    assert!(
        image
            .nodes
            .iter()
            .any(|n| n.kind == UNIFORM && n.base == u32::from(solid.0))
    );
    for p in [
        IVec3::new(-1, 15, 15),
        IVec3::new(3, 3, 3),
        IVec3::new(-256, 9, 9),
        IVec3::new(256, 9, 9),
    ] {
        assert_eq!(sample(&image, p), snap.symbol_at(p));
    }
    for x in -258..259 {
        for &(y, z) in &[(9, 9), (0, 0), (3, 3), (15, 15), (16, 16)] {
            let p = IVec3::new(x, y, z);
            assert_eq!(sample(&image, p), snap.symbol_at(p), "{p}");
        }
    }
    let used = image.stats().bytes;
    assert_eq!(
        TreeImage::compile(&snap, &BuildConfig::default(), used)
            .unwrap()
            .stats(),
        image.stats()
    );
    for arena in [ArenaKind::Node, ArenaKind::Brick, ArenaKind::Proxy] {
        let mut cap = used;
        match arena {
            ArenaKind::Node => cap.node -= 1,
            ArenaKind::Brick => cap.brick -= 1,
            ArenaKind::Proxy => cap.proxy -= 1,
        };
        assert!(
            matches!(TreeImage::compile(&snap,&BuildConfig::default(),cap),Err(TreeError::Capacity { arena:a,.. }) if a==arena)
        );
    }
    let mut cfg = BuildConfig::default();
    cfg.materials.classes[255] = voxel::surface_ir::codec::RenderClass::Blend;
    assert!(matches!(
        TreeImage::compile(&snap, &cfg, CAP),
        Err(TreeError::UnsupportedSymbol { .. })
    ));
}

#[test]
fn complete_sector_is_one_uniform_proxy_and_zero_mixed_words() {
    let mut model = VoxelModel::empty();
    let mut edit = model.begin_edit();
    let uniform = Symbol::new(1, 47);
    for z in 0..8 {
        for y in 0..8 {
            for x in -8..0 {
                edit.set_block_uniform(IVec3::new(x, y, z), uniform)
                    .unwrap();
            }
        }
    }
    edit.publish();
    let cap = ArenaBytes {
        node: 32,
        brick: 0,
        proxy: 8,
    };
    let image = TreeImage::compile(&model.snapshot(), &BuildConfig::default(), cap).unwrap();
    assert_eq!(image.stats().bytes, cap);
    assert_eq!(
        (
            image.stats().branch_nodes,
            image.stats().mixed_bricks,
            image.stats().uniform_nodes
        ),
        (0, 0, 1)
    );
    for p in [
        IVec3::new(-256, 0, 0),
        IVec3::new(-1, 255, 255),
        IVec3::new(-64, 16, 4),
    ] {
        assert_eq!(sample(&image, p), uniform);
    }
    assert_eq!(sample(&image, IVec3::ZERO), Symbol::AIR);
}

#[test]
fn unsupported_cameras_and_shape_configuration_are_explicit() {
    use bootstarp_render::scene::RigidPose;
    use glam::DVec3;
    let pose = RigidPose::default();
    for (up, fov, w) in [
        (DVec3::Z, 1., 64),
        (DVec3::Y, f64::NAN, 64),
        (DVec3::Y, 1e-308, 64),
        (DVec3::Y, 1., 0),
    ] {
        assert!(matches!(
            TreeView::perspective(pose, DVec3::ZERO, -DVec3::Z, up, fov, w, 64),
            Err(TreeError::InvalidCamera)
        ));
    }
    assert!(matches!(
        TreeImage::compile(
            &VoxelModel::empty().snapshot(),
            &BuildConfig {
                lod: 1,
                ..Default::default()
            },
            CAP
        ),
        Err(TreeError::UnsupportedConfig)
    ));
}
