//! 检修闸预览与性能 A/B 的唯一场景生成器与相机。单位：整数体素格（0.125 m）。
use bootstarp_render::scene::RigidPose;
use glam::{DMat4, DVec3, DVec4, IVec3};
use voxel::{ModelEdit, Shape, Symbol, VoxelModel};
use voxel_render::{
    gpu::tree64::{ArenaBytes, TreeView},
    scene::METERS_PER_VOXEL,
};

pub const W: u32 = 1152;
pub const H: u32 = 768;
pub const CAP: ArenaBytes = ArenaBytes {
    node: 512 << 10,
    brick: 1 << 20,
    proxy: 128 << 10,
};
pub const IRON: u8 = 1;
pub const DECK: u8 = 2;
pub const TEAL: u8 = 3;
pub const IVORY: u8 = 4;
pub const GOLD: u8 = 5;
pub const AMBER: u8 = 6;
pub const SIGNAL: u8 = 7;

fn solid(e: &mut ModelEdit<'_>, lo: [i32; 3], hi: [i32; 3], mat: u8) {
    e.fill(lo.into(), hi.into(), Symbol::new(Shape::Full as u8, mat))
        .unwrap();
}
fn shape(e: &mut ModelEdit<'_>, x: i32, y: i32, z: i32, s: Shape, mat: u8) {
    e.set(IVec3::new(x, y, z), Symbol::new(s as u8, mat))
        .unwrap();
}

// 同一实体：低甲板、真实的 45° 引坡、支撑、可拆闸板和屋脊。几何不来自美术贴图。
pub fn gate() -> VoxelModel {
    use Shape::*;
    let mut m = VoxelModel::empty();
    let mut e = m.begin_edit();
    for y in -8i32..=8 {
        for x in -15i32..=14 {
            let edge = (x.max(-x - 1) - 11).max(0) + (y.abs() - 6).max(0);
            if edge > 3 {
                continue;
            }
            solid(&mut e, [x, y, -2], [x, y, -1], IRON);
            let mat = if y == -8 && x.abs() > 6 {
                if (x + 32).rem_euclid(4) < 2 {
                    GOLD
                } else {
                    IRON
                }
            } else if x == -6 || x == 6 {
                IVORY
            } else if x.abs() < 6 {
                DECK
            } else {
                TEAL
            };
            shape(&mut e, x, y, 0, Full, mat);
        }
    }
    for y in -11..=-9 {
        for x in -6..=6 {
            let z = y + 9;
            if z > -2 {
                solid(&mut e, [x, y, -2], [x, y, z - 1], IRON);
            }
            shape(
                &mut e,
                x,
                y,
                z,
                RampUpYNeg,
                if x == -6 || x == 6 { GOLD } else { DECK },
            );
        }
    }
    for (lo, hi) in [(-12, -9), (9, 12)] {
        solid(&mut e, [lo - 1, -2, 1], [hi + 1, 4, 3], IRON);
        solid(&mut e, [lo, 0, 4], [hi, 3, 10], TEAL);
        solid(&mut e, [lo, -1, 4], [hi, -1, 9], IVORY);
        solid(&mut e, [lo + 1, -1, 5], [hi - 1, -1, 8], IRON);
        solid(&mut e, [lo + 1, -1, 6], [hi - 1, -1, 7], SIGNAL);
        for y in -5..=-2 {
            for x in lo..=hi {
                let top = y + 7;
                solid(&mut e, [x, y, 1], [x, y, top - 1], TEAL);
                shape(
                    &mut e,
                    x,
                    y,
                    top,
                    RampUpYNeg,
                    if x == lo || x == hi { IVORY } else { TEAL },
                );
            }
        }
        solid(&mut e, [lo, 0, 14], [hi, 2, 14], IRON);
        for x in [lo, hi - 1] {
            solid(&mut e, [x, 0, 15], [x, 2, 15], IVORY);
        }
    }
    solid(&mut e, [-13, 0, 10], [13, 3, 13], TEAL);
    solid(&mut e, [-12, -1, 11], [12, -1, 12], IVORY);
    solid(&mut e, [-6, -1, 11], [6, -1, 11], IRON);
    solid(&mut e, [-4, -1, 11], [3, -1, 11], SIGNAL);
    for x in -13..=13 {
        let mat = if (-8..=-6).contains(&x) || (6..=8).contains(&x) {
            GOLD
        } else {
            IVORY
        };
        shape(
            &mut e,
            x,
            -1,
            13,
            if x == -13 {
                OuterCornerUpXNegYNeg
            } else if x == 13 {
                OuterCornerUpXPosYNeg
            } else {
                RampUpYNeg
            },
            mat,
        );
        shape(&mut e, x, 4, 13, RampUpYPos, mat);
        solid(&mut e, [x, 0, 13], [x, 3, 13], mat);
    }
    for x in -8i32..=8 {
        for z in 1..=9 {
            let mat = if x.abs() == 8 {
                IRON
            } else if z == 1 || z == 9 {
                GOLD
            } else if z == 2 {
                if (x + 32).rem_euclid(4) < 2 {
                    GOLD
                } else {
                    IRON
                }
            } else if z == 5 || z == 8 {
                AMBER
            } else {
                GOLD
            };
            shape(&mut e, x, 1, z, Full, mat);
        }
    }
    e.publish();
    m
}

pub fn remove_panel(model: &mut VoxelModel) {
    let mut edit = model.begin_edit();
    edit.fill(IVec3::new(-7, 1, 1), IVec3::new(7, 1, 8), Symbol::AIR)
        .unwrap();
    edit.publish();
}
pub fn eye_grid() -> DVec3 {
    DVec3::new(33., -64., 32.)
}
pub fn aim_grid() -> DVec3 {
    DVec3::new(0., 0., 5.4)
}
pub fn fov_y() -> f64 {
    22f64.to_radians()
}
pub fn tree_view() -> TreeView {
    TreeView::perspective(
        RigidPose::default(),
        eye_grid() * METERS_PER_VOXEL,
        aim_grid() - eye_grid(),
        DVec3::Z,
        fov_y(),
        W,
        H,
    )
    .unwrap()
}
/// 与 TreeView 相同的有限 Reverse-Z 裁剪及 camera-relative 视图，不包含世界空间平移。
pub fn mesh_camera() -> (DVec3, DMat4) {
    let (n, f) = (0.025, 2048.);
    let k = 1. / (fov_y() / 2.).tan();
    let p = DMat4::from_cols(
        DVec4::X * (k / (f64::from(W) / f64::from(H))),
        DVec4::Y * k,
        DVec4::new(0., 0., n / (f - n), -1.),
        DVec4::Z * (n * f / (f - n)),
    );
    let v = glam::dcamera::rh::view::look_at_mat4(
        DVec3::ZERO,
        (aim_grid() - eye_grid()).normalize(),
        DVec3::Z,
    );
    (eye_grid() * METERS_PER_VOXEL, p * v)
}
