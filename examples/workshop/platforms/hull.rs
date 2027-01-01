use super::Block;
use glam::{DVec3, IVec3};
use isleward_logic::material::{GRASS, OAK, ROCK, SOIL, STEEL_PANEL, TIMBER_PANEL};
use voxel::{Shape, Symbol, VoxelModel};

const SLATE: u8 = 21;
const BLUE: u8 = 25;
const GOLD: u8 = 26;
const WHITE: u8 = 27;
const LIGHT: u8 = 28;
const CYAN: u8 = 30;
const SILVER: u8 = 32;
const SHOP_SAMPLES: [i32; 2] = [19, 12];
const FREE_SAMPLES: [i32; 2] = [25, 214];

pub(super) const SHOP_AIM: DVec3 = DVec3::new(0., 9., 2.1);
pub(super) const FREE_AIM: DVec3 = DVec3::new(0., 16., 0.);

fn orient<'a>(
    block: &'a mut Block<'_>,
    origin: IVec3,
    forward: IVec3,
) -> impl FnMut([i32; 3], [i32; 3], u8) + 'a {
    let right = forward.cross(IVec3::Z);
    let offset = origin + (forward + right).min(IVec3::ZERO);
    let transform = move |[x, y, z]: [i32; 3]| offset + right * x + forward * y + IVec3::Z * z;
    move |lo, hi, material| {
        let a = transform(lo);
        let b = transform(hi);
        block(a.min(b).to_array(), a.max(b).to_array(), material);
    }
}

pub(super) fn deck(block: &mut Block<'_>, width: i32, depth: i32, accent: u8) {
    let (x, y) = (width * 4, depth * 4);
    block([-x, -y, -1], [x - 1, y - 1, -1], STEEL_PANEL);
    for (axis, half, span) in [(IVec3::Y, y, x), (IVec3::X, x, y)] {
        for inward in [axis, -axis] {
            let mut edge = orient(block, -inward * half, inward);
            for (start, end, bottom, top, mat) in [
                (0, 1, -5, -1, STEEL_PANEL),
                (1, 2, -10, -6, accent),
                (2, 3, -13, -11, SLATE),
                (3, 5, -15, -14, STEEL_PANEL),
                (2, 8, -1, -1, SILVER),
                (9, 10, -1, -1, SLATE),
            ] {
                edge(
                    [-span + start, start, bottom],
                    [span - start - 1, end, top],
                    mat,
                );
            }
            for t in (-span + 32..span - 16).step_by(64) {
                edge([t - 5, 0, -17], [t + 4, 3, -2], STEEL_PANEL);
                edge([t - 4, 0, -12], [t + 3, 0, -5], SLATE);
                edge([t - 3, 0, -8], [t + 2, 0, -7], accent);
                edge([t - 4, 4, -1], [t + 3, 6, -1], accent);
            }
            edge([-span, 0, -18], [-span + 9, 9, -1], STEEL_PANEL);
            edge([-span + 2, 2, -1], [-span + 7, 7, -1], LIGHT);
            edge([-span + 11, 4, -1], [-span + 20, 6, -1], accent);
        }
        let bays = (half - 16) / 96;
        for i in -bays..=bays {
            let mut beam = orient(block, axis * (96 * i), axis);
            beam([-span + 3, -1, -8], [span - 4, 0, -2], STEEL_PANEL);
            beam([-span + 4, -2, -9], [span - 5, 1, -9], SLATE);
        }
    }
}

fn half_chord(radius: i32, row: i32) -> i32 {
    (radius * radius - row * row).max(0).isqrt()
}

pub(super) fn gate(block: &mut Block<'_>, pad: IVec3, forward: IVec3) {
    let mut frame = orient(block, pad, forward);
    let radius = (crate::logic::GATE_RADIUS * 8.) as i32;
    for y in -radius..radius {
        let row = y.max(-y - 1);
        let w = half_chord(radius, row);
        frame([-w, y, -1], [w - 1, y, -1], STEEL_PANEL);
        for (radius, material) in [(18, CYAN), (15, SILVER), (11, SLATE)] {
            let n = half_chord(radius, row);
            if n > 0 {
                frame([-n, y, -1], [n - 1, y, -1], material);
            }
        }
    }
    for (x, l) in [(-2, 4), (-5, 2), (3, 2)] {
        frame([x, 6, -1], [x + l - 1, 7, -1], WHITE);
    }
    frame([-1, 8, -1], [0, 9, -1], WHITE);
    frame([-13, -16, 0], [12, -9, 2], STEEL_PANEL);
    for (l, r) in [(-16, -10), (9, 15)] {
        frame([l, -15, 0], [r, -8, 4], SLATE);
        frame([l + 1, -14, 5], [r - 1, -9, 10], SILVER);
        frame([l + 2, -9, 3], [r - 2, -8, 8], GOLD);
    }
    for z in 2..36 {
        let row = (z - 19).max(18 - z);
        let outer = half_chord(17, row);
        let inner = half_chord(11, row);
        for (lo, hi) in [(-outer, -inner - 1), (inner, outer - 1)] {
            frame([lo, -14, z], [hi, -10, z], STEEL_PANEL);
        }
        let rim = half_chord(16, row);
        let core = half_chord(12, row);
        if rim > 0 {
            for (lo, hi) in [(-rim, -core - 1), (core, rim - 1)] {
                frame([lo, -14, z], [hi, -10, z], CYAN);
            }
        }
    }
    for (lo, hi) in [(-18, -16), (15, 17)] {
        frame([lo, -14, 16], [hi, -10, 21], SILVER);
        frame([lo, -10, 18], [hi, -10, 19], LIGHT);
    }
    frame([-4, -15, 32], [3, -9, 36], WHITE);
    frame([-2, -15, 33], [1, -9, 36], GOLD);
}

fn material_rack(block: &mut Block<'_>, x: i32, y: i32) {
    block([x - 1, y - 1, 0], [x + 58, y + 8, 1], STEEL_PANEL);
    for (i, slot) in [GRASS, SOIL, ROCK, OAK, TIMBER_PANEL, STEEL_PANEL]
        .into_iter()
        .enumerate()
    {
        let u = x + i as i32 * 10;
        block([u, y, 2], [u + 7, y + 7, 9], slot);
        block([u, y - 1, 1], [u + 7, y - 1, 1], WHITE);
    }
}

fn form_rack(block: &mut Block<'_>, [x, y]: [i32; 2]) {
    block([x - 1, y - 1, 0], [x + 44, y + 10, 1], STEEL_PANEL);
    for j in 0..4 {
        let u = x + 12 * j;
        block([u, y, 2], [u + 7, y + 7, 3], TIMBER_PANEL);
        block([u, y - 1, 1], [u + 7, y - 1, 1], CYAN);
    }
}

fn shapes(model: &mut VoxelModel, [x, y]: [i32; 2]) {
    let mut edit = model.begin_edit();
    let mut row = |u: i32, v: i32, z: i32, w: i32, d: i32, shape: Shape| {
        let lo = IVec3::new(x + u, y + v, 4 + z);
        let hi = lo + IVec3::new(w - 1, d - 1, 0);
        edit.fill(lo, hi, Symbol::from_geometry(shape.as_u8(), TIMBER_PANEL))
            .expect("valid sample shape");
    };
    for z in 0..8 {
        row(0, z, z, 8, 1, Shape::RampUpYNeg);
        row(12 + z, z, z, 1, 1, Shape::OuterCornerUpXNegYNeg);
        row(24 + z, z, z, 1, 1, Shape::InnerCornerUpXNegYNeg);
        row(36, z, z, 8, 8 - z, Shape::Full);
        if z > 0 {
            row(24, z, z, z, 1, Shape::RampUpYNeg);
            row(24 + z, 0, z, 1, z, Shape::RampUpXNeg);
        }
        let n = 7 - z;
        if n > 0 {
            row(0, z + 1, z, 8, n, Shape::Full);
            row(13 + z, z + 1, z, n, n, Shape::Full);
            row(13 + z, z, z, n, 1, Shape::RampUpYNeg);
            row(12 + z, z + 1, z, 1, n, Shape::RampUpXNeg);
            row(24, z + 1, z, 8, n, Shape::Full);
            row(25 + z, 0, z, n, z + 1, Shape::Full);
        }
    }
    edit.publish();
}

pub(super) fn samples(model: &mut VoxelModel) {
    shapes(model, SHOP_SAMPLES);
}

pub(super) fn free_samples(model: &mut VoxelModel) {
    shapes(model, FREE_SAMPLES);
}

pub(super) fn shop(block: &mut Block<'_>) {
    block([-120, 46, -1], [95, 152, -1], TIMBER_PANEL);
    block([-122, 43, -1], [97, 45, -1], OAK);
    for x in [-104, -16, 72] {
        for y in [64, 136] {
            block([x - 7, y - 7, 0], [x + 6, y + 6, 6], STEEL_PANEL);
            block([x - 6, y - 6, 7], [x + 5, y + 5, 17], CYAN);
            block([x - 4, y - 4, 18], [x + 3, y + 3, 62], WHITE);
            block([x - 2, y - 4, 22], [x + 1, y - 4, 53], SILVER);
            block([x - 5, y - 5, 55], [x + 4, y + 4, 61], STEEL_PANEL);
            block([x - 4, y - 5, 56], [x + 3, y - 5, 57], GOLD);
        }
        block([x - 2, 62, 61], [x + 1, 137, 65], WHITE);
        for step in 0..19 {
            let height = 63 + step * 2;
            for y in [62 + 2 * step, 136 - 2 * step] {
                block([x - 2, y, height], [x + 1, y + 1, height + 4], STEEL_PANEL);
            }
        }
    }
    for y in [64, 136] {
        block([-111, y - 3, 60], [79, y + 2, 65], WHITE);
        block([-110, y - 4, 62], [78, y - 4, 64], CYAN);
    }
    for step in 0..20 {
        for y in [60 + 2 * step, 138 - 2 * step] {
            let z = 66 + step * 2;
            block([-110, y, z], [-15, y + 1, z + 2], CYAN);
            for x in [-110, -65, -17] {
                block([x, y, z], [x + 2, y + 1, z + 3], WHITE);
            }
        }
    }
    block([-111, 98, 100], [79, 101, 106], STEEL_PANEL);
    block([-111, 98, 106], [-13, 101, 107], WHITE);
    block([-101, 135, 0], [-20, 136, 56], CYAN);
    block([-101, 134, 14], [-20, 134, 46], WHITE);
    for x in [-97, -77, -57, -37] {
        block([x, 133, 18], [x + 15, 133, 41], STEEL_PANEL);
        block([x + 1, 132, 20], [x + 14, 132, 39], BLUE);
    }
    for j in 0..8 {
        block([19, 46 + 3 * j, 0], [48, 48 + 3 * j, j], TIMBER_PANEL);
    }
    block([19, 70, 0], [48, 85, 7], OAK);
    block([19, 70, 7], [48, 85, 7], TIMBER_PANEL);
    for x in [-18, 17] {
        block([x, -10, -1], [x, 44, -1], WHITE);
    }
    material_rack(block, -77, 12);
    form_rack(block, SHOP_SAMPLES);
}

pub(super) fn free(block: &mut Block<'_>) {
    block([-336, -240, -1], [335, 239, -1], SILVER);
    for x in (-320..=320).step_by(64) {
        block([x, -224, -1], [x, 223, -1], WHITE);
    }
    for y in (-192..=192).step_by(64) {
        block([-320, y, -1], [319, y, -1], WHITE);
    }
    for side in [-1, 1] {
        let mut face = orient(block, IVec3::ZERO, IVec3::Y * side);
        face([-320, -230, -1], [319, -228, -1], BLUE);
        for x in (-320..=320).step_by(8) {
            let n = if x % 64 == 0 { 8 } else { 3 };
            face([x, -227, -1], [x, -228 + n, -1], SLATE);
        }
        for x in [-316, 315] {
            face([x - 2, -225, 0], [x + 2, -221, 51], STEEL_PANEL);
            face([x - 2, -225, 37], [x + 2, -221, 41], GOLD);
            face([x - 2, -225, 52], [x + 27, -221, 64], BLUE);
            face([x - 1, -226, 54], [x + 6, -220, 62], WHITE);
        }
    }
    block([-24, -1, -1], [23, 0, -1], BLUE);
    block([-1, -24, -1], [0, 23, -1], BLUE);
    material_rack(block, -85, 214);
    form_rack(block, FREE_SAMPLES);
}
