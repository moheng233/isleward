//! A single editable local model, including the examples and the outlying isles.
use super::*;

pub(super) fn yard() -> VoxelModel {
    let mut world = VoxelModel::empty();
    let mut edit = world.begin_edit();
    let mut block = |lo: [i32; 3], hi: [i32; 3], material: u8| {
        edit.fill(
            IVec3::from_array(lo),
            IVec3::from_array(hi),
            Symbol::cube(material),
        )
        .expect("valid workshop material");
    };
    // Stepped hull, ceramic deck, brass guides at one metre intervals.
    for i in 0..6 {
        block(
            [-72 + i * 6, -64 + i * 5, -7 - i * 3],
            [71 - i * 6, 71 - i * 5, -5 - i * 3],
            if i == 1 { 31 } else { 23 },
        );
    }
    block([-72, -64, -4], [71, 71, -1], 21);
    block([-53, -48, -1], [52, 47, -1], 23);
    block([-48, -44, -1], [47, 43, -1], 27);
    for i in -6..6 {
        for j in -5..5 {
            if (i + j) & 1 == 0 {
                block([i * 8, j * 8, -1], [i * 8 + 7, j * 8 + 7, -1], 32);
            }
        }
    }
    for side in [-1, 1] {
        let x = side * 51;
        for i in -5..6 {
            block([x - 1, i * 8, -1], [x + 1, i * 8 + 2, -1], 26);
        }
        for i in -3..4 {
            let y = 16 * i;
            block([side * 69 - 1, y, 0], [side * 69 + 1, y + 1, 7], 23);
        }
        block([side * 69, -48, 7], [side * 69, 49, 8], 31);
        // Crane feet and telescoping masts.
        let x = side * 44;
        block([x - 6, 39, 0], [x + 6, 53, 3], 23);
        block([x - 4, 41, 4], [x + 4, 51, 8], 31);
        block([x - 3, 43, 9], [x + 3, 49, 39], 27);
        block([x - 1, 42, 10], [x + 1, 42, 37], 25);
        block([x - 4, 42, 36], [x + 4, 50, 40], 23);
        block([x - 2, 42, 41], [x + 2, 49, 42], 30);
    }
    block([-51, 43, 34], [51, 49, 37], 31);
    block([-44, 42, 34], [44, 42, 34], 23);
    for x in (-40..=40).step_by(8) {
        block([x, 42, 35], [x + 3, 42, 36], 26);
    }
    block([18, 40, 32], [28, 51, 39], 25);
    block([20, 39, 34], [26, 39, 35], 30);
    for x in [20, 26] {
        block([x, 45, 21], [x, 45, 31], 23);
    }
    block([18, 43, 19], [28, 48, 21], 26);
    block([22, 45, 16], [23, 46, 18], 23);
    // Component racks; leave a clear, level canvas directly under the reticle.
    for (x, y, h, m) in [
        (-35, 16, 9, 31),
        (-24, 20, 6, 25),
        (-37, 27, 15, 25),
        (33, 12, 6, 24),
        (42, 18, 10, 26),
        (31, 25, 12, 25),
    ] {
        block([x - 4, y - 4, 0], [x + 4, y + 4, h], 23);
        block([x - 3, y - 4, 1], [x + 3, y + 4, h - 1], m);
        block([x - 4, y - 3, 1], [x + 4, y + 3, h - 1], m);
        block([x - 3, y - 3, h], [x + 3, y + 3, h], 27);
        block([x - 1, y - 4, h - 3], [x + 1, y - 4, h - 2], 27);
    }
    for j in 0..6 {
        block(
            [-13, 26 + j * 2, 0],
            [12, 27 + j * 2, j],
            if j % 2 == 0 { 21 } else { 23 },
        );
    }
    block([-13, 38, 0], [12, 48, 5], 21);
    for x in -12..12 {
        block([x, 38, 6], [x, 47, 6], if x < 0 { 30 } else { 31 });
    }
    for (i, (x, y, z, r)) in [
        (-105, 132, -7, 36),
        (22, 193, 1, 45),
        (106, 126, -12, 42),
        (-165, -34, 6, 52),
        (158, -64, -5, 48),
        (-10, -153, -8, 57),
    ]
    .into_iter()
    .enumerate()
    {
        for j in 0..6 {
            let w = r - j * 5;
            let m = if j == 0 {
                20
            } else if j == 1 {
                22
            } else {
                23
            };
            block(
                [x - w, y - w / 2, z - 6 * j - 5],
                [x + w, y + w / 2, z - 6 * j],
                m,
            );
            block(
                [x - w / 2, y - w, z - 6 * j - 5],
                [x + w / 2, y + w, z - 6 * j],
                m,
            );
        }
        for j in 0..5 {
            let tx = x + (j - 2) * 10;
            let ty = y + (j * 13 % 25) - 12;
            let h = z + 17 + (j * 7 + i as i32 * 5) % 13;
            block([tx - 1, ty - 1, z + 1], [tx + 1, ty + 1, h - 4], 22);
            for k in 0..5 {
                let w = 8 - k * 2;
                block(
                    [tx - w, ty - w, h - 9 + k * 4],
                    [tx + w, ty + w, h - 6 + k * 4],
                    if k < 3 { 29 } else { 20 },
                );
            }
        }
    }
    let slope = voxel::Ramp::builder().spin(Spin::Deg270).build();
    let step = Symbol::new(slope.id(), MaterialId(27));
    for x in -13..13 {
        for j in 0..6 {
            edit.set(IVec3::new(x, 25 + j * 2, j), step).unwrap();
        }
    }
    edit.publish();
    world
}
