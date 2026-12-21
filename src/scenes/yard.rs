use super::forest;
use glam::IVec3;
use voxel::{MaterialId, Spin, Symbol, VoxelModel};

pub struct Island {
    pub surface: IVec3,
    radius: i32,
    // Local offsets in cells and size as a percentage of the content definition.
    pub oaks: &'static [(i32, i32, u32)],
}

pub const WEST: IVec3 = IVec3::new(-165, -34, 6);

pub const ISLANDS: [Island; 6] = [
    Island {
        surface: IVec3::new(-105, 132, -7),
        radius: 36,
        oaks: &[(-22, -8, 84), (3, 20, 108), (15, -16, 66)],
    },
    Island {
        surface: IVec3::new(22, 193, 1),
        radius: 45,
        oaks: &[(-34, -7, 78), (-12, 26, 108), (33, 8, 87), (6, -23, 67)],
    },
    Island {
        surface: IVec3::new(106, 126, -12),
        radius: 42,
        oaks: &[(-24, 7, 111), (14, 22, 84), (9, -17, 76)],
    },
    Island {
        surface: WEST,
        radius: 52,
        oaks: &[(-32, -10, 87), (-12, 29, 115), (26, 10, 77), (7, -26, 99)],
    },
    Island {
        surface: IVec3::new(158, -64, -5),
        radius: 48,
        oaks: &[(-27, 14, 97), (8, 32, 74), (31, -5, 106), (-8, -24, 85)],
    },
    Island {
        surface: IVec3::new(-10, -153, -8),
        radius: 57,
        oaks: &[
            (-35, 12, 97),
            (3, 35, 105),
            (33, 5, 88),
            (13, -32, 90),
            (-24, -23, 72),
        ],
    },
];

pub fn yard() -> VoxelModel {
    build(true, |block| {
        for island in ISLANDS {
            island.terrain(island.surface, block);
        }
    })
}

pub fn deck() -> VoxelModel {
    build(true, |_| {})
}

pub fn forest() -> VoxelModel {
    build(false, forest::terrain)
}

pub(super) type Block<'a> = dyn FnMut([i32; 3], [i32; 3], u8) + 'a;

impl Island {
    pub fn model(&self) -> VoxelModel {
        build(false, |block| self.terrain(IVec3::ZERO, block))
    }

    fn terrain(&self, origin: IVec3, block: &mut Block<'_>) {
        let [x, y, z] = origin.to_array();
        for j in 0..6 {
            let w = self.radius - j * 5;
            let m = match j {
                0 => 20,
                1 => 22,
                _ => 23,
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
    }
}

fn build(with_deck: bool, paint: impl FnOnce(&mut Block<'_>)) -> VoxelModel {
    let mut world = VoxelModel::empty();
    let mut edit = world.begin_edit();
    let mut block = |lo: [i32; 3], hi: [i32; 3], material: u8| {
        edit.fill(
            IVec3::from_array(lo),
            IVec3::from_array(hi),
            Symbol::cube(material),
        )
        .expect("valid scene material");
    };
    if with_deck {
        deck_blocks(&mut block);
    }
    paint(&mut block);
    if with_deck {
        let slope = voxel::Ramp::builder().spin(Spin::Deg270).build();
        let step = Symbol::new(slope.id(), MaterialId(27));
        for x in -13..13 {
            for j in 0..6 {
                edit.set(IVec3::new(x, 25 + j * 2, j), step).unwrap();
            }
        }
    }
    edit.publish();
    world
}

fn deck_blocks(block: &mut Block<'_>) {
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
}
