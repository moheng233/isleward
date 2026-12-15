use voxel::{Chunk, I3, Shape, Symbol, VoxelModel};
// Both scenes use the workshop material palette. Glass is an opaque display swatch.
const MAT_DIRT: u8 = 20;
const MAT_STONE: u8 = 21;
const MAT_GLASS: u8 = 30;
const MAT_LOG: u8 = 22;
const MAT_LEAVES: u8 = 29;
const MAT_RAMP: u8 = 31;
/// 平滑山丘高度（2..=10，与 bootstarp_demo 同一正弦叠加）。
fn hill_height(x: i32, y: i32) -> i32 {
    let fx = x as f32;
    let fy = y as f32;
    let h = (fx * 0.11).sin() * (fy * 0.13).cos() * 3.0
        + (fx * 0.05 + 1.7).sin() * (fy * 0.06 + 0.4).sin() * 4.0
        + (fx * 0.23 + fy * 0.19).sin() * 1.5;
    (6.0 + h).round().clamp(2.0, 10.0) as i32
}
const TREE_SPOTS: [(i32, i32); 6] = [
    (24, 24),
    (56, 40),
    (88, 76),
    (108, 28),
    (40, 100),
    (76, 110),
];

/// 符号构造（shape + material）。
fn sym(shape: Shape, material: u8) -> Symbol {
    Symbol::from_geometry(shape as u8, material)
}

/// 在 (x,y) 的表面种一棵树（事务内编辑：树干竖列 + 松散树冠，避开山丘体素）。
fn add_tree(e: &mut voxel::ModelEdit<'_>, x: i32, y: i32) {
    let base = hill_height(x, y);
    let trunk_h = 3;
    // 裸露树干：base+1 ..= base+trunk_h。
    for z in (base + 1)..=(base + trunk_h) {
        e.set(I3::new(x, y, z), sym(Shape::Full, MAT_LOG)).unwrap();
    }
    let canopy_base = base + trunk_h + 1;
    let canopy_center = canopy_base + 2;
    // 树冠内部树干：canopy_base ..= canopy_center+1。
    for z in canopy_base..=(canopy_center + 1) {
        e.set(I3::new(x, y, z), sym(Shape::Full, MAT_LOG)).unwrap();
    }
    // 树冠：以 canopy_center 为中心的近似球（Chebyshev 裁剪），落到空气格。
    for dz in -2i32..=2 {
        for dx in -2i32..=2 {
            for dy in -2i32..=2 {
                let corner = dx.abs() == 2 && dy.abs() == 2 && dz.abs() == 2;
                let hollow = dx.abs() > 1 && dy.abs() > 1;
                let is_trunk = dx == 0 && dy == 0 && dz < 2;
                if corner || hollow || is_trunk {
                    continue;
                }
                let (lx, ly, lz) = (x + dx, y + dy, canopy_center + dz);
                if lz >= 2 && e.get(I3::new(lx, ly, lz)).is_air() {
                    e.set(I3::new(lx, ly, lz), sym(Shape::Full, MAT_LEAVES))
                        .unwrap();
                }
            }
        }
    }
}

pub fn hills(large: bool) -> VoxelModel {
    let mut model = VoxelModel::empty();
    let mut e = model.begin_edit();
    let (first, bmax) = if large { (-16, 16) } else { (0, 4) };
    for bx in first..=bmax {
        for by in first..=bmax {
            let mut col_h = [[0i32; 32]; 32];
            for ly in 0..32i32 {
                for lx in 0..32i32 {
                    col_h[ly as usize][lx as usize] = hill_height(bx * 32 + lx, by * 32 + ly);
                }
            }
            let chunk = Chunk::from_fn(move |lx, ly, lz| {
                let h = col_h[ly][lx];
                let z = lz as i32;
                if z >= 1 && z <= h {
                    sym(Shape::Full, if z > h - 2 { MAT_DIRT } else { MAT_STONE })
                } else {
                    Symbol::AIR
                }
            })
            .expect("地形生成器只产生有效符号");
            e.set_block(I3::new(bx, by, 0), chunk).unwrap();
        }
    }

    // ---- 玻璃块 + 邻接石头（与实体邻接的面被遮挡）----
    let gh = hill_height(5, 5);
    e.set(I3::new(5, 5, gh + 1), sym(Shape::Full, MAT_GLASS))
        .unwrap();
    e.set(I3::new(6, 5, gh + 1), sym(Shape::Full, MAT_STONE))
        .unwrap();

    if large {
        let sh = hill_height(13, 3);
        e.set(I3::new(13, 3, sh + 1), sym(Shape::RampUpYNeg, MAT_STONE))
            .unwrap();
        e.set(I3::new(15, 3, sh + 1), sym(Shape::RampDownYNeg, MAT_STONE))
            .unwrap();
        let mut seed = 0x5eed_u32;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            (seed % 1020) as i32 - 510
        };
        for _ in 0..6 {
            add_tree(&mut e, next(), next());
        }
        for (x, z, mat) in [
            (200, 1, MAT_STONE),
            (200, 2, MAT_STONE),
            (201, 1, MAT_GLASS),
        ] {
            e.set(I3::new(x, 0, z), sym(Shape::Full, mat)).unwrap();
        }
    } else {
        // ---- 6 棵树（固定位置）----
        for &(tx, ty) in &TREE_SPOTS {
            add_tree(&mut e, tx, ty);
        }

        // ---- 远距高塔：跨区块（触发多区块平面投影 + 展示区块平移）----
        for z in 1..=12 {
            e.set(I3::new(125, 8, z), sym(Shape::Full, MAT_STONE))
                .unwrap();
        }
        e.set(
            I3::new(76, 56, hill_height(76, 56) + 1),
            sym(Shape::RampUpYPos, MAT_RAMP),
        )
        .unwrap();
        e.set(
            I3::new(80, 56, hill_height(80, 56) + 1),
            sym(Shape::RampUpXPos, MAT_RAMP),
        )
        .unwrap();
        e.set(
            I3::new(76, 60, hill_height(76, 60) + 1),
            sym(Shape::OuterCornerUpXPosYPos, MAT_RAMP),
        )
        .unwrap();
    }
    e.publish();
    model
}
pub fn edit(model: &mut VoxelModel) {
    let mut e = model.begin_edit();
    let v = I3::new(10, 10, hill_height(10, 10) + 1);
    e.set(v, sym(Shape::Full, MAT_STONE))
        .expect("v2 编辑必须成功");
    e.publish();
}
