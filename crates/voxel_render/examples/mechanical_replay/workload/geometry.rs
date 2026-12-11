//! 双纵梁机舱与五类各六型的部件；无模型缩放，尺寸差异来自真实格形。
use super::{ModelEdit, PIVOT, Panel, Shape, Symbol, VoxelResult};
use glam::IVec3;

const STEEL: u8 = 1;
const DECK: u8 = 2;
const TEAL: u8 = 3;
const IVORY: u8 = 4;
const GOLD: u8 = 5;
const COPPER: u8 = 6;
const SIGNAL: u8 = 7;

/// 隔板厚 2 格。每个洞口都宽 20 格；小幅错开使视线有真实的斜交遮挡。
pub(super) const BULKHEADS: [(i32, i32); 5] = [(-88, 5), (-44, -5), (4, 4), (52, -4), (96, 5)];

pub(super) fn panels() -> (Vec<Panel>, usize, usize) {
    let mut p = Vec::new();
    for k in 0..8 {
        let x = -116 + 32 * k;
        // 外舷压条在 y=-31，连续钢板在 y=-30；顶盖背板同理，z=29。
        for (origin, v) in [
            (
                IVec3::new(x, -31, if k % 2 == 0 { -12 } else { 8 }),
                IVec3::Z,
            ),
            (
                IVec3::new(x, if k % 2 == 0 { -16 } else { 8 }, 30),
                IVec3::Y,
            ),
        ] {
            p.push(Panel {
                entity: 0,
                origin,
                u: IVec3::X,
                v,
            });
        }
    }
    let exterior_end = p.len();
    for (x, _) in BULKHEADS {
        for y in [-28, 16] {
            p.push(Panel {
                entity: 0,
                origin: IVec3::new(x - 1, y, 8),
                u: IVec3::Y,
                v: IVec3::Z,
            });
        }
    }
    let cabin_end = p.len();
    for entity in 1..=6 {
        p.push(Panel {
            entity,
            origin: PIVOT + IVec3::new(-8, -7, 0),
            u: IVec3::X,
            v: IVec3::Z,
        });
    }
    (p, exterior_end, cabin_end)
}

struct Builder<'a, 'm> {
    e: &'a mut ModelEdit<'m>,
    origin: IVec3,
}
impl Builder<'_, '_> {
    fn shape(&mut self, x: i32, y: i32, z: i32, shape: Shape, mat: u8) -> VoxelResult<()> {
        self.e.set(
            self.origin + IVec3::new(x, y, z),
            Symbol::new(shape as u8, mat),
        )
    }
    fn beam(&mut self, lo: [i32; 3], hi: [i32; 3], mat: u8) -> VoxelResult<()> {
        self.e.fill(
            self.origin + IVec3::from_array(lo),
            self.origin + IVec3::from_array(hi),
            Symbol::new(Shape::Full as u8, mat),
        )
    }
}

pub(super) fn build(id: usize, e: &mut ModelEdit<'_>) -> VoxelResult<()> {
    let mut b = Builder {
        e,
        origin: if id == 0 { IVec3::ZERO } else { PIVOT },
    };
    if id == 0 {
        return hull(&mut b);
    }
    let j = ((id - 1) % 6) as i32;
    match (id - 1) / 6 {
        0 => truss(&mut b, j),
        1 => shutter(&mut b, j),
        2 => impeller(&mut b, j),
        3 => ram(&mut b, j),
        4 => wheel(&mut b, j),
        _ => unreachable!(),
    }
}

fn doorway(
    b: &mut Builder<'_, '_>,
    x: i32,
    cy: i32,
    half: i32,
    low: i32,
    high: i32,
) -> VoxelResult<()> {
    // 四块围住孔口而不是把它画黑：x 两端测试光线能真正从入口射出世界。
    for (y0, y1, z0, z1) in [
        (-30, cy - half - 1, -31, 29),
        (cy + half, 30, -31, 29),
        (cy - half, cy + half - 1, -31, low - 1),
        (cy - half, cy + half - 1, high, 29),
    ] {
        b.beam([x, y0, z0], [x + 1, y1, z1], TEAL)?;
    }
    for y in [cy - half - 1, cy + half] {
        b.beam([x, y, low - 1], [x, y, high], IVORY)?;
        b.beam([x, y, low + 1], [x, y, low + 3], GOLD)?;
        b.beam([x, y, high - 4], [x, y, high - 3], SIGNAL)?;
    }
    b.beam([x, cy - half - 1, high], [x, cy + half, high], GOLD)
}

fn hull(b: &mut Builder<'_, '_>) -> VoxelResult<()> {
    b.beam([-128, -32, -32], [127, 31, -32], DECK)?;
    b.beam([-128, -30, 29], [127, 30, 29], TEAL)?;
    for y in [-30, 30] {
        b.beam([-128, y, -31], [127, y, 29], STEEL)?;
        b.beam([-128, y, -15], [127, y, -14], GOLD)?;
        b.beam([-128, y, 12], [127, y, 13], IVORY)?;
    }
    // 角部主梁永久保持精确的 256 × 64 × 64 格包围盒。
    for (y0, y1) in [(-32, -30), (29, 31)] {
        for (z0, z1) in [(-32, -30), (29, 31)] {
            b.beam([-128, y0, z0], [127, y1, z1], STEEL)?;
        }
    }
    for x in (-128..125).step_by(16) {
        b.beam([x, -32, -30], [x + 1, -30, 30], TEAL)?;
        b.beam([x, 30, -30], [x + 1, 31, 30], TEAL)?;
        b.beam([x, -29, 30], [x + 1, 29, 31], STEEL)?;
        // 两内壁的支撑肋、顶板横向灯带与下部线槽，可从舱内看出运动视差。
        for y in [-29, 28] {
            b.beam([x, y, -30], [x + 1, y + 1, 27], DECK)?;
            b.shape(x, y, -22, Shape::RampUpXNeg, COPPER)?;
        }
        b.beam([x, -27, 27], [x + 1, 27, 28], STEEL)?;
        b.beam([x, -9, 27], [x, 9, 27], IVORY)?;
    }
    for y in [-26, 25] {
        b.beam([-126, y, -24], [125, y + 1, -23], COPPER)?;
        b.beam([-127, y, -31], [126, y, -31], GOLD)?;
    }
    doorway(b, -128, 0, 15, -13, 15)?;
    for (x, cy) in BULKHEADS {
        doorway(b, x, cy, 10, -12, 13)?;
    }
    // 几何末端，不是贴屏/无限远填充；舱内前向全部可见光线最终打在有限实体上。
    b.beam([126, -30, -31], [127, 30, 29], STEEL)?;
    for y in (-24..=24).step_by(8) {
        b.beam([125, y, -20], [125, y + 2, 20], TEAL)?;
        b.beam([125, y, 3], [125, y + 2, 4], GOLD)?;
    }
    Ok(())
}

/// 长上下弦、锯齿腹杆、中央贯穿轴、外弦的可替换镶板。1 号为擦镜主桁架。
fn truss(b: &mut Builder<'_, '_>, j: i32) -> VoxelResult<()> {
    let span = [21, 12, 13, 14, 15, 16][j as usize];
    let depth = 3 + j % 3;
    for z in [-depth, depth] {
        b.beam([-span, -5, z], [span, -3, z + 1], TEAL)?;
        b.beam([-span, -5, z], [-span + 2, -3, z + 1], GOLD)?;
        b.beam([span - 2, -5, z], [span, -3, z + 1], GOLD)?;
    }
    b.beam([-span, -6, 0], [span, -5, 1], IVORY)?;
    for x in -span..=span {
        let saw = (x + span).rem_euclid(4 * depth);
        let z = if saw < 2 * depth {
            saw - depth
        } else {
            3 * depth - saw
        };
        b.beam([x, -4, z], [x, -3, z + 1], COPPER)?;
    }
    b.beam([-2, -6, -2], [2, 3, 2], STEEL)?;
    b.beam([-1, -6, -1], [1, -6, 1], GOLD)
}

/// 有检视口的百叶滑闸：外框、门靴、横向闸片。每型洞口与片距各异。
fn shutter(b: &mut Builder<'_, '_>, j: i32) -> VoxelResult<()> {
    let (w, h) = (5 + j, 8 + j);
    for y in [-w, w] {
        b.beam([-1, y, -h], [2, y + 1, h], TEAL)?;
        b.beam([-2, y, -h - 1], [3, y + 1, -h], STEEL)?;
    }
    for z in [-h, h] {
        b.beam([-1, -w, z], [2, w + 1, z], IVORY)?;
    }
    for z in (-h + 3..h - 1).step_by((3 + j % 3) as usize) {
        b.beam([0, -w + 1, z], [1, w - 1, z], COPPER)?;
        for y in -w + 1..w {
            b.shape(-1, y, z, Shape::RampUpXNeg, GOLD)?;
        }
    }
    b.beam([1, w - 2, -2], [3, w, 2], STEEL)
}

/// 蜗轮叶盘：真实中轴、开孔叶轮和外侧叶尖，六型叶片倾斜/半径各异。
fn impeller(b: &mut Builder<'_, '_>, j: i32) -> VoxelResult<()> {
    let r = 5 + j;
    for y in -r..=r {
        for x in -r..=r {
            let d2 = x * x + y * y;
            if d2 > r * r {
                continue;
            }
            let (a, bv) = (x.abs(), y.abs());
            let blade =
                (a <= 1 && bv < r) || (bv <= 1 && a < r) || (a - bv - (j % 3)).abs() <= j % 2;
            if d2 <= 4 || blade || d2 >= (r - 1) * (r - 1) {
                let z = if d2 <= 4 { 2 } else { (a + bv + j) % 2 };
                b.beam(
                    [x, y, 0],
                    [x, y, z],
                    if d2 <= 4 {
                        GOLD
                    } else if blade {
                        TEAL
                    } else {
                        STEEL
                    },
                )?;
                if d2 > 4 && blade {
                    b.shape(x, y, z + 1, Shape::RampUpXPos, IVORY)?;
                }
            }
        }
    }
    b.beam([-1, -1, -3], [1, 1, -1], COPPER)
}

/// 三级活塞：缸套/镀层杆/叉耳同一刚体，位姿驱动其沿缸轴往复并轻微摆动。
fn ram(b: &mut Builder<'_, '_>, j: i32) -> VoxelResult<()> {
    let left = -8 - j;
    let end = 7 + j;
    b.beam([left, -3, -3], [-1, 3, 3], TEAL)?;
    for x in [left + 1, -3] {
        b.beam([x, -4, -4], [x + 1, 4, 4], COPPER)?;
    }
    b.beam([0, -2, -2], [end - 4, 2, 2], STEEL)?;
    b.beam([end - 3, -1, -1], [end, 1, 1], IVORY)?;
    for y in [-3, 2] {
        b.beam([end, y, -2], [end + 3, y + 1, 2], GOLD)?;
        b.shape(end + 4, y, 1, Shape::RampUpXPos, GOLD)?;
    }
    Ok(())
}

/// 踏面、轮毂和镂空轮辐；最小的是 7 格直径的导轮，远景整件仅数像素。
fn wheel(b: &mut Builder<'_, '_>, j: i32) -> VoxelResult<()> {
    let r = 3 + j * 2;
    for z in -r..=r {
        for x in -r..=r {
            let d = x * x + z * z;
            if d > r * r {
                continue;
            }
            if d >= (r - 1) * (r - 1) {
                b.beam(
                    [x, -2, z],
                    [x, 2 + j % 2, z],
                    if (x + z).rem_euclid(5) == 0 {
                        COPPER
                    } else {
                        DECK
                    },
                )?;
            } else if x == 0 || z == 0 || (j % 2 != 0 && x.abs() == z.abs()) {
                b.beam([x, 0, z], [x, 1, z], IVORY)?;
            }
        }
    }
    b.beam([-1, -3, -1], [1, 3, 1], GOLD)
}
