//! CPU 快照到 Chunk8 编译输入的适配。整批使用同一资产版本与冻结的材质分类。
//! 仅在 CPU 权威快照中，不存在的槽才表示空气；GPU 未驻留页不能这样处理。

/// 一个工作组装配一个 Chunk8。拼接调用方 WGSL 后，以 `gs_gather` 为入口。
/// 调用方提供 `gs_halo: array<u32>` 可写存储和以下三个函数：
/// - `gs_chunk(index: u32) -> vec3<i32>`：资产局部 Chunk8 索引；
/// - `gs_brick(index: u32, coord: vec3<i32>) -> u32`：同版本 Brick4 索引到句柄，
///   未驻留返回 `0xffffffffu`，已知空气使用有效句柄；
/// - `gs_cell(handle: u32, local: vec3<u32>) -> u32`：已打包的符号和渲染类别。
///
/// 派发数必须匹配请求和输出容量。坐标须能表示含邻域的完整 10³ 范围。
/// 缺页写入非法类别，触发整个编译批次拒绝，而不是将其当空气。
pub const GATHER_WGSL: &str = include_str!("halo.wgsl");

#[cfg(test)]
use super::mesh::{HALO_WORDS, cell_word, octant_word};
#[cfg(test)]
use voxel::{BLOCK_SIZE, I3, ModelVersion, Slot, Symbol, surface_ir::codec::RenderClass};

/// `chunk` 为资产局部 Chunk8 索引。坐标超出含一格邻域的 i32 范围时返回 `None`。
/// 记录头是 Node16 内偏移，余下数据为 x 最快的 10³ 符号和类别。
#[cfg(test)]
pub fn gather(
    snapshot: &ModelVersion,
    chunk: [i32; 3],
    classes: &[RenderClass; 256],
) -> Option<[u32; HALO_WORDS]> {
    let mut origin = I3::ZERO;
    for (axis, c) in chunk.into_iter().enumerate() {
        origin[axis] = c.checked_mul(8)?.checked_sub(1)?;
        origin[axis].checked_add(9)?;
    }
    let pack = |s: Symbol| cell_word(s, classes[usize::from(s.material())]);
    let mut words = [pack(Symbol::AIR); HALO_WORDS];
    words[0] = octant_word(chunk);
    let span = I3::splat(BLOCK_SIZE as i32);
    let lo = origin.div_euclid(span);
    let hi = (origin + I3::splat(9)).div_euclid(span);
    // 邻域最多跨 2×2×2 个存储槽。每槽只查一次，不逐格遍历稀疏表。
    for bz in lo.z..=hi.z {
        for by in lo.y..=hi.y {
            for bx in lo.x..=hi.x {
                let block = I3::new(bx, by, bz);
                let Some(slot) = snapshot.block_slot(block) else {
                    continue;
                };
                let base = block * span - origin;
                let min = base.max(I3::ZERO);
                let max = (base + span).min(I3::splat(10));
                for z in min.z..max.z {
                    for y in min.y..max.y {
                        let off = (1 + 100 * z + 10 * y + min.x) as usize;
                        let dst = &mut words[off..off + (max.x - min.x) as usize];
                        match slot {
                            Slot::Empty => (),
                            Slot::Uniform(full) => dst.fill(pack(full.symbol())),
                            Slot::Chunk(dense) => {
                                let row =
                                    (y - base.y) as usize + BLOCK_SIZE * (z - base.z) as usize;
                                let x = (min.x - base.x) as usize;
                                for (out, &raw) in dst.iter_mut().zip(&dense.row(row)[x..]) {
                                    *out = pack(Symbol(raw));
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    Some(words)
}

#[cfg(test)]
mod tests {
    use super::*;
    use voxel::VoxelModel;

    #[test]
    fn eight_slots_match_point_queries_in_negative_octant() {
        let mut model = VoxelModel::empty();
        let mut edit = model.begin_edit();
        edit.fill(I3::splat(-32), I3::splat(-1), Symbol::from_geometry(1, 7))
            .unwrap();
        for i in 1..8 {
            let p = I3::new(i & 1, (i >> 1) & 1, i >> 2) - I3::ONE;
            edit.set(p, Symbol::from_geometry(2, i as u8)).unwrap();
        }
        edit.publish();
        let snapshot = model.snapshot();
        let mut classes = [RenderClass::Opaque; 256];
        classes[7] = RenderClass::Masked;
        classes[4] = RenderClass::Blend;
        let words = gather(&snapshot, [-1; 3], &classes).unwrap();
        assert_eq!(words[0], 0x888);
        for (i, &word) in words[1..].iter().enumerate() {
            let i = i as i32;
            let p = I3::new(i % 10, i / 10 % 10, i / 100) - I3::splat(9);
            let s = snapshot.symbol_at(p);
            assert_eq!(
                word,
                u32::from(s.0) | ((classes[s.material() as usize] as u32) << 16),
                "{p:?}"
            );
        }
        for c in [i32::MIN, i32::MAX, i32::MIN / 8, i32::MAX / 8] {
            assert!(gather(&snapshot, [c; 3], &classes).is_none());
        }
    }
}
