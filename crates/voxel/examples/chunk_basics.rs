//! # 区块级编辑事务（COW）——voxel crate 最小示例
//!
//! 一个 [`Chunk`] 是 32³ 体素的**不可变快照**（版本戳 + 引用计数），
//! 位置与内容分离——区块不存自己的坐标。写方通过「复制—修改—发布」
//! 产生新版本：
//!
//! - [`Chunk::empty`]：全空气区块；
//! - [`Chunk::begin_edit`]：生成可变工作副本（原块不受任何影响）；
//! - [`ChunkEdit::set`]：写单个体素（增量维护行掩码 / 槽位表 / 发射表，O(1)）；
//! - [`ChunkEdit::publish`]：原子发布（版本戳 +1）；[`ChunkEdit::discard`] 放弃；
//! - [`Chunk::from_fn`]：由坐标函数一次扫描批量构建（微秒级）。
//!
//! 运行：`cargo run -p voxel --example chunk_basics`

use voxel::{Chunk, Symbol};

/// 泥土：形状 1（完整方块）× 材质 1。
const DIRT: Symbol = Symbol::new(1, 1);

fn main() {
    // 1) 全空气区块（零号符号恒为空气 → 整段字节全零）
    let mut chunk = Chunk::empty();
    assert!(chunk.is_empty());
    println!(
        "[1] 空区块: version={} occupied={} is_empty={}",
        chunk.version(),
        chunk.occupied(),
        chunk.is_empty()
    );

    // 2) 编辑事务：写入 3×3×3 实心立方体 → 发布
    {
        let mut edit = chunk.begin_edit();
        for z in 0..3 {
            for y in 0..3 {
                for x in 0..3 {
                    // 只有 1 种符号，槽位表（≤32 项）不可能满。
                    edit.set(x, y, z, DIRT).expect("单符号不会 TableFull");
                }
            }
        }
        chunk = edit.publish();
    }
    println!(
        "[2] 写入 27 个体素后: version={} occupied={}",
        chunk.version(),
        chunk.occupied()
    );
    assert_eq!(chunk.symbol(1, 1, 1), DIRT);
    assert!(chunk.symbol(3, 0, 0).is_air(), "立方体外仍是空气");

    // 3) 不可变快照语义：原块不受后续编辑影响（COW 的根基）
    let base = chunk.clone();
    {
        let mut edit = chunk.begin_edit();
        edit.set(0, 0, 0, Symbol::AIR).expect("删除不引入新符号");
        chunk = edit.publish();
    }
    println!(
        "[3] COW: base(version={}, occupied={}) → 新版本(version={}, occupied={})",
        base.version(),
        base.occupied(),
        chunk.version(),
        chunk.occupied()
    );
    assert_eq!(base.version() + 1, chunk.version(), "发布时版本戳 +1");
    assert_eq!(base.symbol(0, 0, 0), DIRT, "旧快照保持不变");
    assert!(chunk.symbol(0, 0, 0).is_air(), "新快照应用了删除");

    // 4) discard：放弃编辑，不产生新版本
    let before = chunk.version();
    {
        let mut edit = chunk.begin_edit();
        edit.set(31, 31, 31, DIRT).expect("单符号不会 TableFull");
        edit.discard();
    }
    assert_eq!(chunk.version(), before, "discard 不递增版本戳");
    assert!(chunk.symbol(31, 31, 31).is_air());
    println!("[4] discard 后: version={}（未变）", chunk.version());

    // 5) from_fn 批量构建：3D 棋盘（x+y+z 奇偶交替）
    let board = Chunk::from_fn(|x, y, z| {
        if (x + y + z) % 2 == 0 {
            DIRT
        } else {
            Symbol::AIR
        }
    })
    .expect("仅 2 种符号");
    println!(
        "[5] 棋盘区块: occupied={} 非空行数={}",
        board.occupied(),
        board.nonempty_rows().len()
    );

    // 6) 稀疏索引：行掩码（每行 32 位）与平面汇总（每平面 1 位）。
    //    掩码层让内核工作量从「正比于 32768 个体素」变为「正比于实际内容」。
    let row0 = board.row_mask(0); // (y=0, z=0) 行：x 为偶数处置位
    let planes = board.plane_summary();
    println!("[6] 行掩码(0)={row0:#034b}");
    println!("    平面汇总={planes:#032b}（32 个平面全非空）");
    assert_eq!(row0.count_ones(), 16, "y=0 行有 16 个 DIRT");
    assert_eq!(planes, 0xFFFF_FFFF, "棋盘每平面都有内容");

    // 7) 槽位表：符号 → 槽位（发射表按槽位索引，见 shape_showcase 示例）
    let slots = board.slots();
    println!(
        "[7] 槽位表: len={} DIRT 槽位={:?}",
        slots.len(),
        slots.slot_of(DIRT)
    );
}
