//! # 直存形态（`dense`）
//!
//! 直存区块：**两次池化分配**的内容容器。
//!
//! ```text
//! ┌─ 元数据组（约 10 KiB，一次小对象分配）────────────┐
//! │  ① 块头：版本戳 · 占据体素计数 · 标志位（header）    │
//! │  ② 符号槽位表（≤32 项）（slots）                   │
//! │  ③ 配对发射表（≤3 KiB）（emission）                │
//! │  ④ 行掩码层（4 KiB）+ 平面汇总 + 非空行列表（mask） │
//! └──────────────────────────────────────────────────┘
//!         ↕ 引用关系（非内存相邻）
//! ┌─ 主体（64 KiB，64 B 对齐）（body）─────────────────┐
//! │  符号数组：32 平面 × 32 行 × 32 体素，u16/体素     │
//! │  行主序 x 最快，offset = x + 32·(y + 32·z)         │
//! └──────────────────────────────────────────────────┘
//! ```
//!
//! 各文件职责（模块源码布局，内部模块为私有实现）：
//!
//! - `body`：主体（对齐 64 KiB 符号流），纯流式布局。
//! - `header`：块头（版本戳 · 占据计数 · 标志位）。
//! - `slots`：符号槽位表（原始符号 → 块内槽位编号，派生缓存）。
//! - `mask`：行掩码层（4 KiB 行掩码 + 平面汇总 + 非空行列表）。
//! - `emission`：配对发射表（槽位×槽位×轴 → 6 位面掩码，3 KiB 常驻 L1）。
//! - `chunk`：`Chunk` 装配——主体 + 元数据组 + 编辑事务内部通道。
//! - `edit`：COW 编辑事务（复制—修改—发布）。
//!
//! 生命周期（区域表与对象池编排，本模块之外）：诞生走两次池化分配
//! （主体池 / 小元数据池，回收不清零）；编辑走"每块每事务至多一次复制"；
//! 空块不以对象形态存在；引用计数归零自动回收。区块**无坐标、无锁**。

mod body;
mod chunk;
mod edit;
mod emission;
mod header;
mod mask;
mod slots;

pub use body::BodyStorage;
pub use chunk::Chunk;
pub use edit::{ChunkEdit, EditError};
pub use emission::EmissionTable;
pub use header::ChunkHeader;
pub use mask::{NonEmptyRows, RowMaskLayer};
pub use slots::{SymbolTable, TableFull};
