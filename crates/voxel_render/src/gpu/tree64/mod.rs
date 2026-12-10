//! M1 的单实体不透明诊断切片，不是最终 V-Buffer、树驻留调度器或网格 fallback。
//! [`TreeImage`] 独立从只读体素快照编译；[`TreeArena`] 预分配并追加不可变镜像。
//! 相机/刚体变换只影响 draw，不重建树。每个实例在 GPU 按根号及子路径取盒。
//!
//! Sector/Node/Brick 都在同一实体的有符号整数格中：256→64→16→4，分支按
//! `x + 4*y + 16*z` 排列，掩码为零的子项不存在。只有整个子域都是同一完整方块符号
//! 才能折叠成实心代理；均一材质的斜面阵列仍需真实混合砖。片元只在实例的砖内
//! DDA，不走全场射线；轴面按接触形状扣掉重叠，角形是两平面交集或并集。
//!
//! 本切片用 0.125 m 格、透视 Reverse-Z (0.025 m, 2048 m)、单样本像素中心，
//! 深度清零、严格 Greater。精确共享边由屏幕向右、再向下的符号微扰决定归属，
//! 不移动采样点。几何深度与硬件三角形栅格吸附/插值是两种观测，诊断测试分别保留
//! MeshCell、树和独立 f64 几何三条路径，不把原网格的硬件误差归零。

mod draw;
mod image;

pub use draw::{DiagnosticTarget, ResidentTree, TreeArena, TreeDraw, TreeView};
pub use image::{ArenaBytes, ArenaKind, ImageStats, TreeError, TreeImage};

#[cfg(test)]
mod tests;
