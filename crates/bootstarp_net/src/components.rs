//! 内置通用组件（DESIGN.md §5.4 / §9.5 / §16 通用组件决策）。
//!
//! `bootstarp_net` 内置开箱即用的复制组件与标记组件：
//!
//! - 复制数据：`Transform` / `Velocity`（经量化差分压缩，§10）。
//! - 标记：`ClientControlled`（客户端权威移动）/ `Anchored`（锚定载具）/ `Interpolated`（快照插值）。
//! - 物理句柄：`RigidBodyHandle` / `ColliderHandle` **不复制**，纯本地（§9.3）。
//!
//! 游戏特定组件（血量/背包/方块交互…）放游戏 crate，经协议注册入口追加（§13）。

use glam::{Quat, Vec3};

/// 复制的变换组件（玩家与载具共用，§9.5）。
///
/// 位置 + 四元数旋转。字段经量化差分压缩（§10 量化模块处理位姿打包）。
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct NetTransform {
    /// 位置。
    pub position: Vec3,
    /// 旋转四元数。
    pub rotation: Quat,
}

impl NetTransform {
    /// 从位置构造（单位旋转）。
    pub fn from_position(position: Vec3) -> Self {
        NetTransform {
            position,
            rotation: Quat::IDENTITY,
        }
    }
}

/// 复制的速度组件（供插值外推与预测初值，§9.5）。
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct NetVelocity {
    /// 线速度（m/s）。
    pub linvel: Vec3,
    /// 角速度（rad/s）。
    pub angvel: Vec3,
}

/// 锚定关系：角色在载具上时复制（§9.2）。
///
/// `{bodyId, localPos, localRot}`——锚定角色同步免费：船动乘客自动跟随，
/// 只在走动时发局部坐标增量，永不出现船与乘客不同步的抖动（刚性绑定）。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Anchored {
    /// 承载载具的 NetId（实际承载刚体所在实体；空间实体嵌套时指向子实体）。
    pub body: crate::netid::NetId,
    /// 载具局部坐标位置。
    pub local_pos: Vec3,
    /// 载具局部朝向。
    pub local_rot: Quat,
}

/// 客户端权威移动标记：有此组件的实体由本地客户端权威驱动（§5.3 / §8.2）。
#[derive(Debug, Clone, Copy, Default)]
pub struct ClientControlled;

/// 快照插值标记：未被操控实体，按服务器快照插值渲染（§8.3）。
#[derive(Debug, Clone, Copy, Default)]
pub struct Interpolated;

/// rapier 刚体句柄（**不复制**，纯本地，§9.3 / §9.5）。
///
/// 服务器与客户端各自维护 rapier world，句柄只在各自端有意义。
/// 泛型于句柄类型，避免 bootstarp_net 直接依赖 rapier（游戏 crate 用 rapier 类型实例化）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RigidBodyHandle<H>(pub H);

/// rapier 碰撞体句柄（**不复制**，纯本地）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ColliderHandle<H>(pub H);
