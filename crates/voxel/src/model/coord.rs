//! 模型层坐标系统：三维有符号整数坐标、内容 AABB、区域键编码与哈希。
//!
//! 模型层使用**实体局部坐标**（带符号，`i32`），由三个语境共享同一个
//! 类型（[`I3`] = `glam::IVec3`），含义由调用处文档区分：
//!
//! | 语境 | 含义 | 换算 |
//! |---|---|---|
//! | 体素坐标 | 实体局部体素网格点 | 无 |
//! | 区块坐标 | 体素 ÷ 32（算术右移 5，floor 语义） | `v.block()` |
//! | 区域坐标 | 区块 ÷ 8（算术右移 3），1 区域 = 8³ 区块 = 512 槽 | `b.region()` |
//!
//! 负坐标用补码位运算正确处理：算术右移即 floor 除法，按位与即取模
//! （`-1 & 31 == 31`），因此**全程无分支、无比较、纯位运算**。
//!
//! 坐标类型直接使用 [`glam::IVec3`]（本项目坐标向量的事实标准），仅通过
//! [`I3Ops`] 扩展 trait 补充体素↔区块↔区域换算（glam 外部类型无法添加
//! 固有方法，扩展 trait 是唯一途径）。

use core::hash::{BuildHasherDefault, Hasher};
use std::collections::HashMap;

use crate::{BLOCK_SIZE, STORAGE_REGION_BLOCKS_AXIS, STORAGE_REGION_SHIFT};

pub use glam::IVec3 as I3;

/// 体素↔区块↔区域换算与逐轴比较的扩展方法（glam 类型不能加固有方法）。
///
/// 换算全部基于 glam 的逐分量位移/按位与运算（`IVec3 >> IVec3`、`& IVec3`），
/// 对负数保持算术右移（floor）与补码取模语义。
pub trait I3Ops {
    /// 体素坐标 → 区块坐标（负数即 floor）。
    fn block(self) -> Self;
    /// 体素坐标 → 区块内偏移（负数得到补码取模 [0, [`BLOCK_SIZE`]-1]）。
    fn in_block(self) -> Self;
    /// 区块坐标 → 存储层 [`RegionKey`] 坐标（固定每轴 8 区块）。
    ///
    /// 不等同于随渲染 profile 变化的区域换算；见模块级 "分层换算" 说明。
    fn region(self) -> Self;
    /// 区块坐标 → 存储层 [`RegionKey`] 内偏移（固定每轴 8 区块）。
    fn in_region(self) -> Self;
    /// 逐轴 `<`（全部分量严格小于）。
    fn lt_axis(self, o: Self) -> bool;
}

impl I3Ops for I3 {
    #[inline]
    fn block(self) -> Self {
        // 区块尺寸固定为 32³，与渲染 profile 无关（各 profile 的 BLOCK_SHIFT
        // 恒为 5，见 consts 编译期断言）。
        self >> Self::splat(crate::BLOCK_SHIFT as i32)
    }

    #[inline]
    fn in_block(self) -> Self {
        self & Self::splat(BLOCK_SIZE as i32 - 1)
    }

    #[inline]
    fn region(self) -> Self {
        self >> Self::splat(STORAGE_REGION_SHIFT as i32)
    }

    #[inline]
    fn in_region(self) -> Self {
        self & Self::splat(STORAGE_REGION_BLOCKS_AXIS as i32 - 1)
    }

    #[inline]
    fn lt_axis(self, o: Self) -> bool {
        self.x < o.x && self.y < o.y && self.z < o.z
    }
}

// ---------------------------------------------------------------------------
// 内容 AABB（含边界，体素坐标）
// ---------------------------------------------------------------------------

/// 轴对齐包围盒，**边界含**（`min`/`max` 均为有效体素）。
///
/// `min > max`（任一轴）表示空盒，见 [`Aabb::is_empty`]。
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct Aabb {
    /// 最小角（含）。
    pub min: I3,
    /// 最大角（含）。
    pub max: I3,
}

impl Aabb {
    /// 空盒（无内容）。
    pub const EMPTY: Aabb = Aabb {
        min: I3::splat(1),
        max: I3::splat(0),
    };

    /// 单点盒。
    #[inline]
    pub const fn point(p: I3) -> Self {
        Self { min: p, max: p }
    }

    /// 是否空盒（任一轴 `min > max`）。
    #[inline]
    pub const fn is_empty(self) -> bool {
        self.min.x > self.max.x || self.min.y > self.max.y || self.min.z > self.max.z
    }

    /// 与另一盒的并集；空盒参与时返回对方。
    #[inline]
    pub fn union(self, o: Self) -> Self {
        if self.is_empty() {
            return o;
        }
        if o.is_empty() {
            return self;
        }
        Self {
            min: self.min.min(o.min),
            max: self.max.max(o.max),
        }
    }

    /// 是否包含点。
    #[inline]
    pub fn contains(self, p: I3) -> bool {
        p.cmpge(self.min).all() && p.cmple(self.max).all()
    }

    /// 每轴跨度（`max - min`，含边界时 +1 由调用方处理）。
    #[inline]
    pub const fn span(self) -> I3 {
        I3::new(
            self.max.x - self.min.x,
            self.max.y - self.min.y,
            self.max.z - self.min.z,
        )
    }

    /// 自身是否**触及** `o` 的边界（任一轴）。
    ///
    /// 用于 AABB 收缩判定：删除只发生在边界内部时盒不变；删除触碰边界
    /// 才需要全量重算。
    #[inline]
    pub const fn touches_boundary(self, o: Self) -> bool {
        self.min.x <= o.min.x
            || self.min.y <= o.min.y
            || self.min.z <= o.min.z
            || self.max.x >= o.max.x
            || self.max.y >= o.max.y
            || self.max.z >= o.max.z
    }
}

// ---------------------------------------------------------------------------
// 区域键编码（每轴 21 位打包进 u64）+ 乘法混合哈希
// ---------------------------------------------------------------------------

/// 每轴键位段宽度（21 位）。
pub(crate) const KEY_BITS: u32 = 21;
/// 每轴位段掩码。
pub(crate) const KEY_MASK: u64 = (1 << KEY_BITS) - 1;
/// 偏置：把 ±2^20 的坐标映射到 [0, 2^21)（2^20 × 32 m ≈ ±33 km 实体局部空间）。
const KEY_BIAS: i64 = 1 << (KEY_BITS - 1);

/// 三维坐标打包进 `u64`（每轴 21 位，偏置编码，低位为 z）。
///
/// 同时服务区域键（区域坐标）与事务簿记键（区块坐标）；位段设计为将来
/// 加"域级"（三层树）预留了扩展空间（见设计报告 §3.2）。
#[inline]
pub(crate) const fn pack3(x: i32, y: i32, z: i32) -> u64 {
    let px = ((x as i64 + KEY_BIAS) as u64) & KEY_MASK;
    let py = ((y as i64 + KEY_BIAS) as u64) & KEY_MASK;
    let pz = ((z as i64 + KEY_BIAS) as u64) & KEY_MASK;
    (px << (KEY_BITS * 2)) | (py << KEY_BITS) | pz
}

/// 解包 [`pack3`] 的编码。
#[inline]
pub(crate) const fn unpack3(k: u64) -> I3 {
    let x = ((k >> (KEY_BITS * 2)) & KEY_MASK) as i64 - KEY_BIAS;
    let y = ((k >> KEY_BITS) & KEY_MASK) as i64 - KEY_BIAS;
    let z = (k & KEY_MASK) as i64 - KEY_BIAS;
    I3::new(x as i32, y as i32, z as i32)
}

/// 乘法混合哈希（splitmix64 的雪崩阶段）。
///
/// 把 21 位 × 3 的稀疏键扩散到整个 `u64` 位空间，保证高熵喂给开放寻址
/// 哈希表（设计报告 §3.1：哈希只发生在区域级，粒度粗到可以忽略）。
#[inline]
pub(crate) const fn mix(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// 区域键：区域坐标的 64 位打包（`I3` → [`RegionKey::encode`]，零成本透明）。
///
/// `HashMap` 的键；哈希由 [`MixHasher`] 完成（确定性、无随机种子，
/// 利于存档/网络序列化与结果复现）。
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct RegionKey(u64);

impl RegionKey {
    /// 编码（区域坐标 → 键）。
    #[inline]
    pub const fn encode(c: I3) -> Self {
        Self(pack3(c.x, c.y, c.z))
    }

    /// 解码（键 → 区域坐标）。
    #[inline]
    pub const fn decode(self) -> I3 {
        unpack3(self.0)
    }

    /// 底层打包值。
    #[inline]
    pub const fn raw(self) -> u64 {
        self.0
    }
}

/// 确定性整数哈希器：把 `u64` 键经 [`mix`] 雪崩后直接作为哈希值。
///
/// 与 `RegionKey`/区块键配合，`HashMap` 查找为一次乘法混合 + 开放寻址，
/// 无 SipHash 开销（设计报告 §3.1"哈希只发生在区域级"的实现面）。
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct MixHasher(u64);

impl Hasher for MixHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        // 兜底路径（整数键不走这里）；FNV-1a 折叠后混合。
        let mut h = 0xCBF2_9CE4_8422_2325u64;
        for &b in bytes {
            h = (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01B3);
        }
        self.0 = mix(h);
    }

    #[inline]
    fn write_u64(&mut self, n: u64) {
        self.0 = mix(n);
    }
}

/// 区域表专用哈希映射（`MixHasher` 确定性）。
pub(crate) type RegionMap<V> = HashMap<RegionKey, V, BuildHasherDefault<MixHasher>>;

/// 构造空区域表。
pub(crate) fn new_region_map<V>() -> RegionMap<V> {
    RegionMap::with_hasher(BuildHasherDefault::default())
}

// ---------------------------------------------------------------------------
// 单元测试
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn negative_floor_shift_semantics() {
        // 算术右移即 floor 除法；& 31 / & 7 即补码取模。
        assert_eq!(I3::new(-1, -32, -33).block(), I3::new(-1, -1, -2));
        assert_eq!(I3::new(-1, -33, 31).in_block(), I3::new(31, 31, 31));
        assert_eq!(I3::new(-1, -8, -9).region(), I3::new(-1, -1, -2));
        assert_eq!(I3::new(-1, 7, 8).in_region(), I3::new(7, 7, 0));
        // 块内偏移与区块坐标回环。
        let v = I3::new(-12345, 6789, -1);
        let (b, l) = (v.block(), v.in_block());
        assert_eq!(b * BLOCK_SIZE as i32 + l, v);
    }

    #[test]
    fn default_region_profile_matches_storage_region_coordinates() {
        use crate::DefaultRegionProfile as Profile;
        use crate::RegionProfile;

        assert_eq!(
            <Profile as RegionProfile>::BLOCKS_AXIS,
            STORAGE_REGION_BLOCKS_AXIS
        );
        assert_eq!(<Profile as RegionProfile>::VOXELS_AXIS, 256);
        assert_eq!(<Profile as RegionProfile>::BLOCK_SHIFT, 5);
        assert_eq!(<Profile as RegionProfile>::REGION_SHIFT, 3);
        assert_eq!(STORAGE_REGION_SHIFT, 3);

        for block in [I3::ZERO, I3::new(7, -8, 15), I3::new(-1, -9, -16)] {
            assert_eq!(
                block.region(),
                block >> I3::splat(<Profile as RegionProfile>::REGION_SHIFT as i32),
                "区块 {block:?} 的默认 profile 区域换算不一致"
            );
            assert_eq!(
                block.in_region(),
                block & I3::splat(<Profile as RegionProfile>::BLOCKS_AXIS as i32 - 1),
                "区块 {block:?} 的默认 profile 区域内偏移不一致"
            );
        }
    }

    /// 四个渲染 profile（32³/64³/128³/256³）的编译期常量断言。
    #[test]
    fn all_region_profiles_have_expected_constants() {
        use crate::{Profile1, Profile2, Profile4, Profile8, RegionProfile};

        assert_eq!(<Profile1 as RegionProfile>::BLOCKS_AXIS, 1);
        assert_eq!(<Profile1 as RegionProfile>::VOXELS_AXIS, 32);
        assert_eq!(<Profile1 as RegionProfile>::BLOCK_SHIFT, 5);
        assert_eq!(<Profile1 as RegionProfile>::REGION_SHIFT, 0);

        assert_eq!(<Profile2 as RegionProfile>::BLOCKS_AXIS, 2);
        assert_eq!(<Profile2 as RegionProfile>::VOXELS_AXIS, 64);
        assert_eq!(<Profile2 as RegionProfile>::BLOCK_SHIFT, 5);
        assert_eq!(<Profile2 as RegionProfile>::REGION_SHIFT, 1);

        assert_eq!(<Profile4 as RegionProfile>::BLOCKS_AXIS, 4);
        assert_eq!(<Profile4 as RegionProfile>::VOXELS_AXIS, 128);
        assert_eq!(<Profile4 as RegionProfile>::BLOCK_SHIFT, 5);
        assert_eq!(<Profile4 as RegionProfile>::REGION_SHIFT, 2);

        assert_eq!(<Profile8 as RegionProfile>::BLOCKS_AXIS, 8);
        assert_eq!(<Profile8 as RegionProfile>::VOXELS_AXIS, 256);
        assert_eq!(<Profile8 as RegionProfile>::BLOCK_SHIFT, 5);
        assert_eq!(<Profile8 as RegionProfile>::REGION_SHIFT, 3);

        // 区块换算与 profile 无关：任何 profile 的 BLOCK_SHIFT 都等于
        // crate::BLOCK_SHIFT（= 5），block() 用 crate::BLOCK_SHIFT 而非
        // 绑定默认 profile。
        for shift in [
            <Profile1 as RegionProfile>::BLOCK_SHIFT,
            <Profile2 as RegionProfile>::BLOCK_SHIFT,
            <Profile4 as RegionProfile>::BLOCK_SHIFT,
            <Profile8 as RegionProfile>::BLOCK_SHIFT,
        ] {
            assert_eq!(shift, crate::BLOCK_SHIFT);
        }
    }

    #[test]
    fn region_key_roundtrip() {
        for c in [I3::ZERO, I3::new(-1, 0, 0), I3::new(12345, -678, 42)] {
            let k = RegionKey::encode(c);
            assert_eq!(k.decode(), c, "区域键回环失败");
        }
        // 极端范围（±2^20 - 1 区域）。
        let far = I3::new((1 << 20) - 1, -(1 << 20) + 1, 0);
        assert_eq!(RegionKey::encode(far).decode(), far);
    }

    #[test]
    fn pack3_roundtrip_at_bounds() {
        // 合法范围 ±(2^20 - 1)（偏置 2^20 的 21 位编码）。
        let hi = (1 << 20) - 1;
        let lo = -(1 << 20) + 1;
        for v in [i32::MIN >> 12, i32::MAX >> 12, -1, 0, 1, hi, lo] {
            let p = pack3(v, -v, v);
            assert_eq!(unpack3(p), I3::new(v, -v, v));
        }
    }

    #[test]
    fn aabb_union_and_touches() {
        let a = Aabb::point(I3::new(0, 0, 0));
        let b = Aabb::point(I3::new(10, 10, 10));
        let u = a.union(b);
        assert_eq!(
            u,
            Aabb {
                min: I3::ZERO,
                max: I3::new(10, 10, 10)
            }
        );
        assert!(u.contains(I3::new(5, 5, 5)));
        assert!(!u.contains(I3::new(11, 5, 5)));
        // 内部点不触碰边界。
        let inner = Aabb {
            min: I3::new(1, 1, 1),
            max: I3::new(9, 9, 9),
        };
        assert!(!inner.touches_boundary(u));
        // 边界点触碰。
        let on_edge = Aabb::point(I3::new(0, 5, 5));
        assert!(on_edge.touches_boundary(u));
        // 空盒 union 返回对方。
        assert_eq!(Aabb::EMPTY.union(a), a);
    }

    #[test]
    fn mix_is_deterministic_and_diffuses() {
        let h1 = mix(RegionKey::encode(I3::new(1, 2, 3)).raw());
        let h2 = mix(RegionKey::encode(I3::new(1, 2, 3)).raw());
        assert_eq!(h1, h2, "哈希必须确定性");
        let h3 = mix(RegionKey::encode(I3::new(1, 2, 4)).raw());
        assert_ne!(h1, h3, "相邻键应扩散");
        // 高 32 位与低 32 位都应有熵（雪崩）。
        assert_ne!(h1 >> 32, 0);
        assert_ne!(h1 & 0xFFFF_FFFF, 0);
    }
}
