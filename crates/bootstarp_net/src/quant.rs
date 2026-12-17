//! 量化属性与打包位姿（DESIGN.md §10）。
//!
//! 自研紧凑数值表示替代裸 `f32`：位置 → fixed-point i32（毫米精度），
//! 旋转 → 16bit 归一化四元数分量（smallest-three 未采用，v1 全分量 16bit），
//! 多轴状态打包同步（一个脏位覆盖全轴，避免部分更新）。
//! 典型位置从 128bit/tick 降到几十 bit/tick。

use glam::{Quat, Vec3};

/// 位置量化精度：1 unit = 1/1024 m（约毫米级，范围 ±2^21 m ≈ ±2000 km）。
pub const POSITION_SCALE: f32 = 1024.0;

/// 旋转量化位宽：每分量 i16（-1.0~1.0 → -32767~32767）。
pub const ROTATION_SCALE: f32 = 32767.0;

/// 量化位置（fixed-point i32 × 3，12 字节 vs 原 12 字节 f32 但可差分/varint 压缩）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct QuantizedVec3 {
    /// x 分量（POSITION_SCALE 缩放）。
    pub x: i32,
    /// y 分量。
    pub y: i32,
    /// z 分量。
    pub z: i32,
}

impl QuantizedVec3 {
    /// 量化。
    pub fn quantize(v: Vec3) -> Self {
        QuantizedVec3 {
            x: (v.x * POSITION_SCALE).round() as i32,
            y: (v.y * POSITION_SCALE).round() as i32,
            z: (v.z * POSITION_SCALE).round() as i32,
        }
    }

    /// 反量化。
    pub fn dequantize(self) -> Vec3 {
        Vec3::new(
            self.x as f32 / POSITION_SCALE,
            self.y as f32 / POSITION_SCALE,
            self.z as f32 / POSITION_SCALE,
        )
    }
}

/// 量化旋转（i16 × 4，8 字节 vs 原 16 字节）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct QuantizedQuat {
    /// x 分量。
    pub x: i16,
    /// y 分量。
    pub y: i16,
    /// z 分量。
    pub z: i16,
    /// w 分量。
    pub w: i16,
}

impl QuantizedQuat {
    /// 量化（先归一化，防止漂移）。
    pub fn quantize(q: Quat) -> Self {
        let q = q.normalize();
        QuantizedQuat {
            x: (q.x * ROTATION_SCALE).round() as i16,
            y: (q.y * ROTATION_SCALE).round() as i16,
            z: (q.z * ROTATION_SCALE).round() as i16,
            w: (q.w * ROTATION_SCALE).round() as i16,
        }
    }

    /// 反量化（再归一化消除量化误差）。
    pub fn dequantize(self) -> Quat {
        Quat::from_xyzw(
            self.x as f32 / ROTATION_SCALE,
            self.y as f32 / ROTATION_SCALE,
            self.z as f32 / ROTATION_SCALE,
            self.w as f32 / ROTATION_SCALE,
        )
        .normalize()
    }
}

/// 打包位姿（位置 + 旋转，量化后 20 字节 vs 原 28 字节，且可差分压缩）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PackedPose {
    /// 量化位置。
    pub position: QuantizedVec3,
    /// 量化旋转。
    pub rotation: QuantizedQuat,
}

impl PackedPose {
    /// 从原始位姿打包。
    pub fn pack(position: Vec3, rotation: Quat) -> Self {
        PackedPose {
            position: QuantizedVec3::quantize(position),
            rotation: QuantizedQuat::quantize(rotation),
        }
    }

    /// 解包为原始位姿。
    pub fn unpack(self) -> (Vec3, Quat) {
        (self.position.dequantize(), self.rotation.dequantize())
    }

    /// 与基线逐分量差分（量化差分，§10 快照增量编码）。
    pub fn delta(self, baseline: &PackedPose) -> PackedPoseDelta {
        PackedPoseDelta {
            dx: self.position.x - baseline.position.x,
            dy: self.position.y - baseline.position.y,
            dz: self.position.z - baseline.position.z,
            drx: self.rotation.x - baseline.rotation.x,
            dry: self.rotation.y - baseline.rotation.y,
            drz: self.rotation.z - baseline.rotation.z,
            drw: self.rotation.w - baseline.rotation.w,
        }
    }

    /// 在基线上应用差分。
    pub fn apply_delta(baseline: &PackedPose, delta: &PackedPoseDelta) -> PackedPose {
        PackedPose {
            position: QuantizedVec3 {
                x: baseline.position.x + delta.dx,
                y: baseline.position.y + delta.dy,
                z: baseline.position.z + delta.dz,
            },
            rotation: QuantizedQuat {
                x: baseline.rotation.x + delta.drx,
                y: baseline.rotation.y + delta.dry,
                z: baseline.rotation.z + delta.drz,
                w: baseline.rotation.w + delta.drw,
            },
        }
    }
}

/// 位姿差分（varint 压缩后典型几十 bit）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PackedPoseDelta {
    /// 位置 x 差。
    pub dx: i32,
    /// 位置 y 差。
    pub dy: i32,
    /// 位置 z 差。
    pub dz: i32,
    /// 旋转 x 差。
    pub drx: i16,
    /// 旋转 y 差。
    pub dry: i16,
    /// 旋转 z 差。
    pub drz: i16,
    /// 旋转 w 差。
    pub drw: i16,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn position_roundtrip_millimeter_precision() {
        let v = Vec3::new(1.234, -5.678, 100.001);
        let roundtripped = QuantizedVec3::quantize(v).dequantize();
        assert!(
            (roundtripped - v).length() < 0.002,
            "毫米级精度: {roundtripped:?} vs {v:?}"
        );
    }

    #[test]
    fn quat_roundtrip() {
        let q = Quat::from_euler(glam::EulerRot::XYZ, 0.5, 1.0, -0.3);
        let roundtripped = QuantizedQuat::quantize(q).dequantize();
        let dot: f32 = roundtripped.dot(q).abs();
        assert!(dot > 0.9999, "旋转保真: dot = {dot}");
    }

    #[test]
    fn pose_delta_apply_roundtrip() {
        let a = PackedPose::pack(Vec3::new(0.0, 0.0, 0.0), Quat::IDENTITY);
        let b = PackedPose::pack(Vec3::new(1.0, 2.0, 3.0), Quat::from_rotation_y(1.0));
        let delta = b.delta(&a);
        let reconstructed = PackedPose::apply_delta(&a, &delta);
        assert_eq!(reconstructed, b);
    }
}
