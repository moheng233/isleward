//! 内置组件（DESIGN.md §4.0）：`Transform` / `Velocity` / `Camera`。

use glam::{Mat4, Quat, Vec3};

/// 变换组件（glam）。
///
/// 位置 + 四元数旋转 + 缩放。`bootstarp_net` 的复制版本将另加量化差分。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Transform {
    /// 位置。
    pub position: Vec3,
    /// 旋转（四元数）。
    pub rotation: Quat,
    /// 缩放。
    pub scale: Vec3,
}

impl Default for Transform {
    fn default() -> Self {
        Transform {
            position: Vec3::ZERO,
            rotation: Quat::IDENTITY,
            scale: Vec3::ONE,
        }
    }
}

impl Transform {
    /// 从位置构造（单位旋转、单位缩放）。
    pub fn from_position(position: Vec3) -> Self {
        Transform {
            position,
            ..Default::default()
        }
    }

    /// 计算模型矩阵。
    pub fn matrix(&self) -> Mat4 {
        Mat4::from_scale_rotation_translation(self.scale, self.rotation, self.position)
    }

    /// 平移。
    pub fn translate(&mut self, delta: Vec3) {
        self.position += delta;
    }

    /// 前向向量（-Z 为前，右手系）。
    pub fn forward(&self) -> Vec3 {
        self.rotation * Vec3::NEG_Z
    }

    /// 上向量。
    pub fn up(&self) -> Vec3 {
        self.rotation * Vec3::Y
    }

    /// 右向量。
    pub fn right(&self) -> Vec3 {
        self.rotation * Vec3::X
    }
}

/// 速度组件：线速度 + 角速度（供插值外推与预测初值）。
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Velocity {
    /// 线速度（m/s）。
    pub linvel: Vec3,
    /// 角速度（rad/s）。
    pub angvel: Vec3,
}

impl Velocity {
    /// 仅线速度。
    pub fn linear(linvel: Vec3) -> Self {
        Velocity {
            linvel,
            angvel: Vec3::ZERO,
        }
    }
}

/// 相机组件。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Camera {
    /// 垂直视场角（弧度）。
    pub fov_y: f32,
    /// 近裁剪面。
    pub near: f32,
    /// 远裁剪面。
    pub far: f32,
    /// 宽高比（通常由渲染侧每帧更新）。
    pub aspect: f32,
}

impl Default for Camera {
    fn default() -> Self {
        Camera {
            fov_y: std::f32::consts::FRAC_PI_4,
            near: 0.1,
            far: 1000.0,
            aspect: 16.0 / 9.0,
        }
    }
}

impl Camera {
    /// 投影矩阵（右手系，深度 [0,1]，适配 wgpu）。
    pub fn projection(&self) -> Mat4 {
        // wgpu 深度范围 [0,1]，与 DirectX 一致（glam 0.33 新 API）。
        glam::camera::rh::proj::directx::perspective(self.fov_y, self.aspect, self.near, self.far)
    }

    /// 视图矩阵（由 Transform 计算）。
    pub fn view(&self, transform: &Transform) -> Mat4 {
        let eye = transform.position;
        let center = eye + transform.forward();
        glam::camera::rh::view::look_at_mat4(eye, center, transform.up())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transform_matrix_identity() {
        let t = Transform::default();
        assert_eq!(t.matrix(), Mat4::IDENTITY);
    }

    #[test]
    fn camera_projection_finite() {
        let c = Camera::default();
        let p = c.projection();
        assert!(p.to_cols_array().iter().all(|x| x.is_finite()));
    }
}
