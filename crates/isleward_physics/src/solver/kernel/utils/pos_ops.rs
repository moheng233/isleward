// Adapted by Isleward from Rapier b0f27467, src/utils/pos_ops.rs (Apache-2.0, see LICENSE-RAPIER).
use crate::solver::kernel::math::SimdReal;
use crate::solver::kernel::math::{AngVector, Pose, Real, Rotation, Vector};
use crate::solver::kernel::utils::ScalarType;

pub trait PoseOps<N: ScalarType>: Copy {
    fn rotation(&self) -> N::Rotation;
    fn translation(&self) -> N::Vector;
    fn set_translation(&mut self, tra: N::Vector);
    fn append_translation(&self, translation: N::Vector) -> Self;
    fn append_rotation(&self, axisangle: N::AngVector) -> Self;
}

impl PoseOps<SimdReal> for nalgebra::Isometry3<SimdReal> {
    #[inline]
    fn rotation(&self) -> nalgebra::UnitQuaternion<SimdReal> {
        self.rotation
    }
    #[inline]
    fn translation(&self) -> nalgebra::Vector3<SimdReal> {
        self.translation.vector
    }

    #[inline]
    fn set_translation(&mut self, tra: nalgebra::Vector3<SimdReal>) {
        self.translation.vector = tra;
    }

    #[inline]
    fn append_translation(&self, translation: nalgebra::Vector3<SimdReal>) -> Self {
        nalgebra::Translation3::from(translation) * self
    }

    #[inline]
    fn append_rotation(&self, rotation: nalgebra::Vector3<SimdReal>) -> Self {
        nalgebra::UnitQuaternion::new(rotation) * self
    }
}

impl PoseOps<Real> for Pose {
    #[inline]
    fn rotation(&self) -> Rotation {
        self.rotation
    }
    #[inline]
    fn translation(&self) -> Vector {
        self.translation
    }

    #[inline]
    fn set_translation(&mut self, tra: Vector) {
        self.translation = tra;
    }

    #[inline]
    fn append_translation(&self, translation: Vector) -> Self {
        (*self).append_translation(translation)
    }

    #[inline]
    fn append_rotation(&self, rotation: AngVector) -> Self {
        Rotation::from_scaled_axis(rotation) * *self
    }
}
