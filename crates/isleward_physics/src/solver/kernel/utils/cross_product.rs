// Adapted by Isleward from Rapier b0f27467, src/utils/cross_product.rs (Apache-2.0, see LICENSE-RAPIER).
use crate::solver::kernel::math::Vector;
use nalgebra::Vector3;
use simba::simd::SimdRealField;

pub trait CrossProduct<Rhs>: Sized {
    type Result;
    fn gcross(&self, rhs: Rhs) -> Self::Result;
}

impl<T: SimdRealField + Copy> CrossProduct<Vector3<T>> for Vector3<T> {
    type Result = Self;

    fn gcross(&self, rhs: Vector3<T>) -> Self::Result {
        self.cross(&rhs)
    }
}

impl CrossProduct<Vector> for Vector {
    type Result = Vector;

    fn gcross(&self, rhs: Vector) -> Self::Result {
        self.cross(rhs)
    }
}
