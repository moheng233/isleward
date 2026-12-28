// Adapted by Isleward from Rapier b0f27467, src/utils/angular_inertia_ops.rs (Apache-2.0, see LICENSE-RAPIER).
use crate::solver::kernel::math::SimdReal;

use crate::solver::kernel::math::{Real, Vector};

use parry3d_f64::utils::SdpMatrix3;

pub trait AngularInertiaOps<N>: Copy + core::fmt::Debug + Default {
    type AngVector;
    fn transform_vector(&self, pt: Self::AngVector) -> Self::AngVector;
}

impl AngularInertiaOps<Real> for SdpMatrix3<Real> {
    type AngVector = Vector;

    fn transform_vector(&self, v: Vector) -> Vector {
        let x = self.m11 * v.x + self.m12 * v.y + self.m13 * v.z;
        let y = self.m12 * v.x + self.m22 * v.y + self.m23 * v.z;
        let z = self.m13 * v.x + self.m23 * v.y + self.m33 * v.z;
        Vector::new(x, y, z)
    }
}

impl AngularInertiaOps<SimdReal> for parry3d_f64::utils::SdpMatrix3<SimdReal> {
    type AngVector = nalgebra::Vector3<SimdReal>;

    #[inline]
    fn transform_vector(&self, v: nalgebra::Vector3<SimdReal>) -> nalgebra::Vector3<SimdReal> {
        let x = self.m11 * v.x + self.m12 * v.y + self.m13 * v.z;
        let y = self.m12 * v.x + self.m22 * v.y + self.m23 * v.z;
        let z = self.m13 * v.x + self.m23 * v.y + self.m33 * v.z;
        nalgebra::Vector3::new(x, y, z)
    }
}
