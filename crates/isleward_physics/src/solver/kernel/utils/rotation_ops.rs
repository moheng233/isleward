// Adapted by Isleward from Rapier b0f27467, src/utils/rotation_ops.rs (Apache-2.0, see LICENSE-RAPIER).
use crate::solver::kernel::math::Mat3;
use crate::solver::kernel::math::SimdReal;
use crate::solver::kernel::math::{Matrix, Real, Rotation, Vector};

use crate::solver::kernel::utils::CrossProductMatrix;
use crate::solver::kernel::utils::ScalarType;
use core::fmt::Debug;
use core::ops::Mul;

use nalgebra::{Matrix3, UnitQuaternion};

pub trait RotationOps<N: ScalarType>:
    Copy + Debug + Mul<N::Rotation, Output = N::Rotation> + Mul<N::Vector, Output = N::Vector>
{
    fn to_mat(self) -> N::Matrix;
    fn inverse(self) -> Self;
    fn diff_conj1_2(&self, rhs: &Self) -> N::Matrix;
    fn diff_conj1_2_tr(&self, rhs: &Self) -> N::Matrix;
    fn dot(&self, rhs: &Self) -> N;
    fn imag(&self) -> N::Vector;
    fn real(&self) -> N;
    fn mul_assign_unchecked(&mut self, rhs: N);
}

impl RotationOps<SimdReal> for UnitQuaternion<SimdReal> {
    #[inline]
    fn to_mat(self) -> nalgebra::Matrix3<SimdReal> {
        self.to_rotation_matrix().into_inner()
    }

    #[inline]
    fn inverse(self) -> Self {
        self.conjugate()
    }

    #[inline]
    fn diff_conj1_2(&self, rhs: &Self) -> Matrix3<SimdReal> {
        use nalgebra::SimdValue;
        let half = SimdReal::splat(0.5);
        let v1 = self.imag();
        let v2 = rhs.imag();
        let w1 = self.w;
        let w2 = rhs.w;

        // TODO: this can probably be optimized a lot by unrolling the ops.
        (v1 * v2.transpose() + Matrix3::from_diagonal_element(w1 * w2)
            - (v1 * w2 + v2 * w1).cross_matrix()
            + v1.cross_matrix() * v2.cross_matrix())
            * half
    }

    #[inline]
    fn diff_conj1_2_tr(&self, rhs: &Self) -> Matrix3<SimdReal> {
        self.diff_conj1_2(rhs).transpose()
    }

    #[inline]
    fn dot(&self, rhs: &Self) -> SimdReal {
        self.coords.dot(&rhs.coords)
    }

    #[inline]
    fn imag(&self) -> nalgebra::Vector3<SimdReal> {
        (**self).imag()
    }

    #[inline]
    fn real(&self) -> SimdReal {
        self.w
    }

    #[inline]
    fn mul_assign_unchecked(&mut self, rhs: SimdReal) {
        *self.as_mut_unchecked() *= rhs;
    }
}

impl RotationOps<Real> for Rotation {
    #[inline]
    fn to_mat(self) -> Mat3 {
        Matrix::from_quat(self)
    }

    #[inline]
    fn inverse(self) -> Self {
        self.inverse()
    }

    fn diff_conj1_2(&self, rhs: &Self) -> Mat3 {
        use parry3d_f64::math::VectorExt;

        let half = 0.5;
        let v1 = self.xyz();
        let v2 = rhs.xyz();
        let w1 = self.w;
        let w2 = rhs.w;

        // TODO: this can probably be optimized a lot by unrolling the ops.
        (v1.kronecker(v2) + Matrix::from_diagonal(Vector::splat(w1 * w2))
            - (v1 * w2 + v2 * w1).gcross_matrix()
            + v1.gcross_matrix() * v2.gcross_matrix())
            * half
    }

    #[inline]
    fn diff_conj1_2_tr(&self, rhs: &Self) -> Mat3 {
        self.diff_conj1_2(rhs).transpose()
    }

    #[inline]
    fn dot(&self, rhs: &Self) -> Real {
        (*self).dot(*rhs)
    }

    #[inline]
    fn imag(&self) -> Vector {
        self.xyz()
    }

    #[inline]
    fn real(&self) -> Real {
        self.w
    }

    #[inline]
    fn mul_assign_unchecked(&mut self, rhs: Real) {
        *self *= rhs;
    }
}
