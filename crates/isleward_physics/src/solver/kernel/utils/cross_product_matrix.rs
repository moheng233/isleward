// Adapted by Isleward from Rapier b0f27467, src/utils/cross_product_matrix.rs (Apache-2.0, see LICENSE-RAPIER).
use crate::solver::kernel::math::Matrix;

use crate::solver::kernel::math::Vector;

use crate::solver::kernel::utils::SimdRealCopy;

use nalgebra::{Matrix3, Vector3};

pub trait CrossProductMatrix: Sized {
    type CrossMat;
    fn gcross_matrix(self) -> Self::CrossMat;
}

impl<N: SimdRealCopy> CrossProductMatrix for Vector3<N> {
    type CrossMat = Matrix3<N>;

    #[inline]
    #[rustfmt::skip]
    fn gcross_matrix(self) -> Self::CrossMat {
        Matrix3::new(
            N::zero(), -self.z, self.y,
            self.z, N::zero(), -self.x,
            -self.y, self.x, N::zero(),
        )
    }
}

impl CrossProductMatrix for Vector {
    type CrossMat = Matrix;

    #[inline]
    #[rustfmt::skip]
    fn gcross_matrix(self) -> Self::CrossMat {
        Matrix::from_cols(
            Vector::new(0.0, self.z, -self.y),
            Vector::new(-self.z, 0.0, self.x),
            Vector::new(self.y, -self.x, 0.0),
        )
    }
}
