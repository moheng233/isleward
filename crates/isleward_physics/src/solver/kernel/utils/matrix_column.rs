// Adapted by Isleward from Rapier b0f27467, src/utils/matrix_column.rs (Apache-2.0, see LICENSE-RAPIER).
use crate::solver::kernel::math::{Matrix, Vector};

use nalgebra::Scalar;

pub trait MatrixColumn {
    type Column;
    fn column(&self, i: usize) -> Self::Column;
}

impl<T: Copy> MatrixColumn for [T; 2] {
    type Column = T;
    fn column(&self, i: usize) -> Self::Column {
        self[i]
    }
}

impl MatrixColumn for Matrix {
    type Column = Vector;
    #[inline]
    fn column(&self, i: usize) -> Self::Column {
        self.col(i)
    }
}

impl<T: Scalar> MatrixColumn for nalgebra::Matrix3<T> {
    type Column = nalgebra::Vector3<T>;
    #[inline]
    fn column(&self, i: usize) -> Self::Column {
        self.column(i).into_owned()
    }
}

impl<T: Scalar> MatrixColumn for nalgebra::Matrix2<T> {
    type Column = nalgebra::Vector2<T>;
    #[inline]
    fn column(&self, i: usize) -> Self::Column {
        self.column(i).into_owned()
    }
}
