use num::Float;
use nalgebra as na;
use crate::backend::LinearAlgebraBackend;

use super::{Vector, ContiguousVector, Matrix, ContiguousMatrix};
use super::{VectorFactory, MatrixFactory, LinearAlgebraicOps};

pub struct NalgebraBackend;

impl<T: Float + Copy> Vector<T> for na::DVector<T>
{
    fn len(&self) -> usize {
        na::DVector::<T>::len(self)
    }

    fn get(&self, index: usize) -> Option<&T> {
        if index >= self.len() {
            None
        } else {
            Some(&self[index])
        }
    }

    fn set(&mut self, index: usize, value: T) -> Option<()> {
        if index >= self.len() {
            return None;
        } else {
            self[index] = value;
            Some(())
        }
    }
}

impl<T: Float + Copy> ContiguousVector<T> for na::DVector<T>
{
    fn as_slice(&self) -> &[T] {
        self.as_slice()
    }

    fn as_mut_slice(&mut self) -> &mut [T] {
        self.as_mut_slice()
    }
}


impl<T: Float + Copy> Matrix<T> for na::DMatrix<T>
{
    fn shape(&self) -> (usize, usize) {
        (self.nrows(), self.ncols())
    }

    fn nrows(&self) -> usize {
        self.nrows()
    }

    fn ncols(&self) -> usize {
        self.ncols()
    }

    fn get(&self, row: usize, col: usize) -> Option<&T> {
        if row >= self.nrows() || col >= self.ncols() {
            return None;
        } else {
            Some(&self[(row, col)])
        }
    }

    fn set(&mut self, row: usize, col: usize, value: T) -> Option<()> {
        if row >= self.nrows() || col >= self.ncols() {
            return None;
        } else {
            self[(row, col)] = value;
            Some(())
        }
    }
}

impl<T: Float + Copy> ContiguousMatrix<T> for na::DMatrix<T>
{
    fn as_slice(&self) -> &[T] {
        self.as_slice()
    }

    fn as_mut_slice(&mut self) -> &mut [T] {
        self.as_mut_slice()
    }
}


impl VectorFactory<f64> for NalgebraBackend {
    type Vector = na::DVector<f64>;

    fn zeros(size: usize) -> Self::Vector {
        na::DVector::zeros(size)
    }

    fn filled(size: usize, value: f64) -> Self::Vector {
        na::DVector::from_element(size, value)
    }
}

impl MatrixFactory<f64> for NalgebraBackend {
    type Matrix = na::DMatrix<f64>;

    fn zeros(rows: usize, cols: usize) -> Self::Matrix {
        na::DMatrix::zeros(rows, cols)
    }

    fn filled(rows: usize, cols: usize, value: f64) -> Self::Matrix {
        na::DMatrix::from_element(rows, cols, value)
    }

    fn identity(size: usize) -> Self::Matrix {
        na::DMatrix::identity(size, size)
    }
}

impl LinearAlgebraicOps<f64> for NalgebraBackend {
    type Vector = na::DVector<f64>;
    type Matrix = na::DMatrix<f64>;

    fn dot(a: &Self::Vector, b: &Self::Vector) -> f64 {
        a.dot(b)
    }

    fn norm(x: &Self::Vector) -> f64 {
        x.norm()
    }

    fn axpy(a: f64, x: &Self::Vector, y: &mut Self::Vector) {
        *y += a * x;
    }

    fn scale(a: f64, x: &mut Self::Vector) {
        *x *= a;
    }

    fn gemv(alpha: f64, beta: f64, a: &Self::Matrix, x: &Self::Vector, y: &mut Self::Vector) {
        y.gemv(alpha, a, x, beta);
    }
}

impl LinearAlgebraBackend<f64> for NalgebraBackend {
    type VecFactory = NalgebraBackend;
    type MatFactory = NalgebraBackend;
}


#[cfg(test)]
mod tests {
    use super::*;
    use na::{DVector, DMatrix};

    #[test]
    fn dot_and_norm() {
        let a = DVector::from_vec(vec![1.0, 2.0, 3.0]);
        let b = DVector::from_vec(vec![4.0, 5.0, 6.0]);

        let dot = NalgebraBackend::dot(&a, &b);
        assert!((dot - 32.0).abs() < 1e-12);

        let norm = NalgebraBackend::norm(&a);
        assert!((norm - (14.0f64).sqrt()).abs() < 1e-12);
    }

    #[test]
    fn axpy_and_scale() {
        let x = DVector::from_vec(vec![1.0, 2.0, 3.0]);
        let mut y = DVector::from_vec(vec![0.0, 0.0, 0.0]);

        NalgebraBackend::axpy(2.0, &x, &mut y);
        assert_eq!(y, DVector::from_vec(vec![2.0, 4.0, 6.0]));

        NalgebraBackend::scale(0.5, &mut y);
        assert_eq!(y, x);
    }

    #[test]
    fn gemv_operation() {
        // A is 2x3, x length 3, y length 2
        let a = DMatrix::from_row_slice(
            2,
            3,
            &[
                1.0, 2.0, 3.0, // row 0
                4.0, 5.0, 6.0, // row 1
            ],
        );

        let x = DVector::from_vec(vec![1.0, -1.0, 2.0]);
        let mut y = DVector::from_vec(vec![1.0, 1.0]);

        // Compute y := alpha * A * x + beta * y
        // A*x = [1*1 + 2*(-1) + 3*2 = 5, 4*1 + 5*(-1) + 6*2 = 11]
        NalgebraBackend::gemv(2.0, 0.5, &a, &x, &mut y);

        let expected = DVector::from_vec(vec![10.5, 22.5]);
        for i in 0..2 {
            assert!((y[i] - expected[i]).abs() < 1e-12, "y[{}] = {}, expected {}", i, y[i], expected[i]);
        }
    }

    #[test]
    fn zero_length_vectors() {
        let a = DVector::from_vec(vec![]);
        let b = DVector::from_vec(vec![]);

        let dot = NalgebraBackend::dot(&a, &b);
        assert_eq!(dot, 0.0);

        let norm = NalgebraBackend::norm(&a);
        assert_eq!(norm, 0.0);

        let mut y = DVector::from_vec(vec![]);
        NalgebraBackend::axpy(3.0, &a, &mut y);
        assert_eq!(y.len(), 0);

        NalgebraBackend::scale(2.0, &mut y);
        assert_eq!(y.len(), 0);
    }

    #[test]
    #[should_panic]
    fn mismatched_dot_should_panic() {
        let a = DVector::from_vec(vec![1.0]);
        let b = DVector::from_vec(vec![1.0, 2.0]);
        // nalgebra will panic on dimension mismatch
        let _ = NalgebraBackend::dot(&a, &b);
    }

    #[test]
    #[should_panic]
    fn mismatched_axpy_should_panic() {
        let x = DVector::from_vec(vec![1.0]);
        let mut y = DVector::from_vec(vec![0.0, 0.0]);
        NalgebraBackend::axpy(1.0, &x, &mut y);
    }

    #[test]
    #[should_panic]
    fn mismatched_gemv_should_panic() {
        let a = DMatrix::from_row_slice(2, 3, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let x = DVector::from_vec(vec![1.0, 2.0]); // wrong length
        let mut y = DVector::from_vec(vec![0.0, 0.0]);
        NalgebraBackend::gemv(1.0, 1.0, &a, &x, &mut y);
    }

    #[test]
    fn nan_and_inf_behavior() {
        let a = DVector::from_vec(vec![f64::NAN, 1.0]);
        let b = DVector::from_vec(vec![1.0, 2.0]);

        let dot = NalgebraBackend::dot(&a, &b);
        assert!(dot.is_nan());

        let mut v = DVector::from_vec(vec![1.0e308, 1.0e308]);
        NalgebraBackend::scale(1.0e308, &mut v);
        assert!(v[0].is_infinite() || v[1].is_infinite());
    }

    #[test]
    fn gemv_alpha_beta_zero_results_zero() {
        let a = DMatrix::from_row_slice(2, 2, &[1.0, 2.0, 3.0, 4.0]);
        let x = DVector::from_vec(vec![5.0, 6.0]);
        let mut y = DVector::from_vec(vec![7.0, 8.0]);

        NalgebraBackend::gemv(0.0, 0.0, &a, &x, &mut y);
        assert_eq!(y, DVector::from_vec(vec![0.0, 0.0]));
    }

    #[test]
    fn get_set_and_contiguous_slice_behavior() {
        use super::*;
        use na::DVector;

        let mut v = DVector::from_vec(vec![1.0, 2.0, 3.0]);

        // trait-style calls should return expected values
        assert_eq!(<na::DVector<f64> as Vector<f64>>::len(&v), 3);

        // in-bounds get
        let two = <na::DVector<f64> as Vector<f64>>::get(&v, 1).unwrap();
        assert_eq!(*two, 2.0);

        // out-of-bounds get
        assert!(<na::DVector<f64> as Vector<f64>>::get(&v, 10).is_none());

        // set in-bounds
        assert!(<na::DVector<f64> as Vector<f64>>::set(&mut v, 1, 5.0).is_some());
        assert_eq!(v[1], 5.0);

        // set out-of-bounds
        assert!(<na::DVector<f64> as Vector<f64>>::set(&mut v, 10, 7.0).is_none());

        // contiguous slice access
        let s: &[f64] = <na::DVector<f64> as ContiguousVector<f64>>::as_slice(&v);
        assert_eq!(s, &[1.0, 5.0, 3.0]);
    }

    #[test]
    fn factory_and_backend_traits_work() {
        use super::*;

        // VectorFactory via NalgebraBackend
        let z = <NalgebraBackend as VectorFactory<f64>>::zeros(4);
        assert_eq!(z.len(), 4);
        for i in 0..4 { assert_eq!(z[i], 0.0); }

        let f = <NalgebraBackend as VectorFactory<f64>>::filled(3, 2.5);
        assert_eq!(f.len(), 3);
        for i in 0..3 { assert_eq!(f[i], 2.5); }

        // MatrixFactory via NalgebraBackend
        let id = <NalgebraBackend as MatrixFactory<f64>>::identity(3);
        assert_eq!(id.nrows(), 3);
        assert_eq!(id.ncols(), 3);
        for r in 0..3 {
            for c in 0..3 {
                let v = <na::DMatrix<f64> as Matrix<f64>>::get(&id, r, c).unwrap();
                if r == c { assert_eq!(*v, 1.0); } else { assert_eq!(*v, 0.0); }
            }
        }

        // Ensure LinearAlgebraBackend-associated factories are usable
        let v2 = <<NalgebraBackend as LinearAlgebraBackend<f64>>::VecFactory as VectorFactory<f64>>::zeros(2);
        assert_eq!(v2.len(), 2);
        let m2 = <<NalgebraBackend as LinearAlgebraBackend<f64>>::MatFactory as MatrixFactory<f64>>::zeros(2, 2);
        assert_eq!(m2.nrows(), 2);
        assert_eq!(m2.ncols(), 2);
    }
}

