use nalgebra as na;
use super::LinearAlgebricOps;

pub struct NalgebraBackend;

impl LinearAlgebricOps<f64> for NalgebraBackend {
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
}

