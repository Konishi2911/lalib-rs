pub mod nalgebra;

use num::Num;

/// A trait defining the interface for linear algebra backends.
pub trait LinearAlgebricOps<T: Num> {
    type Vector;
    type Matrix;

    /// Calculates the dot product of two vectors.
    fn dot(a: &Self::Vector, b: &Self::Vector) -> T;
    
    /// Calculates Euclidean norm of a vector.
    fn norm(x: &Self::Vector) -> T;

    /// Calculates the AXPY operation: `y := a*x + y`
    fn axpy(a: T, x: &Self::Vector, y: &mut Self::Vector);

    /// Scales a vector by a scalar: `x := a*x`
    fn scale(a: T, x: &mut Self::Vector);

    /// Performs matrix-vector multiplication: `y := alpha*a*x + beta*y`
    fn gemv(alpha: T, beta: T, a: &Self::Matrix, x: &Self::Vector, y: &mut Self::Vector);
}