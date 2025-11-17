pub mod nalgebra;

use num::Float;

/// A trait representing a vector.
pub trait Vector<T: Float> {
    /// Returns the length of the vector.
    fn len(&self) -> usize;

    /// Gets the element at the given index.
    /// Bound checking is performed; returns None if index is out of bounds.
    fn get(&self, index: usize) -> Option<&T>;

    /// Sets the element at the given index.
    fn set(&mut self, index: usize, value: T) -> Option<()>;
}

pub trait ContiguousVector<T: Float>: Vector<T> {
    /// Returns a slice of underlying  data.
    fn as_slice(&self) -> &[T];

    /// Returns a mutable slice of underlying data.
    fn as_mut_slice(&mut self) -> &mut [T];
}

/// A trait representing a matrix.
pub trait Matrix<T: Float> {
    /// Returns the shape of the matrix as (rows, columns).
    fn shape(&self) -> (usize, usize);

    /// Returns the number of rows.
    fn nrows(&self) -> usize;

    /// Returns the number of columns.
    fn ncols(&self) -> usize;


    /// Gets the element at (row, col).
    /// Bound checking is performed; returns None if out of bounds.
    fn get(&self, row: usize, col: usize) -> Option<&T>; 

    /// Sets the element at (row, col).
    fn set(&mut self, row: usize, col: usize, value: T) -> Option<()>;
}

pub trait ContiguousMatrix<T: Float>: Matrix<T> {
    /// Returns a slice of underlying data.
    fn as_slice(&self) -> &[T];

    /// Returns a mutable slice of underlying data.
    fn as_mut_slice(&mut self) -> &mut [T];
}

/// A trait for creating vectors.
pub trait VectorFactory<T: Float> {
    type Vector: ContiguousVector<T>;

    /// Creates a zero vector of given size.
    fn zeros(size: usize) -> Self::Vector;

    /// Creates a vector filled with a specific value.
    fn filled(size: usize, value: T) -> Self::Vector;
}


/// A trait for creating matrices.
pub trait MatrixFactory<T: Float> {
    type Matrix: ContiguousMatrix<T>;

    /// Creates a zero matrix of given dimensions.
    fn zeros(rows: usize, cols: usize) -> Self::Matrix;

    /// Creates a matrix filled with a specific value.
    fn filled(rows: usize, cols: usize, value: T) -> Self::Matrix;

    /// Creates an identity matrix of given size.
    fn identity(size: usize) -> Self::Matrix;
}


/// A trait defining the interface for linear algebra operations.
pub trait LinearAlgebraicOps<T: Float> {
    type Vector: Vector<T>;
    type Matrix: Matrix<T>;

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


/// A trait representing a linear algebra backend.
pub trait LinearAlgebraBackend<T: Float>: LinearAlgebraicOps<T> {
    type VecFactory: VectorFactory<T, Vector=Self::Vector>;
    type MatFactory: MatrixFactory<T, Matrix=Self::Matrix>; 
}