//! Backend-agnostic linear algebra traits and factories.
//!
//! This module defines a small, minimal set of traits that describe the
//! operations and container expectations used by the library. The design
//! separates (1) container interfaces (`Vector`, `Matrix`), (2) container
//! creation (`VectorFactory`, `MatrixFactory`), and (3) numerical
//! operations (`LinearAlgebraicOps`). This allows multiple backend
//! implementations (for example `nalgebra` or a BLAS-backed backend) to
//! be swapped easily.
//!
//! The traits intentionally keep their surface small. Key ideas:
//! - `Vector` / `Matrix`: minimal safe accessors (`len`/`shape`, `get`,
//!   `set`). `get`/`set` use `Option` to express out-of-bounds instead of
//!   panicking.
//! - `ContiguousVector` / `ContiguousMatrix`: subtraits that guarantee
//!   contiguous memory and provide `as_slice`/`as_mut_slice` for a
//!   fast path.
//! - `VectorFactory` / `MatrixFactory`: construction helpers producing
//!   `Contiguous*` containers.
//! - `LinearAlgebraicOps`: numerical kernels (dot, norm, axpy, scale,
//!   gemv). Backends implement these for their concrete container types.
//!
//! Quick examples using the provided `nalgebra` backend.
//!
//! These examples are real doctests and will be compiled and run as
//! part of the crate test suite.
//!
//! Dot / AXPY example:
//!
//! ```
//! use lalib_rs::backend::nalgebra::NalgebraBackend;
//! use nalgebra as na;
//!
//! // create two vectors (nalgebra::DVector) via the backend factory
//! let v: na::DVector<f64> = <NalgebraBackend as lalib_rs::backend::VectorFactory<f64>>::filled(3, 1.0);
//! let u: na::DVector<f64> = <NalgebraBackend as lalib_rs::backend::VectorFactory<f64>>::filled(3, 2.0);
//!
//! // dot product: 1*2 + 1*2 + 1*2 = 6
//! let d = <NalgebraBackend as lalib_rs::backend::LinearAlgebraicOps<f64>>::dot(&v, &u);
//! assert_eq!(d, 6.0);
//!
//! // axpy: y := a*x + y
//! let mut y: na::DVector<f64> = <NalgebraBackend as lalib_rs::backend::VectorFactory<f64>>::zeros(3);
//! <NalgebraBackend as lalib_rs::backend::LinearAlgebraicOps<f64>>::axpy(2.0, &v, &mut y);
//! assert_eq!(y[0], 2.0);
//! ```
//!
//! Gemv example with identity matrix:
//!
//! ```
//! use lalib_rs::backend::nalgebra::NalgebraBackend;
//! use nalgebra as na;
//!
//! let a: na::DMatrix<f64> = <NalgebraBackend as lalib_rs::backend::MatrixFactory<f64>>::identity(3);
//! let x: na::DVector<f64> = <NalgebraBackend as lalib_rs::backend::VectorFactory<f64>>::filled(3, 1.0);
//! let mut y: na::DVector<f64> = <NalgebraBackend as lalib_rs::backend::VectorFactory<f64>>::zeros(3);
//!
//! <NalgebraBackend as lalib_rs::backend::LinearAlgebraicOps<f64>>::gemv(1.0, 0.0, &a, &x, &mut y);
//! assert_eq!(y[1], 1.0);
//! ```

pub mod nalgebra;

use num::Float;

/// Minimal, safe vector interface.
///
/// - `len` returns the number of elements.
/// - `get` returns `Some(&T)` for in-range indices, otherwise `None`.
/// - `set` returns `Some(())` when assignment succeeded, `None` on OOB.
///
/// Implementors that can provide a contiguous memory view should also
/// implement `ContiguousVector`.
pub trait Vector<T: Float> {
    /// Returns the length of the vector.
    fn len(&self) -> usize;

    /// Gets the element at the given index.
    ///
    /// Bound checking is performed; returns `None` if index is out of bounds.
    fn get(&self, index: usize) -> Option<&T>;

    /// Sets the element at the given index.
    ///
    /// Returns `Some(())` on success, `None` when index is out-of-bounds.
    fn set(&mut self, index: usize, value: T) -> Option<()>;
}

/// Vector that guarantees contiguous, slice-accessible storage.
///
/// `as_slice`/`as_mut_slice` provide a fast path for algorithms that can
/// operate on raw slices (SIMD, BLAS wrappers, etc.).
pub trait ContiguousVector<T: Float>: Vector<T> {
    /// Returns a slice of underlying data.
    fn as_slice(&self) -> &[T];

    /// Returns a mutable slice of underlying data.
    fn as_mut_slice(&mut self) -> &mut [T];
}

/// Minimal matrix interface.
///
/// - `shape` returns `(rows, cols)`.
/// - `get`/`set` provide safe element access using `Option` for OOB.
/// Implement `ContiguousMatrix` if the data is stored contiguously.
pub trait Matrix<T: Float> {
    /// Returns the shape of the matrix as `(rows, columns)`.
    fn shape(&self) -> (usize, usize);

    /// Returns the number of rows.
    fn nrows(&self) -> usize;

    /// Returns the number of columns.
    fn ncols(&self) -> usize;

    /// Gets the element at `(row, col)`.
    ///
    /// Bound checking is performed; returns `None` if out of bounds.
    fn get(&self, row: usize, col: usize) -> Option<&T>;

    /// Sets the element at `(row, col)`.
    ///
    /// Returns `Some(())` on success, `None` on OOB.
    fn set(&mut self, row: usize, col: usize, value: T) -> Option<()>;
}

/// Matrix that guarantees contiguous storage (dense matrices).
pub trait ContiguousMatrix<T: Float>: Matrix<T> {
    /// Returns a slice of underlying data.
    fn as_slice(&self) -> &[T];

    /// Returns a mutable slice of underlying data.
    fn as_mut_slice(&mut self) -> &mut [T];
}

/// Factory trait that produces a concrete vector container.
///
/// Implementors should return a concrete vector type as `Self::Vector`.
pub trait VectorFactory<T: Float> {
    /// The concrete vector type.
    type Vector: ContiguousVector<T>;

    /// Create a zero-initialized vector of length `size`.
    fn zeros(size: usize) -> Self::Vector;

    /// Create a vector of length `size` filled with `value`.
    fn filled(size: usize, value: T) -> Self::Vector;
}

/// Factory trait that produces a concrete matrix container.
pub trait MatrixFactory<T: Float> {
    /// The concrete matrix type.
    type Matrix: ContiguousMatrix<T>;

    /// Create a zero `rows x cols` matrix.
    fn zeros(rows: usize, cols: usize) -> Self::Matrix;

    /// Create a `rows x cols` matrix filled with `value`.
    fn filled(rows: usize, cols: usize, value: T) -> Self::Matrix;

    /// Create an `n x n` identity matrix.
    fn identity(size: usize) -> Self::Matrix;
}

/// Core linear algebra operations that operate on backend-specific
/// `Vector` and `Matrix` types.
///
/// Methods are associated functions to allow both stateless and stateful
/// backend implementations.
pub trait LinearAlgebraicOps<T: Float> {
    /// Concrete vector type used by this backend.
    type Vector: Vector<T>;
    /// Concrete matrix type used by this backend.
    type Matrix: Matrix<T>;

    /// Dot product of two vectors: `sum_i a[i]*b[i]`.
    fn dot(a: &Self::Vector, b: &Self::Vector) -> T;

    /// Euclidean norm (L2) of a vector.
    fn norm(x: &Self::Vector) -> T;

    /// AXPY: `y := a*x + y`.
    fn axpy(a: T, x: &Self::Vector, y: &mut Self::Vector);

    /// Scale a vector in-place: `x := a*x`.
    fn scale(a: T, x: &mut Self::Vector);

    /// General matrix-vector multiply: `y := alpha*A*x + beta*y`.
    fn gemv(alpha: T, beta: T, a: &Self::Matrix, x: &Self::Vector, y: &mut Self::Vector);
}

/// Composite trait tying factories and operations together for a backend.
///
/// `VecFactory` and `MatFactory` are the concrete factory types that
/// produce `Self::Vector` and `Self::Matrix` respectively.
pub trait LinearAlgebraBackend<T: Float>: LinearAlgebraicOps<T> {
    type VecFactory: VectorFactory<T, Vector = Self::Vector>;
    type MatFactory: MatrixFactory<T, Matrix = Self::Matrix>;
}