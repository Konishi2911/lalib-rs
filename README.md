# lalib-rs

Lightweight backend-agnostic linear algebra abstractions for Rust.

lalib-rs provides a small set of traits that let you swap numerical backends (for example `nalgebra`, vendor BLAS/LAPACK libraries, or a GPU backend) while keeping a minimal, safe API surface. This repository contains the core trait definitions and examples geared toward a `nalgebra`-style backend. 

**Status (v0.1.0)**
- **Core traits:** `Vector`, `Matrix`, `Contiguous*`, `VectorFactory`, `MatrixFactory`, and `LinearAlgebraicOps` are defined.
- **Goal:** Provide a compact abstraction layer so different backends can be plugged in while supporting a minimal set of numerical kernels.

**Minimal API (conceptual)**
- `Vector<T>` / `Matrix<T>`: safe accessors (`len` / `shape` / `get` / `set`).
- `ContiguousVector` / `ContiguousMatrix`: guarantee contiguous storage and expose `as_slice` / `as_mut_slice`.
- `VectorFactory` / `MatrixFactory`: container constructors like `zeros`, `filled`, `identity`.
- `LinearAlgebraicOps`: a small core of numerical kernels (`dot`, `norm`, `axpy`, `scale`, `gemv`).

Example (assuming a `nalgebra` backend):

```rust
use lalib_rs::backend::nalgebra::NalgebraBackend;
use nalgebra as na;

let v: na::DVector<f64> = <NalgebraBackend as lalib_rs::backend::VectorFactory<f64>>::filled(3, 1.0);
let u: na::DVector<f64> = <NalgebraBackend as lalib_rs::backend::VectorFactory<f64>>::filled(3, 2.0);

let d = <NalgebraBackend as lalib_rs::backend::LinearAlgebraicOps<f64>>::dot(&v, &u);
assert_eq!(d, 6.0);
```
