# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).


## [1.74.2-recktek]
### Changed (ReckTEK fork)
- The lossy DWAA and DWAB transform has one kernel on every target: the operations of OpenEXR's AVX kernel as plain Rust (no fused multiply-add), in place of the AVX2, SSE2 and plain kernels that were picked at run time and gave other floats. The `pulp` and `num-complex` dependencies, the `avx2-tests`, `sse2-tests` and `simd-benches` features and the `dct` benchmark are gone.
- The cosines of the forward table, and the power and logarithm of the transfer curve, come from the `libm` crate, not from the platform.
- The `rayon` feature is no longer on by default, so the crate starts no threads unless a program asks.
- `Cargo.lock` is committed.

## [1.74.2] - 2026-07-10
### Added
- Adds encoding images using DWAA/DWAB compression, without any API change.


## [1.74.1] - 2026-07-08
### Added
- Adds decoding images that have DWAA/DWAB compression, without any API change.
- Introduces safe SIMD runtime dispatch using `pulp`, for DWA decoding.