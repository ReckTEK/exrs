// Tests for the DWA DCT kernels.
//
// RECKTEK FORK: there is one kernel on every target, so the tests that compared the AVX2 and SSE2 tiers with the plain one
// are gone; what is left checks the kernel against files made by OpenEXR itself (which it must equal bit for bit) and against
// a reference written one line at a time in the test, bit for bit.

// Deterministic blocks in the ballpark of half-precision DCT coefficients
// (xorshift64, no `rand` dependency).
pub fn pseudo_random_blocks(count: usize) -> Vec<[f32; 64]> {
    let mut state: u64 = 0x9e3779b97f4a7c15;

    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (((state >> 40) as i32 as f32) / (i32::MAX as f32)) * 1024.0
    };

    (0..count).map(|_| std::array::from_fn(|_| next())).collect()
}

// Files made by OpenEXR with the lossy DWA compression, against the uncompressed files OpenEXR itself decoded them to.
mod openexr_files {
    use std::path::Path;

    use crate::{image::validate_results::ValidateResult, prelude::*};

    #[test]
    fn dwa_three_standalone_lossy_dct_groups() {
        check_against_real_openexr("y_ry_by_dwaa.exr", "y_ry_by_dwaa_ground_truth.exr");
    }

    #[test]
    fn dwa_csc_group_then_standalone_group() {
        check_against_real_openexr("rgb_plus_y_dwaa.exr", "rgb_plus_y_dwaa_ground_truth.exr");
    }

    fn dir() -> &'static Path {
        Path::new("tests/images/valid/custom/dwa_csc")
    }

    fn check_against_real_openexr(exr_name: &str, ground_truth_name: &str) {
        let mut decoded = read_first_flat_layer_from_file(dir().join(exr_name))
            .expect("exrs failed to decode DWA fixture");

        let ground_truth = read_first_flat_layer_from_file(dir().join(ground_truth_name))
            .expect("uncompressed ground truth could not be loaded");

        // Match the ground truth's lossless encoding so "validate_result" compares
        // the samples bit-for-bit instead of with a lossy tolerance.
        decoded.layer_data.encoding = ground_truth.layer_data.encoding;

        ground_truth.assert_equals_result(&decoded);
    }
}

// The kernel against a reference written one line at a time: every float of every block equal in bits.
mod reference_tests {
    use super::{super::dct_inverse_8x8_autovectorized, pseudo_random_blocks};

    /// The inverse transform of one row or column, written with plain variables: the operations of OpenEXR's AVX code in its order.
    fn reference_line(v: [f32; 8], rows: bool) -> [f32; 8] {
        const A: f32 = 3.535536e-1;
        const B: f32 = 4.903927e-1;
        const C: f32 = 4.619398e-1;
        const D: f32 = 4.157349e-1;
        const E: f32 = 2.777855e-1;
        const F: f32 = 1.913422e-1;
        const G: f32 = 9.754573e-2;
        let [i0, i1, i2, i3, i4, i5, i6, i7] = v;
        if rows {
            let even = [
                ((i4 * A) + (i6 * F)) + ((i0 * A) + (i2 * C)),
                ((i4 * -A) + (i6 * -C)) + ((i0 * A) + (i2 * F)),
                ((i4 * -A) + (i6 * C)) + ((i0 * A) + (i2 * -F)),
                ((i4 * A) + (i6 * -F)) + ((i0 * A) + (i2 * -C)),
            ];
            let odd = [
                ((i5 * E) + (i7 * G)) + ((i1 * B) + (i3 * D)),
                ((i5 * -B) + (i7 * -E)) + ((i1 * D) + (i3 * -G)),
                ((i5 * G) + (i7 * D)) + ((i1 * E) + (i3 * -B)),
                ((i5 * D) + (i7 * -B)) + ((i1 * G) + (i3 * -E)),
            ];
            [
                even[0] + odd[0],
                even[1] + odd[1],
                even[2] + odd[2],
                even[3] + odd[3],
                even[3] - odd[3],
                even[2] - odd[2],
                even[1] - odd[1],
                even[0] - odd[0],
            ]
        } else {
            let beta = [
                ((G * i7) + (E * i5)) + ((D * i3) + (B * i1)),
                ((D * i1) - ((B * i5) + (G * i3))) - (E * i7),
                (D * i7) + ((G * i5) + ((E * i1) - (B * i3))),
                ((D * i5) + (G * i1)) - ((B * i7) + (E * i3)),
            ];
            let theta0 = (A * i4) + (A * i0);
            let theta3 = (A * i0) - (A * i4);
            let theta1 = (F * i6) + (C * i2);
            let theta2 = (F * i2) - (C * i6);
            let gamma = [theta1 + theta0, theta3 + theta2, theta3 - theta2, theta0 - theta1];
            [
                gamma[0] + beta[0],
                gamma[1] + beta[1],
                gamma[2] + beta[2],
                gamma[3] + beta[3],
                gamma[3] - beta[3],
                gamma[2] - beta[2],
                gamma[1] - beta[1],
                gamma[0] - beta[0],
            ]
        }
    }

    fn reference_inverse(data: &mut [f32; 64]) {
        for row in 0..8 {
            let out = reference_line(std::array::from_fn(|k| data[row * 8 + k]), true);
            data[row * 8..row * 8 + 8].copy_from_slice(&out);
        }
        for column in 0..8 {
            let out = reference_line(std::array::from_fn(|k| data[column + k * 8]), false);
            for (k, value) in out.iter().enumerate() {
                data[column + k * 8] = *value;
            }
        }
    }

    /// The fork has one inverse kernel, so it must give exactly the floats of the reference on every block.
    #[test]
    fn inverse_kernel_equals_the_reference_bit_for_bit() {
        let mut blocks = pseudo_random_blocks(4_000);
        // blocks with values from -1 to 1 too, the range of the measurement that found the difference between upstream's kernels
        for block in pseudo_random_blocks(4_000) {
            blocks.push(block.map(|value| value / 1024.0));
        }
        for original in blocks {
            let (mut kernel, mut reference) = (original, original);
            dct_inverse_8x8_autovectorized(&mut kernel);
            reference_inverse(&mut reference);
            let kernel_bits: Vec<u32> = kernel.iter().map(|value| value.to_bits()).collect();
            let reference_bits: Vec<u32> = reference.iter().map(|value| value.to_bits()).collect();
            assert_eq!(kernel_bits, reference_bits);
        }
    }
}

// Always-on roundtrip tests: forward DCT followed by inverse DCT must recover the original block.
mod roundtrip_tests {
    use super::{
        super::{
            dct_forward_8x8_autovectorized, dct_forward_8x8_batch, dct_inverse_8x8_autovectorized,
            dct_inverse_8x8_batch,
        },
        pseudo_random_blocks,
    };
    use crate::image::validate_results::ValidateResult;

    fn sample_blocks() -> Vec<[f32; 64]> {
        // A simple hardcoded ramp block plus deterministic pseudo-random blocks.
        let ramp = std::array::from_fn(|i| i as f32 - 32.0);
        let mut blocks = vec![ramp];
        blocks.extend(pseudo_random_blocks(32));
        blocks
    }

    /// The forward and inverse kernels compose to an approximate identity.
    #[test]
    fn forward_inverse_is_identity() {
        for original in sample_blocks() {
            let mut block = original;
            dct_forward_8x8_autovectorized(&mut block);
            dct_inverse_8x8_autovectorized(&mut block);
            original.to_vec().assert_approx_equals_result(&block.to_vec());
        }
    }

    /// Same identity through the batch entry points.
    #[test]
    fn batch_forward_inverse_is_identity() {
        let originals = sample_blocks();
        let mut blocks = originals.clone();

        dct_forward_8x8_batch(blocks.iter_mut());
        dct_inverse_8x8_batch(blocks.iter_mut());

        for (original, roundtripped) in originals.iter().zip(&blocks) {
            original.to_vec().assert_approx_equals_result(&roundtripped.to_vec());
        }
    }
}
