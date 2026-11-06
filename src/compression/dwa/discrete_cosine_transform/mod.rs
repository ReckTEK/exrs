// Discrete cosine transform (forward and inverse) for DWA, ported from
// OpenEXRCore's internal_dwa_simd.h (its AVX version, "dctInverse8x8_avx_0").
//
// RECKTEK FORK: upstream picks an AVX2, an SSE2 or a plain kernel at run time
// from the processor, and the three do not give the same floats (they use
// other constants and sums in another order), so a lossy file decoded to
// different pixels on different processors. This fork has one kernel on
// every target: the operations of the AVX2 kernel (which gives the pixels of
// the files OpenEXR itself writes and reads, see the tests) as plain Rust,
// every multiplication, addition and subtraction on its own, in the order the
// AVX2 code does them, with no fused multiply-add. The compiler may put them
// in vector registers (it does), but it never fuses or reorders float
// operations, so the result is the same on every target, always. The
// constants are fixed numbers and the cosines of the forward table come from
// the `libm` crate, not from the platform's maths.

#[cfg(test)]
pub mod test;

/// Eight values at once: one per line (row or column) of the block.
type Lanes = [f32; 8];

#[inline(always)]
fn mul(a: Lanes, b: f32) -> Lanes {
    std::array::from_fn(|i| a[i] * b)
}

#[inline(always)]
fn add(a: Lanes, b: Lanes) -> Lanes {
    std::array::from_fn(|i| a[i] + b[i])
}

#[inline(always)]
fn sub(a: Lanes, b: Lanes) -> Lanes {
    std::array::from_fn(|i| a[i] - b[i])
}

// OpenEXRs hardcoded AVX basis constants ("sAvxCoef").
const A: f32 = 3.535536e-1;
const B: f32 = 4.903927e-1;
const C: f32 = 4.619398e-1;
const D: f32 = 4.157349e-1;
const E: f32 = 2.777855e-1;
const F: f32 = 1.913422e-1;
const G: f32 = 9.754573e-2;

// OpenEXRs "IDCT_AVX_MMULT_ROWS" + "EO_TO_ROW_HALVES": `input[k]` holds the value k of each of eight rows.
#[inline(always)]
fn row_pass(input: [Lanes; 8]) -> [Lanes; 8] {
    let (in0, in2, in4, in6) = (input[0], input[2], input[4], input[6]);
    let (in1, in3, in5, in7) = (input[1], input[3], input[5], input[7]);

    // A negated constant gives the negated product, so "x * -A" is "-(x * A)" exactly.
    let even0 = add(add(mul(in4, A), mul(in6, F)), add(mul(in0, A), mul(in2, C)));
    let even1 = add(add(mul(in4, -A), mul(in6, -C)), add(mul(in0, A), mul(in2, F)));
    let even2 = add(add(mul(in4, -A), mul(in6, C)), add(mul(in0, A), mul(in2, -F)));
    let even3 = add(add(mul(in4, A), mul(in6, -F)), add(mul(in0, A), mul(in2, -C)));

    let odd0 = add(add(mul(in5, E), mul(in7, G)), add(mul(in1, B), mul(in3, D)));
    let odd1 = add(add(mul(in5, -B), mul(in7, -E)), add(mul(in1, D), mul(in3, -G)));
    let odd2 = add(add(mul(in5, G), mul(in7, D)), add(mul(in1, E), mul(in3, -B)));
    let odd3 = add(add(mul(in5, D), mul(in7, -B)), add(mul(in1, G), mul(in3, -E)));

    [
        add(even0, odd0),
        add(even1, odd1),
        add(even2, odd2),
        add(even3, odd3),
        sub(even3, odd3),
        sub(even2, odd2),
        sub(even1, odd1),
        sub(even0, odd0),
    ]
}

// The column transform from the back half of "dctInverse8x8_avx_0": `input[k]` holds the row k of the block.
#[inline(always)]
fn column_pass(input: [Lanes; 8]) -> [Lanes; 8] {
    let (in0, in1, in2, in3, in4, in5, in6, in7) =
        (input[0], input[1], input[2], input[3], input[4], input[5], input[6], input[7]);

    let beta0 = add(add(mul(in7, G), mul(in5, E)), add(mul(in3, D), mul(in1, B)));
    let beta1 = sub(sub(mul(in1, D), add(mul(in5, B), mul(in3, G))), mul(in7, E));
    let beta2 = add(mul(in7, D), add(mul(in5, G), sub(mul(in1, E), mul(in3, B))));
    let beta3 = sub(add(mul(in5, D), mul(in1, G)), add(mul(in7, B), mul(in3, E)));

    let theta0 = add(mul(in4, A), mul(in0, A));
    let theta3 = sub(mul(in0, A), mul(in4, A));

    let theta1 = add(mul(in6, F), mul(in2, C));
    let gamma0 = add(theta1, theta0);
    let gamma3 = sub(theta0, theta1);

    let theta2 = sub(mul(in2, F), mul(in6, C));
    let gamma1 = add(theta3, theta2);
    let gamma2 = sub(theta3, theta2);

    [
        add(gamma0, beta0),
        add(gamma1, beta1),
        add(gamma2, beta2),
        add(gamma3, beta3),
        sub(gamma3, beta3),
        sub(gamma2, beta2),
        sub(gamma1, beta1),
        sub(gamma0, beta0),
    ]
}

/// The inverse DCT of one 8 by 8 block (row by row, then column by column), the one kernel of the fork.
#[doc(hidden)]
pub fn dct_inverse_8x8_autovectorized(data: &mut [f32; 64]) {
    // Row pass: lane i = row i (a strided read, data is row-major).
    let columns: [Lanes; 8] = std::array::from_fn(|k| std::array::from_fn(|row| data[row * 8 + k]));
    let rows_out = row_pass(columns);
    for (column, result) in rows_out.iter().enumerate() {
        for (row, value) in result.iter().enumerate() {
            data[row * 8 + column] = *value;
        }
    }

    // Column pass: lane i = column i, each row already contiguous.
    let rows: [Lanes; 8] = std::array::from_fn(|row| std::array::from_fn(|column| data[row * 8 + column]));
    let columns_out = column_pass(rows);
    for (row, result) in columns_out.iter().enumerate() {
        data[row * 8..row * 8 + 8].copy_from_slice(result);
    }
}

/// The cosines the forward DCT multiplies by: `table[input][output]` is the scale of the output (half, and half of one over the root
/// of two for the first) times the cosine of `(2 * input + 1) * output * PI / 16` (with the truncated PI), made once with `libm`.
fn forward_basis() -> &'static [[f32; 8]; 8] {
    static TABLE: std::sync::OnceLock<[[f32; 8]; 8]> = std::sync::OnceLock::new();

    TABLE.get_or_init(|| {
        const PI: f32 = 3.14159;
        const INV_SQRT_2: f32 = 0.70710677;

        let mut table = [[0.0f32; 8]; 8];
        for (input, row) in table.iter_mut().enumerate() {
            for (output, slot) in row.iter_mut().enumerate() {
                let scale = if output == 0 { 0.5 * INV_SQRT_2 } else { 0.5 };
                *slot = scale * libm::cosf(((2 * input + 1) as f32 * output as f32 * PI) / 16.0);
            }
        }
        table
    })
}

/// One line of the forward transform: each output is the sum, in the order of the inputs, of the input times its entry of the table.
#[inline(always)]
fn forward_line(basis: &[[f32; 8]; 8], input: [f32; 8]) -> [f32; 8] {
    let mut out = [0.0f32; 8];
    for (index, value) in input.iter().enumerate() {
        for (slot, term) in out.iter_mut().zip(&basis[index]) {
            *slot += *value * *term;
        }
    }
    out
}

/// The forward DCT of one 8 by 8 block (row by row, then column by column).
#[doc(hidden)]
pub fn dct_forward_8x8_autovectorized(data: &mut [f32; 64]) {
    let basis = forward_basis();
    for row in 0..8 {
        let base = row * 8;
        let out = forward_line(basis, std::array::from_fn(|k| data[base + k]));
        data[base..base + 8].copy_from_slice(&out);
    }
    for column in 0..8 {
        let out = forward_line(basis, std::array::from_fn(|k| data[column + k * 8]));
        for (k, value) in out.iter().enumerate() {
            data[column + k * 8] = *value;
        }
    }
}

/// Forward DCT on many 8x8 blocks.
pub(crate) fn dct_forward_8x8_batch<'a>(blocks: impl Iterator<Item = &'a mut [f32; 64]>) {
    for data in blocks {
        dct_forward_8x8_autovectorized(data);
    }
}

/// Inverse DCT on many 8x8 blocks.
pub(crate) fn dct_inverse_8x8_batch<'a>(blocks: impl Iterator<Item = &'a mut [f32; 64]>) {
    for data in blocks {
        dct_inverse_8x8_autovectorized(data);
    }
}

/// Optimized path when only DC is non-zero.
pub(crate) fn dct_inverse_8x8_dc_only(data: &mut [f32; 64]) {
    let val = data[0] * 0.3535536f32 * 0.3535536f32;
    for v in data.iter_mut() {
        *v = val;
    }
}
