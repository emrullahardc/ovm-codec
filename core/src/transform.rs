/// 2D DCT-II and IDCT-II over 8x8 blocks.
///
/// Block layout: row-major, 8x8 = 64 elements.
/// Input:  level-shifted pixel values in [-128, 127]
/// Output: DCT coefficients (normalized)

use std::f32::consts::PI;

const N: usize = 8;

fn build_cos_table() -> [[f32; N]; N] {
    let mut table = [[0f32; N]; N];
    for k in 0..N {
        for n in 0..N {
            table[k][n] = (PI * (2 * n + 1) as f32 * k as f32 / (2.0 * N as f32)).cos();
        }
    }
    table
}

#[inline(always)]
fn alpha(k: usize) -> f32 {
    if k == 0 {
        1.0 / (N as f32).sqrt()
    } else {
        (2.0 / N as f32).sqrt()
    }
}

pub fn dct1d(input: &[f32; N]) -> [f32; N] {
    let cos = build_cos_table();
    let mut output = [0f32; N];

    for k in 0..N {
        let mut sum = 0f32;
        for n in 0..N {
            sum += input[n] * cos[k][n];
        }
        output[k] = alpha(k) * sum;
    }

    output
}

pub fn idct1d(input: &[f32; N]) -> [f32; N] {
    let cos = build_cos_table();
    let mut output = [0f32; N];

    for n in 0..N {
        let mut sum = 0f32;
        for k in 0..N {
            sum += alpha(k) * input[k] * cos[k][n];
        }
        output[n] = sum;
    }

    output
}

/// 2D DCT-II via separable 1D transforms: rows first, then columns.
/// `block`: 64-element row-major slice.
pub fn dct2d(block: &[f32; 64]) -> [f32; 64] {
    let mut tmp = [0f32; 64];
    let mut out = [0f32; 64];

    for row in 0..N {
        let mut row_in = [0f32; N];
        row_in.copy_from_slice(&block[row * N..(row + 1) * N]);
        let row_out = dct1d(&row_in);
        tmp[row * N..(row + 1) * N].copy_from_slice(&row_out);
    }

    for col in 0..N {
        let mut col_in = [0f32; N];
        for row in 0..N {
            col_in[row] = tmp[row * N + col];
        }
        let col_out = dct1d(&col_in);
        for row in 0..N {
            out[row * N + col] = col_out[row];
        }
    }

    out
}

/// 2D IDCT-II: 64 coefficients to 64 pixels.
pub fn idct2d(coeffs: &[f32; 64]) -> [f32; 64] {
    let mut tmp = [0f32; 64];
    let mut out = [0f32; 64];

    for col in 0..N {
        let mut col_in = [0f32; N];
        for row in 0..N {
            col_in[row] = coeffs[row * N + col];
        }
        let col_out = idct1d(&col_in);
        for row in 0..N {
            tmp[row * N + col] = col_out[row];
        }
    }

    for row in 0..N {
        let mut row_in = [0f32; N];
        row_in.copy_from_slice(&tmp[row * N..(row + 1) * N]);
        let row_out = idct1d(&row_in);
        out[row * N..(row + 1) * N].copy_from_slice(&row_out);
    }

    out
}

/// Extract an 8x8 block from a plane, clamping at boundaries (edge padding).
/// Returns raw values with no level shift — caller is responsible for shifting if needed.
pub fn extract_block(plane: &[f32], plane_width: usize, plane_height: usize, block_row: usize, block_col: usize) -> [f32; 64] {
    let mut block = [0f32; 64];
    for r in 0..N {
        for c in 0..N {
            let sr = (block_row * N + r).min(plane_height - 1);
            let sc = (block_col * N + c).min(plane_width - 1);
            block[r * N + c] = plane[sr * plane_width + sc];
        }
    }
    block
}

/// Write an 8x8 block back to a plane. Values are clamped to [0, 255].
pub fn write_block(plane: &mut [f32], plane_width: usize, plane_height: usize, block_row: usize, block_col: usize, block: &[f32; 64]) {
    for r in 0..N {
        for c in 0..N {
            let dr = block_row * N + r;
            let dc = block_col * N + c;
            if dr < plane_height && dc < plane_width {
                plane[dr * plane_width + dc] = block[r * N + c].clamp(0.0, 255.0);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dct_idct_roundtrip() {
        let original: [f32; 64] = std::array::from_fn(|i| (i as f32) - 32.0);
        let coeffs = dct2d(&original);
        let reconstructed = idct2d(&coeffs);

        for i in 0..64 {
            assert!(
                (original[i] - reconstructed[i]).abs() < 1e-3,
                "idx={} orig={} recon={}", i, original[i], reconstructed[i]
            );
        }
    }

    #[test]
    fn dc_only_block() {
        let block = [64f32; 64];
        let coeffs = dct2d(&block);
        assert!(coeffs[0].abs() > 100.0);
        for i in 1..64 {
            assert!(coeffs[i].abs() < 1e-3, "AC[{}]={}", i, coeffs[i]);
        }
    }
}
