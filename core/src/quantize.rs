/// Perceptual quantization tables and per-block adaptive scaling.

/// JPEG-derived luma quantization table (quality=50 baseline)
#[rustfmt::skip]
pub const BASE_LUMA_QT: [u8; 64] = [
    16, 11, 10, 16, 24,  40,  51,  61,
    12, 12, 14, 19, 26,  58,  60,  55,
    14, 13, 16, 24, 40,  57,  69,  56,
    14, 17, 22, 29, 51,  87,  80,  62,
    18, 22, 37, 56, 68, 109, 103,  77,
    24, 35, 55, 64, 81, 104, 113,  92,
    49, 64, 78, 87,103, 121, 120, 101,
    72, 92, 95, 98,112, 100, 103,  99,
];

/// Chroma quantization table — more aggressive
#[rustfmt::skip]
pub const BASE_CHROMA_QT: [u8; 64] = [
    17, 18, 24, 47, 99, 99, 99, 99,
    18, 21, 26, 66, 99, 99, 99, 99,
    24, 26, 56, 99, 99, 99, 99, 99,
    47, 66, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99,
];

/// Zigzag scan order: reorders DCT coefficients from low to high frequency,
/// grouping trailing near-zero AC coefficients for efficient RLE.
#[rustfmt::skip]
pub const ZIGZAG: [usize; 64] = [
     0,  1,  8, 16,  9,  2,  3, 10,
    17, 24, 32, 25, 18, 11,  4,  5,
    12, 19, 26, 33, 40, 48, 41, 34,
    27, 20, 13,  6,  7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36,
    29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46,
    53, 60, 61, 54, 47, 55, 62, 63,
];

/// Convert quality (1-100) to a linear scale factor.
/// quality=50 → 1.0 (baseline), quality=100 → ~0.01, quality=1 → 100.0
pub fn quality_to_scale(quality: u8) -> f32 {
    let q = quality.clamp(1, 100) as f32;
    if q < 50.0 {
        50.0 / q
    } else {
        2.0 - q / 50.0
    }
}

/// Scale a base quantization table by the given quality.
pub fn scale_table(base: &[u8; 64], quality: u8) -> [f32; 64] {
    let scale = quality_to_scale(quality);
    std::array::from_fn(|i| {
        (base[i] as f32 * scale).round().clamp(1.0, 255.0)
    })
}

/// Quantize a single DCT coefficient, clamped to the rANS alphabet range [-1023, 1023].
#[inline(always)]
pub fn quantize_coeff(coeff: f32, step: f32) -> i16 {
    ((coeff / step).round() as i16).clamp(-1023, 1023)
}

#[inline(always)]
pub fn dequantize_coeff(qcoeff: i16, step: f32) -> f32 {
    qcoeff as f32 * step
}

/// Quantize a 64-element DCT block and reorder into zigzag sequence.
pub fn quantize_block(dct: &[f32; 64], qtable: &[f32; 64]) -> [i16; 64] {
    let mut out = [0i16; 64];
    for (zz_idx, &src_idx) in ZIGZAG.iter().enumerate() {
        out[zz_idx] = quantize_coeff(dct[src_idx], qtable[src_idx]);
    }
    out
}

/// Dequantize a zigzag-ordered block and restore spatial order.
pub fn dequantize_block(qblock: &[i16; 64], qtable: &[f32; 64]) -> [f32; 64] {
    let mut out = [0f32; 64];
    for (zz_idx, &src_idx) in ZIGZAG.iter().enumerate() {
        out[src_idx] = dequantize_coeff(qblock[zz_idx], qtable[src_idx]);
    }
    out
}

/// Build a per-block quantization table by applying a perceptual scale multiplier
/// on top of the global quality scale.
///   scale < 1.0 → finer steps (smooth blocks, artifacts are visible)
///   scale = 1.0 → global quality baseline
///   scale > 1.0 → coarser steps (textured blocks, artifacts are hidden)
pub fn adaptive_qtable(base: &[u8; 64], quality: u8, perceptual_scale: f32) -> [f32; 64] {
    let global = quality_to_scale(quality);
    std::array::from_fn(|i| {
        (base[i] as f32 * global * perceptual_scale).round().clamp(1.0, 255.0)
    })
}

/// Perceptual scale for a block from its variance and gradient energy.
///
/// Separates three content types:
///   smooth  (low var, low edge)   → finer quantization  (banding is visible)
///   texture (high var, low edge)  → coarser             (errors are hidden by detail)
///   edge    (med var, high edge)  → finer               (ringing near edges is visible)
pub fn perceptual_scale(block_var: f32, mean_var: f32, block_edge: f32, mean_edge: f32) -> f32 {
    if mean_var < 1.0 {
        return 1.0; // flat plane — no adaptation needed
    }
    let var_ratio  = block_var  / mean_var.max(1.0);
    let edge_ratio = (block_edge / mean_edge.max(1.0)).powf(0.4).max(0.25);
    let score      = var_ratio / edge_ratio;
    score.powf(0.3).clamp(0.5, 2.0)
}

/// Quantize a perceptual scale to a 4-bit level (0-15).
/// Geometric mapping: level = round(log2(scale) × 7 + 7)
/// Anchored at level 7 → 1.0×  (level 0 → 0.5×, level 14 → 2.0×).
#[inline]
pub fn scale_to_level(scale: f32) -> u8 {
    let level = (scale.log2() * 7.0 + 7.0).round() as i32;
    level.clamp(0, 15) as u8
}

/// Reconstruct perceptual scale from 4-bit level.
/// Inverse: 2^((level − 7) / 7).
#[inline]
pub fn level_to_scale(level: u8) -> f32 {
    2f32.powf((level as f32 - 7.0) / 7.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quality_scale_baseline() {
        let s = quality_to_scale(50);
        assert!((s - 1.0).abs() < 1e-5);
    }

    #[test]
    fn quality_scale_high() {
        let s = quality_to_scale(100);
        assert!(s < 0.1);
    }

    #[test]
    fn quantize_dequantize_roundtrip() {
        let dct: [f32; 64] = std::array::from_fn(|i| i as f32 * 3.0);
        let qt = scale_table(&BASE_LUMA_QT, 90);
        let qblock = quantize_block(&dct, &qt);
        let recon = dequantize_block(&qblock, &qt);

        let mse: f32 = dct.iter().zip(recon.iter()).map(|(a, b)| (a - b).powi(2)).sum::<f32>() / 64.0;
        assert!(mse < 50.0, "MSE too high: {}", mse);
    }

    #[test]
    fn zigzag_is_permutation() {
        let mut seen = [false; 64];
        for &i in ZIGZAG.iter() {
            assert!(!seen[i], "duplicate index {}", i);
            seen[i] = true;
        }
        assert!(seen.iter().all(|&b| b));
    }
}
