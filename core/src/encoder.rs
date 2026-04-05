/// OVM Encoder
///
/// RGB → YCbCr 4:2:0 → 12-mode intra prediction (RDO)
///   → per-block adaptive quantization → DCT → AC RLE → rANS → bitstream

use crate::{
    colorspace::rgb_to_planes,
    transform::{dct2d, idct2d, extract_block, write_block},
    predict::{Neighbors, Block, compute_residual, predict, reconstruct, IntraMode},
    quantize::{
        adaptive_qtable, dequantize_block, quantize_block,
        perceptual_scale, scale_to_level, level_to_scale,
        BASE_LUMA_QT, BASE_CHROMA_QT,
    },
    entropy::{FreqTable, RansEncoder},
    bitstream::{OvmHeader, PlaneStreams, write_header, write_plane_streams, write_block_modes},
    rle::{RlePair, encode_ac, split_dc_ac},
    BLOCK_SIZE,
};

pub struct EncodeConfig {
    pub quality: u8,
}

impl Default for EncodeConfig {
    fn default() -> Self {
        Self { quality: 80 }
    }
}

pub fn encode(rgb: &[u8], width: usize, height: usize, config: &EncodeConfig) -> Vec<u8> {
    assert_eq!(rgb.len(), width * height * 3);

    let (y_plane, cb_plane, cr_plane) = rgb_to_planes(rgb, width, height);

    let cw = width  / 2;
    let ch = height / 2;

    // Adaptive quantization only for luma — chroma uses global qtable.
    // Adaptive chroma makes color accuracy worse at high-contrast boundaries.
    let (y_dc,  y_runs,  y_vals,  y_modes)  = encode_plane(&y_plane,  width, height, &BASE_LUMA_QT,   config.quality, true);
    let (cb_dc, cb_runs, cb_vals, cb_modes) = encode_plane(&cb_plane, cw,    ch,     &BASE_CHROMA_QT, config.quality, false);
    let (cr_dc, cr_runs, cr_vals, cr_modes) = encode_plane(&cr_plane, cw,    ch,     &BASE_CHROMA_QT, config.quality, false);

    let y_ps  = build_plane_streams(&y_dc,  &y_runs,  &y_vals);
    let cb_ps = build_plane_streams(&cb_dc, &cb_runs, &cb_vals);
    let cr_ps = build_plane_streams(&cr_dc, &cr_runs, &cr_vals);

    let mut out = Vec::new();

    write_header(&mut out, &OvmHeader {
        width:   width  as u16,
        height:  height as u16,
        quality: config.quality,
    }).unwrap();

    write_plane_streams(&mut out, &y_ps).unwrap();
    write_plane_streams(&mut out, &cb_ps).unwrap();
    write_plane_streams(&mut out, &cr_ps).unwrap();

    let mut all_modes = y_modes;
    all_modes.extend_from_slice(&cb_modes);
    all_modes.extend_from_slice(&cr_modes);
    write_block_modes(&mut out, &all_modes).unwrap();

    out
}

/// Compress one image plane with per-block adaptive quantization.
///
/// Returns (dc_vals, ac_runs, ac_vals, packed_modes).
/// packed_modes byte: [7:4] = perceptual scale level (0-15), [3:0] = intra mode (0-11)
/// Every block emits exactly one EOB sentinel at the end of its AC stream.
fn encode_plane(
    plane:    &[f32],
    width:    usize,
    height:   usize,
    base_qt:  &[u8; 64],
    quality:  u8,
    adaptive: bool,   // true = per-block perceptual scale; false = global qtable
) -> (Vec<i16>, Vec<i16>, Vec<i16>, Vec<u8>) {
    let blocks_x = (width  + BLOCK_SIZE - 1) / BLOCK_SIZE;
    let blocks_y = (height + BLOCK_SIZE - 1) / BLOCK_SIZE;
    let n_blocks  = blocks_x * blocks_y;

    // Pass 1: compute per-block perceptual scales.
    //
    // Combines variance and gradient energy to separate smooth, edge, and texture
    // blocks. Normalization to mean=1.0 keeps the overall quality budget on target.
    let blocks: Vec<[f32; 64]> = (0..blocks_y)
        .flat_map(|by| (0..blocks_x).map(move |bx| (by, bx)))
        .map(|(by, bx)| extract_block(plane, width, height, by, bx))
        .collect();

    let variances:  Vec<f32> = blocks.iter().map(|b| variance(b)).collect();
    let edges:      Vec<f32> = blocks.iter().map(|b| gradient_energy(b)).collect();
    let mean_var  = variances.iter().sum::<f32>() / n_blocks as f32;
    let mean_edge = edges.iter().sum::<f32>()     / n_blocks as f32;

    let p_scales: Vec<f32> = if adaptive {
        let raw_scales: Vec<f32> = variances.iter().zip(edges.iter())
            .map(|(&v, &e)| perceptual_scale(v, mean_var, e, mean_edge))
            .collect();
        let scale_mean = raw_scales.iter().sum::<f32>() / n_blocks as f32;
        raw_scales.iter()
            .map(|&s| if scale_mean > 0.0 { (s / scale_mean).clamp(0.5, 2.0) } else { 1.0 })
            .collect()
    } else {
        vec![1.0f32; n_blocks]
    };

    // Pass 2: encode blocks.
    let mut dc_vals = Vec::with_capacity(n_blocks);
    let mut ac_runs = Vec::new();
    let mut ac_vals = Vec::new();
    let mut modes   = Vec::with_capacity(n_blocks);

    let mut recon_plane = vec![128f32; width * height];

    for by in 0..blocks_y {
        for bx in 0..blocks_x {
            let block_idx = by * blocks_x + bx;
            let p_scale   = p_scales[block_idx];
            let scale_lvl = scale_to_level(p_scale);
            // Use the quantized scale so encoder and decoder use identical qtables.
            // Without this, recon_plane diverges from the decoder's state.
            let p_scale_q = level_to_scale(scale_lvl);
            let qtable    = adaptive_qtable(base_qt, quality, p_scale_q);
            let block     = blocks[block_idx];

            let neighbors = Neighbors::extract(&recon_plane, width, height, by, bx);
            let mode      = best_mode_rdo(&block, &neighbors, &qtable);
            let pred      = predict(mode, &neighbors);
            let residual  = compute_residual(&block, &pred);
            let dct       = dct2d(&residual);
            let qblock    = quantize_block(&dct, &qtable);

            let (dc, ac) = split_dc_ac(&qblock);
            dc_vals.push(dc);

            let mut pairs = encode_ac(&ac);
            if !pairs.last().map(|p| p.is_eob()).unwrap_or(false) {
                pairs.push(RlePair::eob());
            }
            for pair in &pairs {
                ac_runs.push(pair.run as i16);
                ac_vals.push(pair.value);
            }

            // Simulate decoder to keep recon_plane in sync.
            let dequant     = dequantize_block(&qblock, &qtable);
            let recon_res   = idct2d(&dequant);
            let recon_block = reconstruct(&recon_res, &pred);
            write_block(&mut recon_plane, width, height, by, bx, &recon_block);

            // Pack scale level (4 bits) + mode (4 bits) into one byte.
            modes.push((scale_lvl << 4) | (mode as u8 & 0x0F));
        }
    }

    (dc_vals, ac_runs, ac_vals, modes)
}

/// Variance of a 64-element block.
fn variance(block: &Block) -> f32 {
    let mean = block.iter().sum::<f32>() / 64.0;
    block.iter().map(|&v| (v - mean).powi(2)).sum::<f32>() / 64.0
}

/// Sum of squared horizontal + vertical gradients, normalized per sample.
/// High for edge-dominated blocks, moderate for texture, low for smooth regions.
fn gradient_energy(block: &Block) -> f32 {
    let mut sum = 0f32;
    for y in 0..8usize {
        for x in 0..8usize {
            let dx = if x + 1 < 8 { block[y * 8 + x + 1] - block[y * 8 + x] } else { 0.0 };
            let dy = if y + 1 < 8 { block[(y + 1) * 8 + x] - block[y * 8 + x] } else { 0.0 };
            sum += dx * dx + dy * dy;
        }
    }
    sum / 112.0  // 7*8 + 8*7 interior gradient pairs
}

/// Pick the intra mode that minimizes D + λ·R over all 12 modes.
///   D = Parseval distortion: ||dct − dequant||² / 64
///   R = non-zero AC count + 2
///   λ = mean_step × 0.5
fn best_mode_rdo(original: &Block, neighbors: &Neighbors, qtable: &[f32; 64]) -> IntraMode {
    let mean_step = qtable.iter().sum::<f32>() / 64.0;
    let lambda    = mean_step * 0.5_f32;

    let mut best      = IntraMode::Dc;
    let mut best_cost = f32::MAX;

    for &mode in IntraMode::all() {
        let pred     = predict(mode, neighbors);
        let residual = compute_residual(original, &pred);
        let dct      = dct2d(&residual);
        let qblock   = quantize_block(&dct, qtable);

        let dequant    = dequantize_block(&qblock, qtable);
        let distortion = dct.iter().zip(dequant.iter())
            .map(|(d, q)| (d - q).powi(2))
            .sum::<f32>() / 64.0;

        let (_, ac) = split_dc_ac(&qblock);
        let rate = (ac.iter().filter(|&&v| v != 0).count() + 2) as f32;

        let cost = distortion + lambda * rate;
        if cost < best_cost {
            best_cost = cost;
            best      = mode;
        }
    }

    best
}

fn build_plane_streams(dc: &[i16], runs: &[i16], vals: &[i16]) -> PlaneStreams {
    let dc_ft  = FreqTable::from_data(dc);
    let run_ft = FreqTable::from_data(runs);
    let val_ft = FreqTable::from_data(vals);

    let (dc_nfreq,  dc_ncum)  = dc_ft.normalized();
    let (run_nfreq, run_ncum) = run_ft.normalized();
    let (val_nfreq, val_ncum) = val_ft.normalized();

    let dc_data  = RansEncoder::encode_block(dc,   &dc_nfreq,  &dc_ncum);
    let run_data = RansEncoder::encode_block(runs, &run_nfreq, &run_ncum);
    let val_data = RansEncoder::encode_block(vals, &val_nfreq, &val_ncum);

    PlaneStreams {
        dc_nfreq, run_nfreq, val_nfreq,
        dc_count:  dc.len(),
        run_count: runs.len(),
        val_count: vals.len(),
        dc_data, run_data, val_data,
    }
}
