/// OVM Decoder

use crate::{
    colorspace::planes_to_rgb,
    transform::{idct2d, write_block},
    predict::{Neighbors, predict, reconstruct, IntraMode},
    quantize::{adaptive_qtable, dequantize_block, level_to_scale, BASE_LUMA_QT, BASE_CHROMA_QT},
    entropy::{RansDecoder, ALPHABET},
    bitstream::{read_header, read_plane_streams, read_block_modes},
    rle::{RlePair, decode_ac, merge_dc_ac, EOB_RUN},
    BLOCK_SIZE,
};
use std::io::Cursor;

pub fn decode(data: &[u8]) -> (Vec<u8>, usize, usize) {
    let mut cur = Cursor::new(data);

    let header  = read_header(&mut cur).expect("invalid OVM header");
    let width   = header.width  as usize;
    let height  = header.height as usize;
    let quality = header.quality;
    let cw = width  / 2;
    let ch = height / 2;

    let y_ps  = read_plane_streams(&mut cur).unwrap();
    let cb_ps = read_plane_streams(&mut cur).unwrap();
    let cr_ps = read_plane_streams(&mut cur).unwrap();

    let all_modes = read_block_modes(&mut cur).unwrap();

    let y_dc   = decode_stream(y_ps.dc_data,  y_ps.dc_count,  &y_ps.dc_nfreq);
    let y_runs = decode_stream(y_ps.run_data, y_ps.run_count, &y_ps.run_nfreq);
    let y_vals = decode_stream(y_ps.val_data, y_ps.val_count, &y_ps.val_nfreq);

    let cb_dc   = decode_stream(cb_ps.dc_data,  cb_ps.dc_count,  &cb_ps.dc_nfreq);
    let cb_runs = decode_stream(cb_ps.run_data, cb_ps.run_count, &cb_ps.run_nfreq);
    let cb_vals = decode_stream(cb_ps.val_data, cb_ps.val_count, &cb_ps.val_nfreq);

    let cr_dc   = decode_stream(cr_ps.dc_data,  cr_ps.dc_count,  &cr_ps.dc_nfreq);
    let cr_runs = decode_stream(cr_ps.run_data, cr_ps.run_count, &cr_ps.run_nfreq);
    let cr_vals = decode_stream(cr_ps.val_data, cr_ps.val_count, &cr_ps.val_nfreq);

    let y_blocks_x  = (width  + BLOCK_SIZE - 1) / BLOCK_SIZE;
    let y_blocks_y  = (height + BLOCK_SIZE - 1) / BLOCK_SIZE;
    let cb_blocks_x = (cw     + BLOCK_SIZE - 1) / BLOCK_SIZE;
    let cb_blocks_y = (ch     + BLOCK_SIZE - 1) / BLOCK_SIZE;

    let y_mode_count  = y_blocks_x  * y_blocks_y;
    let cb_mode_count = cb_blocks_x * cb_blocks_y;
    let (y_modes,  rest)     = all_modes.split_at(y_mode_count .min(all_modes.len()));
    let (cb_modes, cr_modes) = rest.split_at(cb_mode_count.min(rest.len()));

    let y_plane  = decode_plane(&y_dc,  &y_runs,  &y_vals,  y_modes,  width, height, y_blocks_x,  y_blocks_y,  &BASE_LUMA_QT,   quality);
    let cb_plane = decode_plane(&cb_dc, &cb_runs, &cb_vals, cb_modes, cw,    ch,     cb_blocks_x, cb_blocks_y, &BASE_CHROMA_QT, quality);
    let cr_plane = decode_plane(&cr_dc, &cr_runs, &cr_vals, cr_modes, cw,    ch,     cb_blocks_x, cb_blocks_y, &BASE_CHROMA_QT, quality);

    let rgb = planes_to_rgb(&y_plane, &cb_plane, &cr_plane, width, height);
    (rgb, width, height)
}

fn decode_stream(data: Vec<u8>, count: usize, nfreq: &[u32; ALPHABET]) -> Vec<i16> {
    let ncum = build_cum(nfreq);
    RansDecoder::decode_block(data, count, nfreq, &ncum)
}

fn decode_plane(
    dc_vals:  &[i16],
    ac_runs:  &[i16],
    ac_vals:  &[i16],
    modes:    &[u8],       // packed: [7:4] = scale_level, [3:0] = intra_mode
    width:    usize,
    height:   usize,
    blocks_x: usize,
    blocks_y: usize,
    base_qt:  &[u8; 64],
    quality:  u8,
) -> Vec<f32> {
    let mut plane = vec![128f32; width * height];
    let mut dc_cursor = 0usize;
    let mut ac_cursor = 0usize;

    for by in 0..blocks_y {
        for bx in 0..blocks_x {
            let block_idx  = by * blocks_x + bx;
            let packed     = *modes.get(block_idx).unwrap_or(&0);
            let scale_lvl  = packed >> 4;
            let mode_byte  = packed & 0x0F;

            // Reconstruct per-block qtable from packed scale level.
            let p_scale = level_to_scale(scale_lvl);
            let qtable  = adaptive_qtable(base_qt, quality, p_scale);

            let dc = dc_vals.get(dc_cursor).copied().unwrap_or(0);
            dc_cursor += 1;

            let mut rle_pairs: Vec<RlePair> = Vec::new();
            loop {
                let run = ac_runs.get(ac_cursor).copied().unwrap_or(EOB_RUN as i16);
                let val = ac_vals.get(ac_cursor).copied().unwrap_or(0);
                ac_cursor += 1;
                let is_eob = run as u8 == EOB_RUN;
                rle_pairs.push(RlePair { run: run as u8, value: val });
                if is_eob || ac_cursor > ac_runs.len() { break; }
            }

            let ac     = decode_ac(&rle_pairs);
            let qblock = merge_dc_ac(dc, &ac);

            let dct      = dequantize_block(&qblock, &qtable);
            let residual = idct2d(&dct);

            let mode      = IntraMode::from_u8(mode_byte);
            let neighbors = Neighbors::extract(&plane, width, height, by, bx);
            let pred      = predict(mode, &neighbors);
            let recon     = reconstruct(&residual, &pred);

            write_block(&mut plane, width, height, by, bx, &recon);
        }
    }

    plane
}

fn build_cum(freq: &[u32; ALPHABET]) -> [u32; ALPHABET + 1] {
    let mut cum = [0u32; ALPHABET + 1];
    for i in 0..ALPHABET {
        cum[i + 1] = cum[i] + freq[i];
    }
    cum
}
