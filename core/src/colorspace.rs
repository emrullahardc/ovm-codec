/// RGB to YCbCr (BT.601 full range)
/// Y  in [0, 255]
/// Cb in [0, 255]  (128 = neutral)
/// Cr in [0, 255]  (128 = neutral)
#[inline(always)]
pub fn rgb_to_ycbcr(r: u8, g: u8, b: u8) -> (u8, u8, u8) {
    let r = r as f32;
    let g = g as f32;
    let b = b as f32;

    let y  =  0.299 * r + 0.587 * g + 0.114 * b;
    let cb = -0.168736 * r - 0.331264 * g + 0.5 * b + 128.0;
    let cr =  0.5 * r - 0.418688 * g - 0.081312 * b + 128.0;

    (y.round() as u8, cb.round() as u8, cr.round() as u8)
}

/// YCbCr to RGB
#[inline(always)]
pub fn ycbcr_to_rgb(y: u8, cb: u8, cr: u8) -> (u8, u8, u8) {
    let y  = y as f32;
    let cb = cb as f32 - 128.0;
    let cr = cr as f32 - 128.0;

    let r = y + 1.402 * cr;
    let g = y - 0.344136 * cb - 0.714136 * cr;
    let b = y + 1.772 * cb;

    let clamp = |v: f32| v.round().clamp(0.0, 255.0) as u8;
    (clamp(r), clamp(g), clamp(b))
}

/// Interleaved RGB buffer to 3 planar channels with 4:2:0 chroma downsampling.
/// Returns (Y plane, Cb plane, Cr plane).
/// Y  = width * height
/// Cb = (width/2) * (height/2)
/// Cr = (width/2) * (height/2)
pub fn rgb_to_planes(rgb: &[u8], width: usize, height: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    assert_eq!(rgb.len(), width * height * 3);

    let mut y_plane  = vec![0f32; width * height];
    let mut cb_plane = vec![0f32; (width / 2) * (height / 2)];
    let mut cr_plane = vec![0f32; (width / 2) * (height / 2)];

    // Y: full resolution
    for row in 0..height {
        for col in 0..width {
            let idx = (row * width + col) * 3;
            let (y, _, _) = rgb_to_ycbcr(rgb[idx], rgb[idx + 1], rgb[idx + 2]);
            y_plane[row * width + col] = y as f32;
        }
    }

    // Cb/Cr: 4:2:0 — average the 2×2 block (reduces color bleeding at edges)
    let cw = width / 2;
    for row in (0..height).step_by(2) {
        for col in (0..width).step_by(2) {
            let mut cb_sum = 0f32;
            let mut cr_sum = 0f32;
            let mut count  = 0f32;
            for dr in 0..2usize {
                for dc in 0..2usize {
                    let r = (row + dr).min(height - 1);
                    let c = (col + dc).min(width  - 1);
                    let idx = (r * width + c) * 3;
                    let (_, cb, cr) = rgb_to_ycbcr(rgb[idx], rgb[idx + 1], rgb[idx + 2]);
                    cb_sum += cb as f32;
                    cr_sum += cr as f32;
                    count  += 1.0;
                }
            }
            let ci = (row / 2) * cw + (col / 2);
            cb_plane[ci] = cb_sum / count;
            cr_plane[ci] = cr_sum / count;
        }
    }

    (y_plane, cb_plane, cr_plane)
}

/// Planar YCbCr 4:2:0 to interleaved RGB
pub fn planes_to_rgb(
    y_plane: &[f32],
    cb_plane: &[f32],
    cr_plane: &[f32],
    width: usize,
    height: usize,
) -> Vec<u8> {
    let mut rgb = vec![0u8; width * height * 3];

    for row in 0..height {
        for col in 0..width {
            let y = y_plane[row * width + col];
            let cw = width / 2;
            let ci = (row / 2) * cw + (col / 2);
            let cb = cb_plane[ci];
            let cr = cr_plane[ci];

            let (r, g, b) = ycbcr_to_rgb(
                y.round().clamp(0.0, 255.0) as u8,
                cb.round().clamp(0.0, 255.0) as u8,
                cr.round().clamp(0.0, 255.0) as u8,
            );

            let idx = (row * width + col) * 3;
            rgb[idx]     = r;
            rgb[idx + 1] = g;
            rgb[idx + 2] = b;
        }
    }

    rgb
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_white() {
        let (y, cb, cr) = rgb_to_ycbcr(255, 255, 255);
        let (r, g, b) = ycbcr_to_rgb(y, cb, cr);
        assert!((r as i32 - 255).abs() <= 1);
        assert!((g as i32 - 255).abs() <= 1);
        assert!((b as i32 - 255).abs() <= 1);
    }

    #[test]
    fn roundtrip_black() {
        let (y, cb, cr) = rgb_to_ycbcr(0, 0, 0);
        let (r, g, b) = ycbcr_to_rgb(y, cb, cr);
        assert!((r as i32).abs() <= 1);
        assert!((g as i32).abs() <= 1);
        assert!((b as i32).abs() <= 1);
    }

    #[test]
    fn roundtrip_arbitrary() {
        let (y, cb, cr) = rgb_to_ycbcr(100, 150, 200);
        let (r, g, b) = ycbcr_to_rgb(y, cb, cr);
        assert!((r as i32 - 100).abs() <= 2);
        assert!((g as i32 - 150).abs() <= 2);
        assert!((b as i32 - 200).abs() <= 2);
    }
}
