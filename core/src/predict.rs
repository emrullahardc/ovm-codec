/// Intra Prediction — AV1/H.265 inspired + inter-block copy modes
///
/// Each 8×8 block is predicted from its already-reconstructed neighbors.
/// Only the residual (original − prediction) is encoded.
///
/// Modes:
///   0  DC         block mean from left + top neighbor edges
///   1  Planar     bilinear interpolation toward bottom-right corner
///   2  Horizontal each row copied from left edge pixel
///   3  Vertical   each column copied from top edge pixel
///   4  DC_LEFT    mean of left edge only
///   5  DC_TOP     mean of top edge only
///   6  D45        45° diagonal (top-right → bottom-left)
///   7  D135       135° diagonal (top-left corner → bottom-right)
///   8  D67        67.5° (steeper diagonal, mostly vertical)
///   9  D157       157.5° (shallower diagonal, mostly horizontal)
///  10  CopyLeft   full left block as prediction (inter-block copy)
///  11  CopyTop    full top block as prediction (inter-block copy)
///
/// CopyLeft/CopyTop encode block-to-block differences rather than
/// deviations from a local average, which is much more effective for
/// smooth gradients and textures:
///   - DC mode on a gradient: residual has non-zero low-freq AC terms
///   - CopyLeft on the same gradient: residual ≈ constant offset → single DC
///     coefficient of magnitude 1, all AC = 0 → near-empty RLE stream

pub const N: usize = 8;

pub type Block = [f32; 64];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum IntraMode {
    Dc         = 0,
    Planar     = 1,
    Horizontal = 2,
    Vertical   = 3,
    DcLeft     = 4,
    DcTop      = 5,
    D45        = 6,
    D135       = 7,
    D67        = 8,
    D157       = 9,
    CopyLeft   = 10,
    CopyTop    = 11,
}

impl IntraMode {
    pub fn from_u8(v: u8) -> Self {
        match v {
            0  => Self::Dc,
            1  => Self::Planar,
            2  => Self::Horizontal,
            3  => Self::Vertical,
            4  => Self::DcLeft,
            5  => Self::DcTop,
            6  => Self::D45,
            7  => Self::D135,
            8  => Self::D67,
            9  => Self::D157,
            10 => Self::CopyLeft,
            11 => Self::CopyTop,
            _  => Self::Dc,
        }
    }

    pub fn all() -> &'static [IntraMode] {
        &[
            IntraMode::Dc,
            IntraMode::Planar,
            IntraMode::Horizontal,
            IntraMode::Vertical,
            IntraMode::DcLeft,
            IntraMode::DcTop,
            IntraMode::D45,
            IntraMode::D135,
            IntraMode::D67,
            IntraMode::D157,
            IntraMode::CopyLeft,
            IntraMode::CopyTop,
        ]
    }
}

/// Neighbor context for intra prediction.
///
/// Edge arrays (left, top, top_left) are used by the classical intra modes.
/// Full reconstructed blocks (left_block, top_block) are used by the copy
/// modes and provide much better predictions when adjacent blocks are similar.
#[derive(Clone)]
pub struct Neighbors {
    pub left:       Option<[f32; N]>,     // 8 pixels from left edge (top→bottom)
    pub top:        Option<[f32; N]>,     // 8 pixels from top edge (left→right)
    pub top_left:   Option<f32>,          // corner pixel
    pub left_block: Option<Block>,        // full reconstructed left block
    pub top_block:  Option<Block>,        // full reconstructed top block
}

impl Neighbors {
    pub fn extract(
        plane:        &[f32],
        plane_width:  usize,
        plane_height: usize,
        block_row:    usize,
        block_col:    usize,
    ) -> Self {
        let bx = block_col * N;
        let by = block_row * N;

        let left = if bx > 0 {
            Some(std::array::from_fn(|r| {
                let row = (by + r).min(plane_height - 1);
                plane[row * plane_width + bx - 1]
            }))
        } else {
            None
        };

        let top = if by > 0 {
            Some(std::array::from_fn(|c| {
                let col = (bx + c).min(plane_width - 1);
                plane[(by - 1) * plane_width + col]
            }))
        } else {
            None
        };

        let top_left = if bx > 0 && by > 0 {
            Some(plane[(by - 1) * plane_width + bx - 1])
        } else {
            None
        };

        // Extract full reconstructed blocks for copy modes.
        // These are always read from the already-decoded part of the plane.
        let left_block = if bx > 0 {
            let lbx = bx - N;
            Some(std::array::from_fn(|i| {
                let r = i / N;
                let c = i % N;
                let row = (by + r).min(plane_height - 1);
                let col = (lbx + c).min(plane_width - 1);
                plane[row * plane_width + col]
            }))
        } else {
            None
        };

        let top_block = if by > 0 {
            let tby = by - N;
            Some(std::array::from_fn(|i| {
                let r = i / N;
                let c = i % N;
                let row = (tby + r).min(plane_height - 1);
                let col = (bx + c).min(plane_width - 1);
                plane[row * plane_width + col]
            }))
        } else {
            None
        };

        Self { left, top, top_left, left_block, top_block }
    }
}

pub fn predict(mode: IntraMode, neighbors: &Neighbors) -> Block {
    match mode {
        IntraMode::Dc         => predict_dc(neighbors),
        IntraMode::Planar     => predict_planar(neighbors),
        IntraMode::Horizontal => predict_horizontal(neighbors),
        IntraMode::Vertical   => predict_vertical(neighbors),
        IntraMode::DcLeft     => predict_dc_left(neighbors),
        IntraMode::DcTop      => predict_dc_top(neighbors),
        IntraMode::D45        => predict_d45(neighbors),
        IntraMode::D135       => predict_d135(neighbors),
        IntraMode::D67        => predict_d67(neighbors),
        IntraMode::D157       => predict_d157(neighbors),
        IntraMode::CopyLeft   => predict_copy_left(neighbors),
        IntraMode::CopyTop    => predict_copy_top(neighbors),
    }
}

fn predict_dc(nb: &Neighbors) -> Block {
    let mut sum = 0f32;
    let mut count = 0usize;
    if let Some(left) = &nb.left { sum += left.iter().sum::<f32>(); count += N; }
    if let Some(top)  = &nb.top  { sum += top.iter().sum::<f32>();  count += N; }
    let dc = if count > 0 { sum / count as f32 } else { 128.0 };
    [dc; 64]
}

fn predict_dc_left(nb: &Neighbors) -> Block {
    let dc = nb.left.as_ref().map(|l| l.iter().sum::<f32>() / N as f32).unwrap_or(128.0);
    [dc; 64]
}

fn predict_dc_top(nb: &Neighbors) -> Block {
    let dc = nb.top.as_ref().map(|t| t.iter().sum::<f32>() / N as f32).unwrap_or(128.0);
    [dc; 64]
}

fn predict_horizontal(nb: &Neighbors) -> Block {
    let mut block = [128f32; 64];
    if let Some(left) = &nb.left {
        for r in 0..N {
            let v = left[r];
            for c in 0..N { block[r * N + c] = v; }
        }
    }
    block
}

fn predict_vertical(nb: &Neighbors) -> Block {
    let mut block = [128f32; 64];
    if let Some(top) = &nb.top {
        for r in 0..N {
            for c in 0..N { block[r * N + c] = top[c]; }
        }
    }
    block
}

fn predict_planar(nb: &Neighbors) -> Block {
    let left      = nb.left.unwrap_or([128f32; N]);
    let top       = nb.top.unwrap_or([128f32; N]);
    let bot_right = (left[N - 1] + top[N - 1]) / 2.0;
    let mut block = [0f32; 64];
    for r in 0..N {
        for c in 0..N {
            let h = ((N - 1 - c) as f32 * left[r] + (c + 1) as f32 * bot_right) / N as f32;
            let v = ((N - 1 - r) as f32 * top[c]  + (r + 1) as f32 * bot_right) / N as f32;
            block[r * N + c] = (h + v) / 2.0;
        }
    }
    block
}

/// D45 — 45° diagonal: anti-diagonals sample the top edge.
fn predict_d45(nb: &Neighbors) -> Block {
    let top = nb.top.unwrap_or([128f32; N]);
    let mut block = [128f32; 64];
    for r in 0..N {
        for c in 0..N {
            block[r * N + c] = top[(r + c + 1).min(N - 1)];
        }
    }
    block
}

/// D135 — 135° diagonal: diagonals meet at the top-left corner.
fn predict_d135(nb: &Neighbors) -> Block {
    let top  = nb.top.unwrap_or([128f32; N]);
    let left = nb.left.unwrap_or([128f32; N]);
    let tl   = nb.top_left.unwrap_or(128.0);
    let mut block = [128f32; 64];
    for r in 0..N {
        for c in 0..N {
            block[r * N + c] = match c.cmp(&r) {
                std::cmp::Ordering::Greater => top[c - r - 1],
                std::cmp::Ordering::Less    => left[r - c - 1],
                std::cmp::Ordering::Equal   => tl,
            };
        }
    }
    block
}

/// D67 — 67.5°: steeper diagonal, mostly vertical.
fn predict_d67(nb: &Neighbors) -> Block {
    let top = nb.top.unwrap_or([128f32; N]);
    let mut block = [128f32; 64];
    for r in 0..N {
        for c in 0..N {
            block[r * N + c] = top[(c + (r + 1) / 2).min(N - 1)];
        }
    }
    block
}

/// D157 — 157.5°: shallower diagonal, mostly horizontal.
fn predict_d157(nb: &Neighbors) -> Block {
    let left = nb.left.unwrap_or([128f32; N]);
    let mut block = [128f32; 64];
    for r in 0..N {
        for c in 0..N {
            block[r * N + c] = left[(r + (c + 1) / 2).min(N - 1)];
        }
    }
    block
}

/// CopyLeft — predict the current block as the full reconstructed block
/// immediately to the left.  For smooth gradients and textures the residual
/// collapses to a near-constant offset (single DC coefficient), yielding an
/// almost-empty AC stream — far better than any edge-based intra mode.
fn predict_copy_left(nb: &Neighbors) -> Block {
    nb.left_block.unwrap_or([128f32; 64])
}

/// CopyTop — predict the current block as the full reconstructed block
/// immediately above.
fn predict_copy_top(nb: &Neighbors) -> Block {
    nb.top_block.unwrap_or([128f32; 64])
}

/// Select the intra mode with the lowest MSE residual.
pub fn best_mode(original: &Block, neighbors: &Neighbors) -> IntraMode {
    let mut best = IntraMode::Dc;
    let mut best_mse = f32::MAX;

    for &mode in IntraMode::all() {
        let pred = predict(mode, neighbors);
        let mse: f32 = original.iter()
            .zip(pred.iter())
            .map(|(o, p)| (o - p).powi(2))
            .sum::<f32>()
            / 64.0;

        if mse < best_mse {
            best_mse = mse;
            best = mode;
        }
    }

    best
}

pub fn compute_residual(original: &Block, prediction: &Block) -> Block {
    std::array::from_fn(|i| original[i] - prediction[i])
}

pub fn reconstruct(residual: &Block, prediction: &Block) -> Block {
    std::array::from_fn(|i| residual[i] + prediction[i])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn full_neighbors(val: f32) -> Neighbors {
        Neighbors {
            left:       Some([val; N]),
            top:        Some([val; N]),
            top_left:   Some(val),
            left_block: Some([val; 64]),
            top_block:  Some([val; 64]),
        }
    }

    #[test]
    fn dc_prediction_flat() {
        let nb = full_neighbors(100.0);
        let pred = predict(IntraMode::Dc, &nb);
        assert!((pred[0] - 100.0).abs() < 0.5);
        assert!((pred[63] - 100.0).abs() < 0.5);
    }

    #[test]
    fn residual_roundtrip() {
        let original: Block = std::array::from_fn(|i| i as f32);
        let nb = full_neighbors(64.0);
        let pred = predict(IntraMode::Dc, &nb);
        let res  = compute_residual(&original, &pred);
        let recon = reconstruct(&res, &pred);
        for i in 0..64 {
            assert!((original[i] - recon[i]).abs() < 1e-4);
        }
    }

    #[test]
    fn best_mode_selects_something() {
        let original: Block = std::array::from_fn(|i| i as f32);
        let nb = full_neighbors(32.0);
        let mode = best_mode(&original, &nb);
        let _ = predict(mode, &nb);
    }

    #[test]
    fn all_modes_finite() {
        let nb = full_neighbors(200.0);
        for &mode in IntraMode::all() {
            let pred = predict(mode, &nb);
            assert!(pred.iter().all(|&v| v.is_finite()), "mode {:?} produced non-finite values", mode);
        }
    }

    #[test]
    fn copy_left_returns_left_block() {
        let nb = Neighbors {
            left:       Some([10f32; N]),
            top:        Some([20f32; N]),
            top_left:   Some(15.0),
            left_block: Some([42f32; 64]),
            top_block:  Some([99f32; 64]),
        };
        let pred = predict(IntraMode::CopyLeft, &nb);
        assert!(pred.iter().all(|&v| (v - 42.0).abs() < 1e-5));
    }

    #[test]
    fn d135_uses_topleft_on_diagonal() {
        let nb = Neighbors {
            left:       Some([10f32; N]),
            top:        Some([20f32; N]),
            top_left:   Some(99.0),
            left_block: None,
            top_block:  None,
        };
        let pred = predict(IntraMode::D135, &nb);
        for i in 0..N {
            assert!((pred[i * N + i] - 99.0).abs() < 0.5, "D135 diagonal at ({i},{i})");
        }
    }
}
