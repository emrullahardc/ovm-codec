/// Run-Length Encoding for zigzag-ordered DCT AC coefficients.
///
/// Scheme (JPEG-inspired but simplified):
///   Each non-zero AC coefficient is represented as a (run, value) pair:
///     run:   number of zero coefficients preceding this one (0-63)
///     value: the non-zero i16 coefficient
///   The block ends with an EOB (End-of-Block) sentinel: run=255, value=0.
///   If all remaining ACs are zero after a coefficient, EOB is emitted.
///
/// Separate symbol streams for runs and values allow rANS to model them
/// independently, improving compression since their distributions differ.

/// EOB marker run value (chosen to be outside [0, 63] for clarity).
pub const EOB_RUN: u8 = 255;

#[derive(Debug, Clone, PartialEq)]
pub struct RlePair {
    pub run:   u8,   // zero count before this coefficient
    pub value: i16,  // non-zero coefficient (or 0 for EOB)
}

impl RlePair {
    pub fn eob() -> Self {
        Self { run: EOB_RUN, value: 0 }
    }

    pub fn is_eob(&self) -> bool {
        self.run == EOB_RUN
    }
}

/// Encode 63 AC coefficients (zigzag positions 1..63) into RLE pairs.
/// DC (position 0) is handled separately via delta coding.
pub fn encode_ac(ac: &[i16; 63]) -> Vec<RlePair> {
    let mut pairs = Vec::new();
    let mut run = 0u8;

    for &v in ac.iter() {
        if v == 0 {
            run = run.saturating_add(1);
        } else {
            pairs.push(RlePair { run, value: v });
            run = 0;
        }
    }

    // Emit EOB only if there were trailing zeros (saves space when block is dense).
    if run > 0 {
        pairs.push(RlePair::eob());
    }

    pairs
}

/// Decode RLE pairs back into 63 AC coefficients.
pub fn decode_ac(pairs: &[RlePair]) -> [i16; 63] {
    let mut ac = [0i16; 63];
    let mut pos = 0usize;

    for pair in pairs {
        if pair.is_eob() {
            break;
        }
        pos += pair.run as usize;
        if pos < 63 {
            ac[pos] = pair.value;
            pos += 1;
        }
    }

    ac
}

/// Split a full 64-element zigzag block into (dc, ac[63]).
pub fn split_dc_ac(block: &[i16; 64]) -> (i16, [i16; 63]) {
    let mut ac = [0i16; 63];
    ac.copy_from_slice(&block[1..]);
    (block[0], ac)
}

/// Merge dc and ac[63] back into a 64-element zigzag block.
pub fn merge_dc_ac(dc: i16, ac: &[i16; 63]) -> [i16; 64] {
    let mut block = [0i16; 64];
    block[0] = dc;
    block[1..].copy_from_slice(ac);
    block
}

/// Flatten RLE pairs into two parallel arrays: runs and values.
/// Used to feed separate rANS streams.
pub fn flatten_pairs(pairs: &[RlePair]) -> (Vec<u8>, Vec<i16>) {
    let runs:   Vec<u8>  = pairs.iter().map(|p| p.run).collect();
    let values: Vec<i16> = pairs.iter().map(|p| p.value).collect();
    (runs, values)
}

/// Reconstruct RLE pairs from parallel run/value arrays.
pub fn unflatten_pairs(runs: &[u8], values: &[i16]) -> Vec<RlePair> {
    assert_eq!(runs.len(), values.len());
    runs.iter().zip(values.iter())
        .map(|(&r, &v)| RlePair { run: r, value: v })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rle_sparse_block() {
        let mut ac = [0i16; 63];
        ac[0]  = 5;
        ac[5]  = -3;
        ac[62] = 1;

        let pairs   = encode_ac(&ac);
        let decoded = decode_ac(&pairs);
        assert_eq!(decoded, ac);
    }

    #[test]
    fn rle_all_zero_block() {
        let ac = [0i16; 63];
        let pairs = encode_ac(&ac);
        // One EOB only
        assert_eq!(pairs.len(), 1);
        assert!(pairs[0].is_eob());
        assert_eq!(decode_ac(&pairs), ac);
    }

    #[test]
    fn rle_dense_block() {
        // All values are non-zero: +1 shift guarantees no zeros and no trailing EOB.
        let ac: [i16; 63] = std::array::from_fn(|i| (i as i16 % 5) + 1);
        let pairs   = encode_ac(&ac);
        let decoded = decode_ac(&pairs);
        assert_eq!(decoded, ac);
        // No trailing zeros → encode_ac must not emit an EOB.
        assert!(!pairs.last().unwrap().is_eob());
    }

    #[test]
    fn split_merge_roundtrip() {
        let block: [i16; 64] = std::array::from_fn(|i| i as i16);
        let (dc, ac) = split_dc_ac(&block);
        let merged   = merge_dc_ac(dc, &ac);
        assert_eq!(merged, block);
    }

    #[test]
    fn flatten_unflatten_roundtrip() {
        let ac = {
            let mut a = [0i16; 63];
            a[0] = 10; a[3] = -5; a[10] = 2;
            a
        };
        let pairs     = encode_ac(&ac);
        let (runs, vals) = flatten_pairs(&pairs);
        let pairs2    = unflatten_pairs(&runs, &vals);
        let decoded   = decode_ac(&pairs2);
        assert_eq!(decoded, ac);
    }
}
