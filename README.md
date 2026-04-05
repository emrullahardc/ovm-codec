# ovm-codec

A lossy image codec written from scratch in Rust. Implements the full encode/decode pipeline: color conversion, DCT, intra prediction with rate-distortion optimization, adaptive quantization, run-length encoding, and rANS entropy coding.

## Performance

On photographic content (1280×720, quality=80):

| Format | Size |
|--------|------|
| PNG (lossless) | 1.7 MB |
| OVM | 266 KB |
| WebP | 213 KB |

Encode: ~84ms · Decode: ~24ms (release build, single thread, Apple M-series)

## Usage

```sh
# Encode
ovm encode photo.png photo.ovm --quality 80

# Decode
ovm decode photo.ovm photo.png

# Metadata
ovm info photo.ovm
```

Quality ranges from 1 (smallest) to 100 (highest). Default is 80.

## How it works

```
RGB → YCbCr 4:2:0
  → 8×8 block extraction
  → 12-mode intra prediction, mode selected by rate-distortion (D + λ·R)
  → DCT-II residual
  → per-block adaptive quantization (variance + gradient energy)
  → zigzag scan + AC run-length encoding
  → rANS entropy coding (three streams per plane: DC, AC runs, AC values)
  → OVM4 bitstream
```

**Intra prediction modes:** DC, Planar, Horizontal, Vertical, DC-Left, DC-Top, D45°, D135°, D67°, D157°, CopyLeft, CopyTop

**Adaptive quantization:** each block gets a perceptual scale factor based on its content type. Smooth regions get finer quantization (banding is visible there); textured regions get coarser quantization (errors are hidden by local detail); edge blocks get finer quantization (ringing near sharp edges is visible). Scale is normalized to mean=1.0 so the global quality level is preserved regardless of image content.

**RDO mode selection:** uses Parseval's theorem — for an orthonormal DCT, `||pixel_error||² = ||freq_error||²`, so distortion can be measured directly in DCT domain without inverting the transform.

## Build

```sh
cargo build --release -p ovm
./target/release/ovm --help
```

Requires Rust 1.70+. No system dependencies.

## Workspace layout

```
core/       ovm-core library (encoder, decoder, all codec modules)
cli/        ovm CLI binary
inference/  placeholder for future ML-based quantization
```

## License

MIT
