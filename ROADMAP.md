# OVM Codec — Roadmap

## Done

**Core pipeline**
- YCbCr 4:2:0 colorspace conversion
- 8×8 orthonormal DCT-II / IDCT-II (Parseval property used in RDO)
- 12-mode intra prediction: DC, Planar, H, V, DC-Left, DC-Top, D45, D135, D67, D157, CopyLeft, CopyTop
- Perceptual quantization tables (luma + chroma, JPEG-derived baseline)
- Zigzag scan + AC run-length encoding with EOB sentinel
- rANS entropy coder — three separate streams per plane (DC, AC runs, AC values)
- Sparse frequency table encoding in bitstream

**Rate-distortion optimization**
- Per-block mode selection minimizing D + λ·R (Parseval distortion, no IDCT needed)

**Adaptive quantization**
- Per-block perceptual scale from variance + gradient energy
- Smooth/edge/texture classification — scale normalized to preserve global quality budget
- 4-bit scale level packed into modes byte (zero overhead for signaling)
- rANS-compressed block modes

**CLI**
- `ovm encode <input.png> <output.ovm> [--quality 1-100]`
- `ovm decode <input.ovm> <output.png>`
- `ovm info <input.ovm>`

**Compression on real photos (1280×720, q=80)**
- OVM: ~266 KB — WebP: ~213 KB (~25% gap remaining)

## Up Next

- **Chroma from Luma (CfL) prediction** — use reconstructed luma to predict chroma residuals
- **Better RDO rate proxy** — estimate actual symbol entropy instead of nonzero AC count
- **SIMD DCT** — AVX2/NEON for ~4× transform throughput
- **Multi-threaded encoding** — row-parallel block processing with rayon
- **ML perceptual scale** — replace rule-based `perceptual_scale()` with a lightweight ONNX model trained on MS-SSIM loss

## Long-term

- Variable block sizes (4×4 / 8×8 / 16×16) with rate-distortion block partitioning
- C FFI bindings via cbindgen
- Formal benchmark suite: OVM vs JPEG vs WebP vs AVIF across quality levels and content types
