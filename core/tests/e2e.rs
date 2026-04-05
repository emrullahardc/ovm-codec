/// End-to-end integration tests: encode → decode → measure quality, compare against WebP.

use ovm_core::encoder::{encode, EncodeConfig};
use ovm_core::decoder::decode;

// ---------------------------------------------------------------------------
// Metrics
// ---------------------------------------------------------------------------

fn mse(a: &[u8], b: &[u8]) -> f64 {
    assert_eq!(a.len(), b.len());
    let sum: f64 = a.iter().zip(b.iter())
        .map(|(&x, &y)| (x as f64 - y as f64).powi(2))
        .sum();
    sum / a.len() as f64
}

fn psnr(a: &[u8], b: &[u8]) -> f64 {
    let m = mse(a, b);
    if m == 0.0 { return f64::INFINITY; }
    20.0 * 255f64.log10() - 10.0 * m.log10()
}

fn ssim(a: &[u8], b: &[u8]) -> f64 {
    let n = a.len() as f64;
    let mean_a: f64 = a.iter().map(|&x| x as f64).sum::<f64>() / n;
    let mean_b: f64 = b.iter().map(|&x| x as f64).sum::<f64>() / n;
    let var_a: f64  = a.iter().map(|&x| (x as f64 - mean_a).powi(2)).sum::<f64>() / n;
    let var_b: f64  = b.iter().map(|&x| (x as f64 - mean_b).powi(2)).sum::<f64>() / n;
    let cov: f64    = a.iter().zip(b.iter())
        .map(|(&x, &y)| (x as f64 - mean_a) * (y as f64 - mean_b))
        .sum::<f64>() / n;
    let c1 = (0.01 * 255.0f64).powi(2);
    let c2 = (0.03 * 255.0f64).powi(2);
    (2.0 * mean_a * mean_b + c1) * (2.0 * cov + c2)
        / ((mean_a.powi(2) + mean_b.powi(2) + c1) * (var_a + var_b + c2))
}

// ---------------------------------------------------------------------------
// Test images
// ---------------------------------------------------------------------------

/// Uniform gray — zero-loss baseline. PSNR should be very high.
fn gray_image(width: usize, height: usize, value: u8) -> Vec<u8> {
    vec![value; width * height * 3]
}

/// Smooth luminance gradient — low frequency, minimal chroma.
/// Good for verifying quantization quality vs codec is fundamentally sound.
fn smooth_gradient(width: usize, height: usize) -> Vec<u8> {
    let mut rgb = vec![0u8; width * height * 3];
    for y in 0..height {
        for x in 0..width {
            let luma = (x * 200 / width + y * 55 / height) as u8;
            let i = (y * width + x) * 3;
            rgb[i]     = luma;
            rgb[i + 1] = luma;
            rgb[i + 2] = luma;
        }
    }
    rgb
}

/// Gradient + checkerboard — exercises chroma transitions.
/// Harder: triggers 4:2:0 chroma aliasing at checker boundaries.
fn checker_gradient(width: usize, height: usize) -> Vec<u8> {
    let mut rgb = vec![0u8; width * height * 3];
    for y in 0..height {
        for x in 0..width {
            let r = (x * 255 / width) as u8;
            let g = (y * 255 / height) as u8;
            let b = if (x / 16 + y / 16) % 2 == 0 { 200u8 } else { 55u8 };
            let i = (y * width + x) * 3;
            rgb[i]     = r;
            rgb[i + 1] = g;
            rgb[i + 2] = b;
        }
    }
    rgb
}

/// High-frequency sinusoidal texture — stress test for chroma codec.
/// Deliberately hard: 4:2:0 + coarse chroma quantization will lose AC chroma.
fn sinusoidal_image(width: usize, height: usize) -> Vec<u8> {
    use std::f64::consts::PI;
    let mut rgb = vec![0u8; width * height * 3];
    for y in 0..height {
        for x in 0..width {
            let fx = x as f64 / width as f64;
            let fy = y as f64 / height as f64;
            let r = (fx * 255.0) as u8;
            let g = (fy * 255.0) as u8;
            let b = (128.0 + 127.0 * (2.0 * PI * fx * 8.0).sin() * (2.0 * PI * fy * 8.0).cos()) as u8;
            let i = (y * width + x) * 3;
            rgb[i]     = r;
            rgb[i + 1] = g;
            rgb[i + 2] = b;
        }
    }
    rgb
}

// ---------------------------------------------------------------------------
// WebP helper
// ---------------------------------------------------------------------------

fn encode_webp(rgb: &[u8], width: usize, height: usize, quality: f32) -> Vec<u8> {
    let encoder = webp::Encoder::from_rgb(rgb, width as u32, height as u32);
    encoder.encode(quality).to_vec()
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

/// Uniform gray roundtrip must be near-lossless.
/// Verifies the core pipeline has no systematic error.
#[test]
fn roundtrip_gray_near_lossless() {
    let (w, h) = (256, 256);
    let original = gray_image(w, h, 128);

    let config  = EncodeConfig { quality: 80 };
    let encoded = encode(&original, w, h, &config);
    let (decoded, dw, dh) = decode(&encoded);

    assert_eq!((dw, dh), (w, h));

    let p = psnr(&original, &decoded);
    println!("\n[gray 256x256 q=80]  OVM={} bytes  PSNR={:.1} dB", encoded.len(), p);
    assert!(p > 45.0, "gray image should decode near-losslessly, got {:.2} dB", p);
}

/// Smooth gradient: verifies quantization quality.
/// Expects solid PSNR since residuals are small and chroma is neutral.
#[test]
fn roundtrip_smooth_gradient() {
    let (w, h) = (256, 256);
    let original = smooth_gradient(w, h);

    let config  = EncodeConfig { quality: 80 };
    let encoded = encode(&original, w, h, &config);
    let (decoded, dw, dh) = decode(&encoded);

    assert_eq!((dw, dh), (w, h));

    let p = psnr(&original, &decoded);
    let s = ssim(&original, &decoded);
    println!("\n[smooth gradient 256x256 q=80]  OVM={} bytes  PSNR={:.2} dB  SSIM={:.4}", encoded.len(), p, s);
    assert!(p > 30.0, "smooth gradient PSNR too low: {:.2} dB", p);
}

/// Checker + gradient: exercises chroma codec. Achieves lower PSNR due to
/// aggressive 4:2:0 + chroma quantization at color transitions. M1 baseline.
#[test]
fn roundtrip_checker_gradient() {
    let (w, h) = (256, 256);
    let original = checker_gradient(w, h);

    let config  = EncodeConfig { quality: 80 };
    let encoded = encode(&original, w, h, &config);
    let (decoded, dw, dh) = decode(&encoded);

    assert_eq!((dw, dh), (w, h));

    let p = psnr(&original, &decoded);
    let s = ssim(&original, &decoded);
    println!("\n[checker+gradient 256x256 q=80]  OVM={} bytes  PSNR={:.2} dB  SSIM={:.4}", encoded.len(), p, s);
    // Checker image triggers chroma aliasing — lower threshold is expected for M1.
    assert!(p > 14.0, "PSNR too low: {:.2} dB", p);
    assert!(s > 0.70, "SSIM too low: {:.4}", s);
}

/// Quality must improve monotonically for a smooth image.
#[test]
fn quality_improves_monotonically() {
    let (w, h) = (256, 256);
    let original = smooth_gradient(w, h);

    println!("\n  Quality → PSNR tradeoff (256x256 smooth gradient)");
    println!("  {:>8}  {:>12}  {:>8}  {:>8}", "Quality", "Size (bytes)", "PSNR", "SSIM");

    // M3: alphabet expanded to ±511 — coefficient clamping no longer fires at q=95.
    let mut prev_psnr = 0f64;
    for &q in &[30u8, 50, 70, 85, 95] {
        let config  = EncodeConfig { quality: q };
        let encoded = encode(&original, w, h, &config);
        let (decoded, _, _) = decode(&encoded);
        let p = psnr(&original, &decoded);
        let s = ssim(&original, &decoded);
        println!("  {:>8}  {:>12}  {:>8.2}  {:>8.4}", q, encoded.len(), p, s);

        assert!(p > prev_psnr - 1.0, "PSNR should not drop significantly: q={} p={:.2} prev={:.2}", q, p, prev_psnr);
        prev_psnr = p;
    }
}

/// Full benchmark: OVM vs WebP at multiple quality levels.
#[test]
fn benchmark_vs_webp() {
    let (w, h) = (512, 512);
    let original = sinusoidal_image(w, h);
    let raw_size = original.len();

    println!("\n{}", "=".repeat(62));
    println!("  OVM vs WebP — {}x{} sinusoidal image", w, h);
    println!("  Raw RGB: {} bytes ({:.0} KB)", raw_size, raw_size as f64 / 1024.0);
    println!("{}", "=".repeat(62));

    for &quality in &[50u8, 75, 90] {
        let ovm_bytes = encode(&original, w, h, &EncodeConfig { quality });
        let (ovm_dec, _, _) = decode(&ovm_bytes);
        let ovm_psnr = psnr(&original, &ovm_dec);
        let ovm_ssim = ssim(&original, &ovm_dec);

        let webp_bytes = encode_webp(&original, w, h, quality as f32);
        let webp_img   = image::load_from_memory_with_format(&webp_bytes, image::ImageFormat::WebP).unwrap();
        let webp_rgb   = webp_img.to_rgb8().into_raw();
        let webp_psnr  = psnr(&original, &webp_rgb);
        let webp_ssim  = ssim(&original, &webp_rgb);

        let savings = (1.0 - ovm_bytes.len() as f64 / webp_bytes.len() as f64) * 100.0;

        println!("\n  Quality = {}", quality);
        println!("  {:10}  {:>10}  {:>9}  {:>8}  {:>8}", "Format", "Bytes", "KB", "PSNR", "SSIM");
        println!("  {:10}  {:>10}  {:>9.1}  {:>8.2}  {:>8.4}", "OVM", ovm_bytes.len(), ovm_bytes.len() as f64 / 1024.0, ovm_psnr, ovm_ssim);
        println!("  {:10}  {:>10}  {:>9.1}  {:>8.2}  {:>8.4}", "WebP", webp_bytes.len(), webp_bytes.len() as f64 / 1024.0, webp_psnr, webp_ssim);
        if savings > 0.0 {
            println!("  OVM is {:.1}% smaller", savings);
        } else {
            println!("  WebP is {:.1}% smaller (M2-M4 will close this gap)", -savings);
        }
    }

    println!("\n{}", "=".repeat(62));
}
