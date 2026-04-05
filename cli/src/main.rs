/// OVM CLI — encode and decode .ovm image files.
///
/// Usage:
///   ovm encode <INPUT> <OUTPUT> [--quality 1-100]
///   ovm decode <INPUT> <OUTPUT>
///   ovm info   <INPUT>

use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use clap::{Parser, Subcommand};
use image::{DynamicImage, RgbImage};
use ovm_core::{
    encoder::{encode, EncodeConfig},
    decoder::decode,
};

#[derive(Parser)]
#[command(name = "ovm", about = "OVM image codec — encode and decode .ovm files")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Encode an image (PNG/JPEG) to .ovm
    Encode {
        /// Input image (PNG or JPEG)
        input: PathBuf,
        /// Output .ovm file
        output: PathBuf,
        /// Quality 1-100 (default: 80)
        #[arg(short, long, default_value_t = 80)]
        quality: u8,
    },
    /// Decode a .ovm file to PNG
    Decode {
        /// Input .ovm file
        input: PathBuf,
        /// Output image (PNG)
        output: PathBuf,
    },
    /// Print metadata about a .ovm file
    Info {
        /// Input .ovm file
        input: PathBuf,
    },
}

fn main() {
    let cli = Cli::parse();
    match cli.command {
        Command::Encode { input, output, quality } => cmd_encode(&input, &output, quality),
        Command::Decode { input, output }          => cmd_decode(&input, &output),
        Command::Info   { input }                  => cmd_info(&input),
    }
}

fn cmd_encode(input: &PathBuf, output: &PathBuf, quality: u8) {
    let img = image::open(input)
        .unwrap_or_else(|e| die(&format!("cannot open '{}': {}", input.display(), e)));

    // Ensure dimensions are even (required for 4:2:0 chroma subsampling).
    let img = make_even(img);
    let rgb = img.to_rgb8();
    let (width, height) = (rgb.width() as usize, rgb.height() as usize);
    let pixels = rgb.into_raw();

    let config = EncodeConfig { quality };

    let t0 = Instant::now();
    let encoded = encode(&pixels, width, height, &config);
    let elapsed = t0.elapsed();

    fs::write(output, &encoded)
        .unwrap_or_else(|e| die(&format!("cannot write '{}': {}", output.display(), e)));

    let raw_kb   = (width * height * 3) as f64 / 1024.0;
    let enc_kb   = encoded.len() as f64 / 1024.0;
    let ratio    = raw_kb / enc_kb;

    println!("encoded  {}x{}  q={}  {:.1} KB → {:.1} KB  ({:.2}:1)  {:.1}ms",
        width, height, quality, raw_kb, enc_kb, ratio, elapsed.as_secs_f64() * 1000.0);
    println!("output   {}", output.display());
}

fn cmd_decode(input: &PathBuf, output: &PathBuf) {
    let data = fs::read(input)
        .unwrap_or_else(|e| die(&format!("cannot read '{}': {}", input.display(), e)));

    let t0 = Instant::now();
    let (pixels, width, height) = decode(&data);
    let elapsed = t0.elapsed();

    let img = RgbImage::from_raw(width as u32, height as u32, pixels)
        .unwrap_or_else(|| die("decoded pixel buffer has wrong size"));

    img.save(output)
        .unwrap_or_else(|e| die(&format!("cannot write '{}': {}", output.display(), e)));

    println!("decoded  {}x{}  {:.1} KB → PNG  {:.1}ms",
        width, height, data.len() as f64 / 1024.0, elapsed.as_secs_f64() * 1000.0);
    println!("output   {}", output.display());
}

fn cmd_info(input: &PathBuf) {
    let data = fs::read(input)
        .unwrap_or_else(|e| die(&format!("cannot read '{}': {}", input.display(), e)));

    // Parse just the header (first 7 bytes: magic[4] + width[2] + height[2] + quality[1]).
    // Re-use the public decoder to avoid duplicating header parsing.
    let (_, width, height) = decode(&data);
    let file_kb  = data.len() as f64 / 1024.0;
    let raw_kb   = (width * height * 3) as f64 / 1024.0;
    let ratio    = raw_kb / file_kb;

    println!("file     {}", input.display());
    println!("size     {:.2} KB  ({} bytes)", file_kb, data.len());
    println!("image    {}x{}", width, height);
    println!("raw RGB  {:.2} KB", raw_kb);
    println!("ratio    {:.2}:1  ({:.1}x compression)", ratio, ratio);
}

/// Crop image to even dimensions (required for 4:2:0 subsampling).
fn make_even(img: DynamicImage) -> DynamicImage {
    let w = img.width();
    let h = img.height();
    let new_w = w & !1;
    let new_h = h & !1;
    if new_w == w && new_h == h {
        img
    } else {
        img.crop_imm(0, 0, new_w, new_h)
    }
}

fn die(msg: &str) -> ! {
    eprintln!("error: {}", msg);
    std::process::exit(1);
}
