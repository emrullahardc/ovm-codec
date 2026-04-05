pub mod colorspace;
pub mod transform;
pub mod quantize;
pub mod predict;
pub mod entropy;
pub mod bitstream;
pub mod rle;
pub mod encoder;
pub mod decoder;

pub const OVM_MAGIC: &[u8; 4] = b"OVM4";
pub const OVM_VERSION: u8 = 4;
pub const BLOCK_SIZE: usize = 8;
