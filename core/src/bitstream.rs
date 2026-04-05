/// OVM Bitstream Format — Version 4
///
/// ┌──────────────────────────────────────────────────────────────┐
/// │ HEADER                                                       │
/// │   magic:    4 bytes  "OVM4"                                  │
/// │   width:    2 bytes  u16 LE                                  │
/// │   height:   2 bytes  u16 LE                                  │
/// │   quality:  1 byte   u8                                      │
/// │   reserved: 3 bytes                                          │
/// ├──────────────────────────────────────────────────────────────┤
/// │ PER-PLANE DATA  ×3 (Y, Cb, Cr)                               │
/// │   dc_nfreq:   sparse (symbol, freq) pairs — DC frequencies   │
/// │   run_nfreq:  sparse — AC run-length frequencies             │
/// │   val_nfreq:  sparse — AC value frequencies                  │
/// │   dc_count:   u32 LE                                         │
/// │   run_count:  u32 LE                                         │
/// │   val_count:  u32 LE                                         │
/// │   dc_data:    u32 size + rANS bytes                          │
/// │   run_data:   u32 size + rANS bytes                          │
/// │   val_data:   u32 size + rANS bytes                          │
/// ├──────────────────────────────────────────────────────────────┤
/// │ BLOCK MODES  (rANS compressed)                               │
/// │   mode_nfreq: sparse freq table                              │
/// │   count:      u32 LE                                         │
/// │   data:       u32 size + rANS bytes                          │
/// │   mode byte:  [7:4] perceptual scale level, [3:0] intra mode │
/// └──────────────────────────────────────────────────────────────┘

use std::io::{self, Read, Write};
use byteorder::{LittleEndian, ReadBytesExt, WriteBytesExt};

use crate::OVM_MAGIC;
use crate::entropy::ALPHABET;

#[derive(Debug)]
pub struct OvmHeader {
    pub width:   u16,
    pub height:  u16,
    pub quality: u8,
}

pub fn write_header<W: Write>(w: &mut W, header: &OvmHeader) -> io::Result<()> {
    w.write_all(OVM_MAGIC)?;
    w.write_u16::<LittleEndian>(header.width)?;
    w.write_u16::<LittleEndian>(header.height)?;
    w.write_u8(header.quality)?;
    w.write_all(&[0u8; 3])?;
    Ok(())
}

pub fn read_header<R: Read>(r: &mut R) -> io::Result<OvmHeader> {
    let mut magic = [0u8; 4];
    r.read_exact(&mut magic)?;
    if &magic != OVM_MAGIC {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "invalid OVM magic"));
    }
    let width   = r.read_u16::<LittleEndian>()?;
    let height  = r.read_u16::<LittleEndian>()?;
    let quality = r.read_u8()?;
    let mut _reserved = [0u8; 3];
    r.read_exact(&mut _reserved)?;
    Ok(OvmHeader { width, height, quality })
}

/// Sparse freq table encoding.
///
/// Symbols not stored implicitly have freq = 1 (the rANS minimum, assigned by
/// FreqTable::from_data to every symbol so the decoder can always decode any
/// symbol).  Only symbols with freq > 1 are stored as (u16 symbol, u16 freq)
/// pairs.  This preserves the exact normalized distribution while shrinking
/// typical tables from 1024 bytes (u16 dense) to tens of bytes.
///
/// Format:
///   u16 count  — number of (symbol, freq) pairs that follow
///   [u16 symbol, u16 freq] × count
///
/// Sum invariant: stored_freqs_sum + (ALPHABET - count) = RANS_PRECISION.
/// The decoder reconstructs the full 512-entry table in O(ALPHABET) time.
pub fn write_freq_table<W: Write>(w: &mut W, freq: &[u32; ALPHABET]) -> io::Result<()> {
    let entries: Vec<(u16, u16)> = freq.iter()
        .enumerate()
        .filter(|(_, &f)| f > 1)
        .map(|(i, &f)| (i as u16, f as u16))
        .collect();
    w.write_u16::<LittleEndian>(entries.len() as u16)?;
    for (sym, f) in &entries {
        w.write_u16::<LittleEndian>(*sym)?;
        w.write_u16::<LittleEndian>(*f)?;
    }
    Ok(())
}

pub fn read_freq_table<R: Read>(r: &mut R) -> io::Result<[u32; ALPHABET]> {
    let mut freq = [1u32; ALPHABET];  // default = 1 (minimum)
    let count = r.read_u16::<LittleEndian>()? as usize;
    for _ in 0..count {
        let sym = r.read_u16::<LittleEndian>()? as usize;
        let f   = r.read_u16::<LittleEndian>()? as u32;
        if sym < ALPHABET {
            freq[sym] = f;
        }
    }
    Ok(freq)
}

pub fn write_plane<W: Write>(w: &mut W, data: &[u8]) -> io::Result<()> {
    w.write_u32::<LittleEndian>(data.len() as u32)?;
    w.write_all(data)?;
    Ok(())
}

pub fn read_plane<R: Read>(r: &mut R) -> io::Result<Vec<u8>> {
    let size = r.read_u32::<LittleEndian>()? as usize;
    let mut data = vec![0u8; size];
    r.read_exact(&mut data)?;
    Ok(data)
}

/// Write block modes compressed with rANS (replaces raw byte dump).
/// Format: sparse_freq_table | u32 count | u32 data_size | rANS bytes
pub fn write_block_modes<W: Write>(w: &mut W, modes: &[u8]) -> io::Result<()> {
    use crate::entropy::{FreqTable, RansEncoder};

    let modes_i16: Vec<i16> = modes.iter().map(|&b| b as i16).collect();
    let ft = FreqTable::from_data(&modes_i16);
    let (nfreq, ncum) = ft.normalized();

    write_freq_table(w, &nfreq)?;
    w.write_u32::<LittleEndian>(modes.len() as u32)?;
    let data = RansEncoder::encode_block(&modes_i16, &nfreq, &ncum);
    write_plane(w, &data)?;
    Ok(())
}

pub fn read_block_modes<R: Read>(r: &mut R) -> io::Result<Vec<u8>> {
    use crate::entropy::RansDecoder;

    let nfreq = read_freq_table(r)?;
    let count = r.read_u32::<LittleEndian>()? as usize;
    let data  = read_plane(r)?;

    let mut ncum = [0u32; ALPHABET + 1];
    for i in 0..ALPHABET {
        ncum[i + 1] = ncum[i] + nfreq[i];
    }

    let decoded = RansDecoder::decode_block(data, count, &nfreq, &ncum);
    Ok(decoded.iter().map(|&v| v as u8).collect())
}

/// Bundled rANS streams for one image plane (DC + AC-runs + AC-values).
pub struct PlaneStreams {
    pub dc_nfreq:  [u32; ALPHABET],
    pub run_nfreq: [u32; ALPHABET],
    pub val_nfreq: [u32; ALPHABET],
    pub dc_count:  usize,
    pub run_count: usize,
    pub val_count: usize,
    pub dc_data:   Vec<u8>,
    pub run_data:  Vec<u8>,
    pub val_data:  Vec<u8>,
}

pub fn write_plane_streams<W: Write>(w: &mut W, ps: &PlaneStreams) -> io::Result<()> {
    write_freq_table(w, &ps.dc_nfreq)?;
    write_freq_table(w, &ps.run_nfreq)?;
    write_freq_table(w, &ps.val_nfreq)?;
    w.write_u32::<LittleEndian>(ps.dc_count  as u32)?;
    w.write_u32::<LittleEndian>(ps.run_count as u32)?;
    w.write_u32::<LittleEndian>(ps.val_count as u32)?;
    write_plane(w, &ps.dc_data)?;
    write_plane(w, &ps.run_data)?;
    write_plane(w, &ps.val_data)?;
    Ok(())
}

pub fn read_plane_streams<R: Read>(r: &mut R) -> io::Result<PlaneStreams> {
    let dc_nfreq  = read_freq_table(r)?;
    let run_nfreq = read_freq_table(r)?;
    let val_nfreq = read_freq_table(r)?;
    let dc_count  = r.read_u32::<LittleEndian>()? as usize;
    let run_count = r.read_u32::<LittleEndian>()? as usize;
    let val_count = r.read_u32::<LittleEndian>()? as usize;
    let dc_data   = read_plane(r)?;
    let run_data  = read_plane(r)?;
    let val_data  = read_plane(r)?;
    Ok(PlaneStreams { dc_nfreq, run_nfreq, val_nfreq, dc_count, run_count, val_count, dc_data, run_data, val_data })
}
