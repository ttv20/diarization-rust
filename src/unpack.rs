//! Turns a small file of tools/convert.py into the one that `model.rs` reads: b"DZP1", u32 parts, and for each part
//! u8 how it is kept, u32 its bytes in the whole file and u32 its bytes here; then the parts. One is kept
//!     0  as it is
//!     1  as 16-bit floats
//!     2  as codes, each a byte
//! which are those of ../zipformer-rattle/src/unpack.rs.

use crate::coder::{CHUNK, START, decode, half, shares};
use crate::model::Reader;

pub fn unpack(d: &[u8]) -> Option<Vec<u8>> {
    let word = |at: usize| Some(u32::from_le_bytes(d.get(at..at + 4)?.try_into().ok()?) as usize);
    let count = word(4)?;
    let (mut at, mut out) = (8 + 9 * count, Vec::new());
    for part in (8..8 + 9 * count).step_by(9) {
        let (size, here) = (word(part + 1)?, word(part + 5)?);
        // A model has some MB, and a damaged file could ask for any size.
        let from = d.get(at..at + here).filter(|_| size < 1 << 24)?;
        match d[part] {
            0 => out.extend_from_slice(from),
            2 => {
                from.get(..8)?;
                let (low, codes) = (half(from, 4), half(from, 6) as usize);
                let sizes = 8 + 2 * codes;
                let mut data = sizes + 4 * size.div_ceil(CHUNK);
                from.get(..data)?;
                let mut all = Vec::new();
                shares(from, 8, 0, codes, &mut all)?;
                for (chunk, first) in (0..size).step_by(CHUNK).enumerate() {
                    let (had, n) = (out.len(), CHUNK.min(size - first));
                    let next = data + word(at + sizes + 4 * chunk)?;
                    out.resize(had + n, 0);
                    decode(from.get(data..next).filter(|d| d.len() >= START)?, &all, n, |_| 0, |i, code| out[had + i] = (code + low) as u8);
                    data = next;
                }
            }
            1 => out.extend(Reader(from).halves(size / 4)?.iter().flat_map(|v| v.to_le_bytes())),
            _ => return None,
        }
        at += here;
    }
    (at == d.len()).then_some(out)
}
