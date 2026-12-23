//! Reads the flat file of tools/convert.py: the weights of both networks in a fixed order.

use crate::coder::{float16, half, intact};
use crate::kern::{Number, Real};
use crate::linear::{Linear, PANEL, regroup};
use crate::product::Product;

/// Panels of INT8 weights, for linear.rs.
pub struct Weights(Vec<i8>);

impl Weights {
    pub fn at(&self) -> *const i8 {
        self.0.as_ptr()
    }
}

/// A file without its last 12 bytes, which are as `intact` reads them. None if they aren't there or don't fit.
pub fn checked(file: &[u8]) -> Option<&[u8]> {
    let (body, end) = file.split_at_checked(file.len().checked_sub(12)?)?;
    (end.starts_with(b"SUM1") && intact(file)).then_some(body)
}

/// The rest of the file.
pub struct Reader<'a>(pub &'a [u8]);

/// Weights as the file has them: each is worth (it - zero) * scale.
pub struct Bytes<'a> {
    pub all: &'a [u8],
    pub zero: i32,
    pub scale: f32,
}

impl Bytes<'_> {
    pub fn get(&self, i: usize) -> f32 {
        (self.all[i] as i32 - self.zero) as f32 * self.scale
    }
}

pub struct Int8 {
    pub linear: Linear,
    pub lift: f32,
}

impl<'a> Reader<'a> {
    pub fn new(file: &'a [u8]) -> Option<Reader<'a>> {
        file.strip_prefix(b"DIA1").map(Reader)
    }

    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let (some, rest) = self.0.split_at_checked(n)?;
        self.0 = rest;
        Some(some)
    }

    pub fn floats(&mut self, n: usize) -> Option<Vec<f32>> {
        Some(self.take(4 * n)?.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect())
    }

    pub fn reals(&mut self, n: usize) -> Option<Vec<Real>> {
        Some(self.floats(n)?.into_iter().map(Real::of).collect())
    }

    /// Floats that the file has in 16 bits
    pub fn halves(&mut self, n: usize) -> Option<Vec<f32>> {
        Some(self.take(2 * n)?.as_chunks::<2>().0.iter().map(|b| float16(half(b, 0))).collect())
    }

    pub fn bytes(&mut self, n: usize) -> Option<Bytes<'a>> {
        let scale = self.floats(1)?[0];
        let zero = i32::from_le_bytes(self.take(4)?.try_into().ok()?);
        Some(Bytes { all: self.take(n)?, zero, scale })
    }

    /// A [k, n] matrix for the INT8 kernels, of which weight (row, column) is byte number `at` of the file's. The bias comes
    /// later, with `lift` times the sum of a row of the inputs: that is what the zero point is off the middle.
    pub fn int8(&mut self, k: usize, n: usize, at: impl Fn(usize, usize) -> usize) -> Option<Int8> {
        let b = self.bytes(k * n)?;
        let (wide, deep) = (n.next_multiple_of(PANEL), k.next_multiple_of(4));
        let (mut w, mut sums) = (vec![0i8; wide * deep], vec![0i32; wide]);
        for i in 0..k {
            for j in 0..n {
                let v = (b.all[at(i, j)] ^ 128) as i8;
                w[j / PANEL * PANEL * deep + i / 4 * 4 * PANEL + j % PANEL * 4 + i % 4] = v;
                sums[j] += v as i32;
            }
        }
        regroup(&mut w);
        let linear = Linear::new(k, n, Weights(w), sums, vec![b.scale; wide], vec![0.0; wide]);
        Some(Int8 { linear, lift: (128 - b.zero) as f32 * b.scale })
    }

    /// A [k, n] matrix for more bits
    pub fn matrix(&mut self, k: usize, n: usize, at: impl Fn(usize, usize) -> usize) -> Option<Product> {
        let b = self.bytes(k * n)?;
        Some(Product::new(k, n, |i, j| b.get(at(i, j))))
    }
}
