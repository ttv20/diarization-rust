//! The 2-D convolutions of the embedding, for numbers in the order [height, width, channels].
//!
//! Those of 3 by 3 with stride 1 go by Winograd's F(4x4, 3x3): 16 outputs take 36 products for each pair of
//! channels instead of 144. The points are 0, +-1/sqrt 2, +-sqrt 2 and infinity, which round off less than the usual
//! ones, so that 16 bits are enough.

use crate::kern::*;
use crate::linear::Q;
use crate::model::{Int8, Reader};
use crate::product::{Product, Short};
use crate::team::Team;

/// How many tiles go through the products together: a multiple of the rows of every build's kernel. The weights of many
/// channels don't fit the cache, so they should serve more tiles each time they come.
const fn tiles(channels: usize) -> usize {
    if channels < 128 { 24 } else { 96 }
}

const R: f32 = core::f32::consts::SQRT_2;

/// What a thread needs besides the numbers themselves.
#[derive(Default)]
pub struct Room {
    from: Vec<Real>,
    to: Vec<Real>,
    edge: Vec<Real>,
    q: Vec<Q>,
    short: Short,
    team: Team,
}

pub enum Then {
    /// Only the convolution
    Nothing,
    /// max(it, 0)
    Relu,
    /// max(what `out` had + it, 0)
    AddRelu,
}

pub struct Conv {
    pub i: usize,
    pub o: usize,
    size: usize,
    stride: usize,
    w: Kind,
    bias: Vec<Real>,
}

enum Kind {
    /// One for each of the 36 places
    Winograd(Vec<Product>),
    /// For squares of 3 with stride 2, whose products are many
    Int8(Int8),
    Plain(Product),
}

/// One dimension of the transform of the inputs.
#[inline(always)]
fn ahead(d: [V; 6]) -> [V; 6] {
    let (a, b) = (d[2].fuse(V::all(-2.0), d[4]), d[1].fuse(V::all(-R), d[3] * V::all(R / 2.0)));
    let (c, e) = (d[2].fuse(V::all(-0.5), d[4]), d[1].fuse(V::all(-R / 2.0), d[3] * V::all(R)));
    [d[2].fuse(V::all(-2.5), d[0] + d[4]), a + b, a - b, c + e, c - e, d[3].fuse(V::all(-2.5), d[1] + d[5])]
}

/// One dimension of the way back.
#[inline(always)]
fn back(m: [V; 6]) -> [V; 4] {
    let (a, b, c, d) = (m[1] + m[2], m[1] - m[2], m[3] + m[4], m[3] - m[4]);
    [m[0] + a + c, b.fuse(V::all(R / 2.0), d * V::all(R)), a.fuse(V::all(0.5), c + c), b.fuse(V::all(R / 4.0), d.fuse(V::all(2.0 * R), m[5]))]
}

/// The weights' transform, [6, 3].
const G: [[f32; 3]; 6] = [
    [1.0, 0.0, 0.0],
    [-2.0 / 3.0, -R / 3.0, -1.0 / 3.0],
    [-2.0 / 3.0, R / 3.0, -1.0 / 3.0],
    [1.0 / 6.0, R / 6.0, 1.0 / 3.0],
    [1.0 / 6.0, -R / 6.0, 1.0 / 3.0],
    [0.0, 0.0, 1.0],
];

impl Conv {
    /// `i` channels to `o`, with a square of `size`.
    pub fn read(r: &mut Reader, i: usize, o: usize, size: usize, stride: usize) -> Option<Conv> {
        // The inputs of an output are in the order [height, width, channels] too.
        let place = |k: usize, d: usize| (d * i + k % i) * size * size + k / i;
        let w = if size == 3 && stride == 2 {
            Kind::Int8(r.int8(size * size * i, o, place)?)
        } else if size == 1 || i == 1 {
            Kind::Plain(r.matrix(size * size * i, o, place)?)
        } else {
            let b = r.bytes(i * o * size * size)?;
            let mut one = vec![[0f32; 36]; i * o];
            for (at, one) in one.iter_mut().enumerate() {
                let (c, d) = (at / o, at % o);
                let g: [f32; 9] = core::array::from_fn(|k| b.get((d * i + c) * 9 + k));
                let half: [[f32; 3]; 6] = core::array::from_fn(|y| core::array::from_fn(|x| (0..3).map(|k| G[y][k] * g[k * 3 + x]).sum()));
                *one = core::array::from_fn(|f| (0..3).map(|k| half[f / 6][k] * G[f % 6][k]).sum());
            }
            Kind::Winograd((0..36).map(|f| Product::new(i, o, |c, d| one[c * o + d][f])).collect())
        };
        Some(Conv { i, o, size, stride, w, bias: r.reals(o)? })
    }

    /// `x` is [h, w, i], and `out` gets [h / stride, w / stride, o], rounded up. All channels but the first
    /// convolution's input are multiples of `W`.
    pub fn run(&self, x: &[Real], h: usize, w: usize, out: &mut [Real], then: Then, room: &mut Room) {
        assert!(x.len() >= h * w * self.i && out.len() >= h.div_ceil(self.stride) * w.div_ceil(self.stride) * self.o);
        match &self.w {
            Kind::Winograd(weights) => self.winograd(weights, x, h, w, out, then, room),
            Kind::Plain(weights) => self.plain(x, h, w, out, then, room, |x, n, out, r| weights.run(x, n, out, self.o, &mut r.short)),
            Kind::Int8(weights) => self.plain(x, h, w, out, then, room, |x, n, out, r| {
                weights.linear.run(x, n, out, &mut r.q, &r.team);
                for (row, out) in x.chunks_exact(weights.linear.k).zip(out.chunks_exact_mut(self.o)) {
                    let more = V::all(weights.lift * sum(row));
                    each(out, |v| v + more);
                }
            }),
        }
    }

    /// Lays the inputs of `n` outputs in a row each, for `product`(them, n, out, room).
    #[allow(clippy::too_many_arguments)]
    fn plain(&self, x: &[Real], h: usize, w: usize, out: &mut [Real], then: Then, r: &mut Room, product: impl Fn(&[Real], usize, &mut [Real], &mut Room)) {
        const ROWS: usize = 48;
        let (i, o, s) = (self.i, self.o, self.size);
        let (k, wide) = (s * s * i, w.div_ceil(self.stride));
        let all = h.div_ceil(self.stride) * wide;
        let mut lines = std::mem::take(&mut r.from);
        let rows = room(&mut lines, ROWS * k);
        for from in (0..all).step_by(ROWS) {
            let n = ROWS.min(all - from);
            for (at, row) in rows.chunks_exact_mut(k).take(n).enumerate() {
                let (y, z) = ((from + at) / wide * self.stride, (from + at) % wide * self.stride);
                for (l, line) in row.chunks_exact_mut(s * i).enumerate() {
                    // A square of 3 starts one before its place.
                    let (y, z) = (y + l, z);
                    if y < s / 2 || y - s / 2 >= h {
                        line.fill(0.0);
                    } else if z >= s / 2 && z + s - s / 2 <= w {
                        line.copy_from_slice(&x[((y - s / 2) * w + z - s / 2) * i..][..s * i]);
                    } else {
                        for (c, to) in line.chunks_exact_mut(i).enumerate() {
                            let z = z + c;
                            if z < s / 2 || z - s / 2 >= w { to.fill(0.0) } else { to.copy_from_slice(&x[((y - s / 2) * w + z - s / 2) * i..][..i]) }
                        }
                    }
                }
            }
            let out = &mut out[from * o..][..n * o];
            product(&rows[..n * k], n, out, r);
            for row in out.chunks_exact_mut(o) {
                match then {
                    Then::Nothing => zip(row, &self.bias, |v, b| v + b),
                    Then::Relu => zip(row, &self.bias, |v, b| (v + b).larger(V::all(0.0))),
                    Then::AddRelu => unreachable!("only squares of 3 without a stride add"),
                }
            }
        }
        r.from = lines;
    }

    #[allow(clippy::too_many_arguments)]
    fn winograd(&self, weights: &[Product], x: &[Real], h: usize, w: usize, out: &mut [Real], then: Then, r: &mut Room) {
        let (i, o) = (self.i, self.o);
        let (wide, all) = (w.div_ceil(4), h.div_ceil(4) * w.div_ceil(4));
        // Not a multiple of 4096 bytes, where the cache would have one place for all 36.
        let tiles = tiles(i);
        let (si, so) = (tiles * i + 32, tiles * o + 32);
        let from = room(&mut r.from, 36 * si);
        let to = room(&mut r.to, 36 * so);
        let edge = room(&mut r.edge, 36 * i);
        for first in (0..all).step_by(tiles) {
            let n = tiles.min(all - first);
            for t in 0..n {
                let (y, z) = ((first + t) / wide * 4, (first + t) % wide * 4);
                let inside = y > 0 && z > 0 && y + 5 <= h && z + 5 <= w;
                if !inside {
                    edge.fill(0.0);
                    let (left, right) = (z.max(1) - 1, (z + 5).min(w));
                    for l in 0..6 {
                        if y + l >= 1 && y + l - 1 < h {
                            edge[(l * 6 + left + 1 - z) * i..][..(right - left) * i].copy_from_slice(&x[((y + l - 1) * w + left) * i..][..(right - left) * i]);
                        }
                    }
                }
                let (p, line) = if inside { (&x[((y - 1) * w + z - 1) * i..], w * i) } else { (&edge[..], 6 * i) };
                assert!(p.len() >= 5 * line + 6 * i);
                for c in (0..i).step_by(W) {
                    // SAFETY: the assertion covers six lines of six, and `from` has 36 parts of `si`.
                    unsafe {
                        let p = p.as_ptr().add(c);
                        let half: [[V; 6]; 6] = core::array::from_fn(|l| ahead(core::array::from_fn(|k| ld(p.add(l * line + k * i)))));
                        for k in 0..6 {
                            let v = ahead(core::array::from_fn(|l| half[l][k]));
                            for l in 0..6 {
                                st(from.as_mut_ptr().add((l * 6 + k) * si + t * i + c), v[l]);
                            }
                        }
                    }
                }
            }
            for (f, w) in weights.iter().enumerate() {
                w.run(&from[f * si..][..n * i], n, &mut to[f * so..][..n * o], o, &mut r.short);
            }
            for t in 0..n {
                let (y, z) = ((first + t) / wide * 4, (first + t) % wide * 4);
                let (tall, broad) = (4.min(h - y), 4.min(w - z));
                let out = &mut out[(y * w + z) * o..];
                assert!(out.len() >= ((tall - 1) * w + broad) * o && self.bias.len() >= o);
                for c in (0..o).step_by(W) {
                    // SAFETY: as above, and the assertion covers what is written.
                    unsafe {
                        let p = to.as_ptr().add(t * o + c);
                        let half: [[V; 4]; 6] = core::array::from_fn(|l| back(core::array::from_fn(|k| ld(p.add((l * 6 + k) * so)))));
                        let bias = ld(self.bias.as_ptr().add(c));
                        for k in 0..broad {
                            let v = back(core::array::from_fn(|l| half[l][k]));
                            for l in 0..tall {
                                let q = out.as_mut_ptr().add((l * w + k) * o + c);
                                let v = v[l] + bias;
                                st(q, match then {
                                    Then::Nothing => v,
                                    Then::Relu => v.larger(V::all(0.0)),
                                    Then::AddRelu => (v + ld(q)).larger(V::all(0.0)),
                                });
                            }
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn like_the_definition() {
        let mut seed = 1u32;
        let mut next = || { seed = seed.wrapping_mul(1664525).wrapping_add(1013904223); seed >> 24 };
        let mut space = Room::default();
        for (i, o, size, stride, h, w) in [(1, 32, 3, 1, 80, 31), (32, 32, 3, 1, 80, 30), (32, 64, 3, 2, 80, 31), (32, 64, 1, 2, 80, 31), (64, 64, 3, 1, 40, 17),
            (128, 128, 3, 1, 9, 5), (128, 256, 3, 2, 20, 9), (256, 256, 3, 1, 10, 3), (32, 32, 3, 1, 3, 1)] {
            let mut file = b"DIA1".to_vec();
            file.extend(0.01f32.to_le_bytes());
            file.extend(120i32.to_le_bytes());
            let weights: Vec<u8> = (0..i * o * size * size).map(|_| next() as u8).collect();
            file.extend(&weights);
            let bias: Vec<f32> = (0..o).map(|_| next() as f32 / 256.0).collect();
            file.extend(bias.iter().flat_map(|v| v.to_le_bytes()));
            let conv = Conv::read(&mut Reader::new(&file).unwrap(), i, o, size, stride).unwrap();
            let x: Vec<Real> = (0..h * w * i).map(|_| Real::of(next() as f32 / 128.0 - 1.0)).collect();
            let (tall, wide) = (h.div_ceil(stride), w.div_ceil(stride));
            let mut out = vec![Real::of(0.5); tall * wide * o];
            conv.run(&x, h, w, &mut out, Then::Nothing, &mut space);
            let (mut off, mut all) = (0f64, 0f64);
            for at in 0..tall * wide * o {
                let (y, z, d) = (at / o / wide * stride, at / o % wide * stride, at % o);
                let mut sum = bias[d] as f64;
                for l in 0..size { for k in 0..size {
                    let (y, z) = ((y + l).wrapping_sub(size / 2), (z + k).wrapping_sub(size / 2));
                    if y < h && z < w {
                        for c in 0..i { sum += x[(y * w + z) * i + c].wide() as f64 * (weights[((d * i + c) * size + l) * size + k] as f64 - 120.0) * 0.01; }
                    }
                } }
                off += (sum - out[at].wide() as f64).powi(2);
                all += sum * sum;
            }
            let error = (off / all).sqrt();
            println!("{:?}: {:.1e}", (i, o, size, stride, h, w), error);
            // Sums of floats of 16 bits lose more the more channels they have: 1.2e-2 for 256, on inputs of pure noise.
            assert!(error < if size_of::<Real>() == 2 { 2e-2 } else if (size, stride) == (3, 2) { 1e-2 } else { 5e-3 });
        }
    }
}
