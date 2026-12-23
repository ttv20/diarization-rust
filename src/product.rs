//! Products of numbers with a matrix that stays, for which 8 bits are too few. ARM has twice as many lanes for floats of 16
//! bits. The others multiply whole numbers of 16 bits, two at a time: twice as many as floats of 32 bits, and none waits
//! for the sum before it, which half of WebAssembly's registers would be too few to hide.

use crate::kern::*;

/// Room for a block of inputs in 16 bits
pub type Short = Vec<i16>;

#[cfg(target_feature = "fp16")]
pub struct Product {
    k: usize,
    n: usize,
    w: Vec<Real>,
}

#[cfg(target_feature = "fp16")]
impl Product {
    /// Of the [k, n] matrix with `at`(row, column)
    pub fn new(k: usize, n: usize, at: impl Fn(usize, usize) -> f32) -> Product {
        let plain: Vec<Real> = (0..k * n).map(|i| Real::of(at(i / n, i % n))).collect();
        let mut w = vec![Real::default(); k * n.next_multiple_of(NR)];
        pack_rows::<NR>(&plain, n, k, n, &mut w);
        Product { k, n, w }
    }

    /// `out` = `x` * matrix, for `t` rows of `out` that lie `step` apart
    pub fn run(&self, x: &[Real], t: usize, out: &mut [Real], step: usize, _q: &mut Short) {
        assert!(t > 0 && x.len() >= t * self.k && out.len() >= (t - 1) * step + self.n);
        // SAFETY: the assertion gives `out` its rows.
        unsafe { gemm::<NR>(x, self.k, t, &self.w, self.k, self.n, out.as_mut_ptr(), step) }
    }
}

#[cfg(not(target_feature = "fp16"))]
pub use short::Product;

#[cfg(not(target_feature = "fp16"))]
mod short {
    use super::*;
    use crate::linear::range;
    use std::simd::prelude::*;

    /// The most that an input gets. The weights of a column get as many bits as leave their sum in 32, whatever the inputs.
    const INPUT: f32 = 8191.0;

    pub struct Product {
        k: usize,
        n: usize,
        /// Panels of `NR` columns: for each two inputs, two weights of each column
        w: Vec<i16>,
        /// What one unit of each column's weights is worth
        scale: Vec<f32>,
    }

    impl Product {
        pub fn new(k: usize, n: usize, at: impl Fn(usize, usize) -> f32) -> Product {
            let deep = k.next_multiple_of(2);
            let (mut w, mut scale) = (vec![0; deep * n.next_multiple_of(NR)], vec![0.0; n.next_multiple_of(NR)]);
            for j in 0..n {
                let (most, all) = (0..k).fold((0f32, 0f32), |(most, all), i| (most.max(at(i, j).abs()), all + at(i, j).abs()));
                if most == 0.0 { continue; }
                // Rounding may add a half to each.
                scale[j] = (most / 32767.0).max(all / ((i32::MAX as f32 / INPUT) * 0.999 - k as f32 / 2.0));
                for i in 0..k { w[j / NR * NR * deep + i / 2 * 2 * NR + j % NR * 2 + i % 2] = (at(i, j) / scale[j]).round() as i16; }
            }
            Product { k, n, w, scale }
        }

        pub fn run(&self, x: &[f32], t: usize, out: &mut [f32], step: usize, q: &mut Short) {
            let (k, n) = (self.k, self.n);
            let deep = k.next_multiple_of(2);
            assert!(t > 0 && x.len() >= t * k && out.len() >= (t - 1) * step + n);
            let (low, high) = range(&x[..t * k]);
            let most = high.max(-low);
            let per = if most > 0.0 { INPUT / most } else { 0.0 };
            let q = room(q, t * deep);
            for (x, q) in x.chunks_exact(k).zip(q.chunks_exact_mut(deep)) {
                let (x, rest) = x.as_chunks::<NR>();
                let (q, last) = q.split_at_mut(x.len() * NR);
                for (x, q) in x.iter().zip(q.as_chunks_mut::<NR>().0) {
                    *q = F::nearest(F::from_slice(&x[..W]), F::from_slice(&x[W..]), per).to_array();
                }
                last.fill(0);
                for (x, q) in rest.iter().zip(last) { *q = (x * per).round() as i16; }
            }
            for (p, w) in self.w.chunks_exact(deep * NR).enumerate() {
                let cols = NR.min(n - p * NR);
                let scale = F::splat(1.0 / per.max(f32::MIN_POSITIVE));
                let mut r = 0;
                while r < t {
                    let rows = if t - r >= 4 { 4 } else { 1 };
                    let mut sums = [I::splat(0); 8];
                    // SAFETY: `q` has t rows of `deep`, and the panel as many pairs.
                    unsafe {
                        let a = q.as_ptr().add(r * deep);
                        if rows == 4 { many::<4>(a, deep, w.as_ptr(), deep / 2, &mut sums) } else { many::<1>(a, deep, w.as_ptr(), deep / 2, &mut sums) }
                    }
                    let (s0, s1) = (F::from_slice(&self.scale[p * NR..][..W]) * scale, F::from_slice(&self.scale[p * NR + W..][..W]) * scale);
                    for i in 0..rows {
                        let out = &mut out[(r + i) * step + p * NR..][..cols];
                        let (a, b) = (sums[2 * i].cast::<f32>() * s0, sums[2 * i + 1].cast::<f32>() * s1);
                        if cols == NR {
                            a.copy_to_slice(&mut out[..W]);
                            b.copy_to_slice(&mut out[W..]);
                        } else {
                            for (c, out) in out.iter_mut().enumerate() { *out = if c < W { a[c] } else { b[c - W] }; }
                        }
                    }
                    r += rows;
                }
            }
        }
    }

    /// `R` rows by a panel
    #[inline(never)]
    unsafe fn many<const R: usize>(a: *const i16, deep: usize, w: *const i16, pairs: usize, out: &mut [I; 8]) {
        let mut sums = [[I::splat(0); 2]; R];
        for g in 0..pairs {
            unsafe {
                let w = w.add(2 * NR * g);
                for (r, sums) in sums.iter_mut().enumerate() {
                    let v = I::splat(a.add(r * deep + 2 * g).cast::<i32>().read_unaligned());
                    sums[0] = add(sums[0], v, w);
                    sums[1] = add(sums[1], v, w.add(NR));
                }
            }
        }
        for (r, sums) in sums.iter().enumerate() {
            out[2 * r] = sums[0];
            out[2 * r + 1] = sums[1];
        }
    }

    /// Adds the sums of the products of neighbors.
    #[inline(always)]
    #[cfg(target_arch = "wasm32")]
    unsafe fn add(all: I, a: I, w: *const i16) -> I {
        use core::arch::wasm32::*;
        all + I::from(i32x4_dot_i16x8(unsafe { v128_load(w.cast()) }, a.into()))
    }

    #[inline(always)]
    #[cfg(target_arch = "x86_64")]
    unsafe fn add(all: I, a: I, w: *const i16) -> I {
        use core::arch::x86_64::*;
        unsafe {
            let w = _mm256_loadu_si256(w.cast());
            #[cfg(target_feature = "avxvnni")]
            return _mm256_dpwssd_avx_epi32(all.into(), a.into(), w).into();
            #[cfg(not(target_feature = "avxvnni"))]
            return all + I::from(_mm256_madd_epi16(a.into(), w));
        }
    }
}
