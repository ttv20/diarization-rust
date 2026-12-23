//! WeSpeaker's ResNet34: sound to a voice's 256 numbers, by way of 80 mel bands from 20 to 8000 Hz.

use crate::conv::{Conv, Room, Then};
use crate::fbank::{BANDS, Fbank};
use crate::kern::*;
use crate::model::Reader;
use crate::team::Team;
use std::simd::prelude::*;

pub const DIM: usize = 256;
/// Bands that are left before the last layer
const LEFT: usize = BANDS / 8;

struct Block {
    a: Conv,
    b: Conv,
    /// Where the size changes
    across: Option<Conv>,
}

pub struct Voice {
    fbank: Fbank,
    first: Conv,
    blocks: Vec<Block>,
    /// [2 * 256 * LEFT, DIM], still in bytes
    last: Vec<i8>,
    scale: f32,
    bias: Vec<f32>,
    /// What those bytes are too low, the same for all
    lift: f32,
}

#[derive(Default)]
pub struct Space {
    team: Team,
    feats: Vec<f32>,
    room: Room,
    x: Vec<Real>,
    y: Vec<Real>,
    pooled: Vec<f32>,
}

impl Voice {
    pub fn read(r: &mut Reader) -> Option<Voice> {
        let first = Conv::read(r, 1, 32, 3, 1)?;
        let mut blocks = Vec::new();
        let mut i = 32;
        for (o, n) in [(32, 3), (64, 4), (128, 6), (256, 3)] {
            for _ in 0..n {
                let stride = o / i;
                blocks.push(Block {
                    a: Conv::read(r, i, o, 3, stride)?,
                    b: Conv::read(r, o, o, 3, 1)?,
                    across: if stride == 2 { Some(Conv::read(r, i, o, 1, 2)?) } else { None },
                });
                i = o;
            }
        }
        let b = r.bytes(2 * 256 * LEFT * DIM)?;
        let last = b.all.iter().map(|v| (*v ^ 128) as i8).collect();
        Some(Voice { fbank: Fbank::new(8000.0), first, blocks, last, scale: b.scale, bias: r.floats(DIM)?, lift: (128 - b.zero) as f32 })
    }

    /// The features of `x`, of which each band has a mean of 0: the frames that lie whole in the sound.
    fn features(&self, x: &[f32], s: &mut Space) {
        s.feats.clear();
        // The second frame starts 40 samples after its sound would.
        let n = Fbank::count(40 + x.len(), false) - 1;
        self.fbank.run(x, 40, 1, 1 + n, &mut s.feats, &s.team);
        let mut mean = [0f64; BANDS];
        for row in s.feats.as_chunks::<BANDS>().0 {
            for (m, v) in mean.iter_mut().zip(row) { *m += *v as f64; }
        }
        let mean = mean.map(|m| (m / n as f64) as f32);
        for row in s.feats.as_chunks_mut::<BANDS>().0 {
            for (v, m) in row.iter_mut().zip(&mean) { *v -= m; }
        }
    }

    /// The voice of at least 400 samples. The result has a length of 1.
    pub fn run(&self, x: &[f32], s: &mut Space) -> [f32; DIM] {
        self.features(x, s);
        let x = &s.feats;
        let mut w = x.len() / BANDS;
        let (mut h, mut c) = (BANDS, 32);
        let size = h * w * c;
        room(&mut s.x, size);
        room(&mut s.y, size);
        for (i, v) in s.y[..h * w].iter_mut().enumerate() {
            *v = Real::of(x[i % w * BANDS + i / w]);
        }
        self.first.run(&s.y, h, w, &mut s.x, Then::Relu, &mut s.room);
        let mut more = Vec::new();
        for b in &self.blocks {
            b.a.run(&s.x, h, w, &mut s.y, Then::Relu, &mut s.room);
            if let Some(across) = &b.across {
                let (tall, wide) = (h.div_ceil(2), w.div_ceil(2));
                room(&mut more, tall * wide * across.o);
                across.run(&s.x, h, w, &mut more, Then::Nothing, &mut s.room);
                std::mem::swap(&mut s.x, &mut more);
                (h, w, c) = (tall, wide, across.o);
            }
            b.b.run(&s.y, h, w, &mut s.x, Then::AddRelu, &mut s.room);
        }
        // Each number's mean and deviation over the time, in 32 bits.
        let pooled = room(&mut s.pooled, 2 * c * h);
        let one = F::splat(1.0 / w as f32);
        for f in 0..h {
            let line = &s.x[f * w * c..][..w * c];
            for d in (0..c).step_by(W) {
                let at = |t: usize| Simd::from_slice(&line[t * c + d..][..W]);
                let mean = (0..w).fold(F::splat(0.0), |all, t| all + V::wide(at(t))) * one;
                let var = (0..w).fold(F::splat(0.0), |all, t| { let v = V::wide(at(t)) - mean; v.fuse(v, all) }) * F::splat(1.0 / (w as f32 - 1.0));
                for l in 0..W {
                    pooled[(d + l) * LEFT + f] = mean[l];
                    pooled[(c + d + l) * LEFT + f] = (var[l] + 1e-8).sqrt();
                }
            }
        }
        let mut out = [0f32; DIM];
        let mut all = 0.0;
        for (v, w) in pooled.iter().zip(self.last.as_chunks::<DIM>().0) {
            let v = *v * self.scale;
            all += v;
            for (o, w) in out.as_chunks_mut::<W>().0.iter_mut().zip(w.as_chunks::<W>().0) {
                *o = Simd::<i8, W>::from_array(*w).cast::<f32>().fuse(F::splat(v), F::from_array(*o)).to_array();
            }
        }
        for (o, b) in out.iter_mut().zip(&self.bias) {
            *o += b + all * self.lift;
        }
        let size = out.iter().map(|v| *v as f64 * *v as f64).sum::<f64>().sqrt();
        out.map(|v| (v as f64 / if size == 0.0 { 1.0 } else { size }) as f32)
    }
}


