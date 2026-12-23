//! Silero VAD, its half for 16 kHz: how likely there is speech in each 512 samples. The sizes of 129 frequencies at 4 times,
//! four convolutions over 3 frames, and one LSTM step.

use crate::kern::*;
use crate::model::{Reader, checked};
use crate::product::{Product, Short};
use crate::turns::{HIDDEN, cell};

pub const STEP: usize = 512;
const BEFORE: usize = 64; // samples of the step before that come again
const AFTER: usize = 64; // mirrored
const FFT: usize = 256;
const BINS: usize = FFT / 2 + 1;
const TIMES: usize = 4;
/// Of each convolution: channels in, channels out, stride
const CONVS: [(usize, usize, usize); 4] = [(BINS, 128, 1), (128, 64, 2), (64, 64, 2), (64, 128, 1)];

/// The model and what it remembers of one recording
pub struct Vad {
    waves: Product,
    /// A product for each of the 3 frames
    convs: Vec<([Product; 3], Vec<Real>)>,
    w: Product,
    r: Product,
    bias: Vec<Real>,
    last: Vec<Real>,
    end: f32,
    before: [f32; BEFORE],
    h: [Real; HIDDEN],
    c: [Real; HIDDEN],
    short: Short,
}

impl Vad {
    pub fn new(file: &[u8]) -> Option<Vad> {
        let mut r = Reader(checked(file)?.strip_prefix(b"VAD1")?);
        let waves = Product::new(FFT, 2 * BINS, |t, k| {
            let turn = |v: usize| (v % FFT) as f64 / FFT as f64 * std::f64::consts::TAU;
            let window = 0.5 - 0.5 * turn(t).cos();
            (window * if k < BINS { turn(k * t).cos() } else { turn((k - BINS) * t).sin() }) as f32
        });
        let mut convs = Vec::new();
        for (i, o, _) in CONVS {
            let w = r.halves(o * i * 3)?;
            convs.push(([0, 1, 2].map(|at| Product::new(i, o, |k, d| w[(d * i + k) * 3 + at])), r.reals(o)?));
        }
        let mut gates = || Some({ let w = r.halves(4 * HIDDEN * HIDDEN)?; Product::new(HIDDEN, 4 * HIDDEN, |k, d| w[d * HIDDEN + k]) });
        let (w, r_) = (gates()?, gates()?);
        let vad = Vad {
            waves, convs, w, r: r_, bias: r.reals(4 * HIDDEN)?, last: r.reals(HIDDEN)?, end: r.floats(1)?[0],
            before: [0.0; BEFORE], h: [Real::default(); HIDDEN], c: [Real::default(); HIDDEN], short: Short::default(),
        };
        r.0.is_empty().then_some(vad)
    }

    /// Before another recording
    pub fn reset(&mut self) {
        self.before.fill(0.0);
        self.h.fill(Real::default());
        self.c.fill(Real::default());
    }

    /// How likely there is speech in the next samples
    pub fn hear(&mut self, x: &[f32; STEP]) -> f32 {
        const ALL: usize = BEFORE + STEP;
        let sound: [f32; ALL + AFTER] = std::array::from_fn(|i| {
            let i = if i < ALL { i } else { 2 * (ALL - 1) - i };
            if i < BEFORE { self.before[i] } else { x[i - BEFORE] }
        });
        self.before.copy_from_slice(&x[STEP - BEFORE..]);

        let mut rows = [Real::default(); TIMES * FFT];
        for (t, row) in rows.chunks_exact_mut(FFT).enumerate() {
            for (r, v) in row.iter_mut().zip(&sound[t * (FFT / 2)..]) { *r = Real::of(*v); }
        }
        let mut parts = [Real::default(); TIMES * 2 * BINS];
        self.waves.run(&rows, TIMES, &mut parts, 2 * BINS, &mut self.short);
        let mut a = [Real::default(); TIMES * BINS];
        for (a, parts) in a.chunks_exact_mut(BINS).zip(parts.chunks_exact(2 * BINS)) {
            for k in 0..BINS { a[k] = Real::of(parts[k].wide().hypot(parts[BINS + k].wide())); }
        }

        let mut n = TIMES;
        for ((w, bias), (i, o, stride)) in self.convs.iter().zip(CONVS) {
            let mut made = [[Real::default(); TIMES * BINS]; 3];
            for (w, made) in w.iter().zip(&mut made) { w.run(&a[..n * i], n, made, o, &mut self.short); }
            let rows = n.div_ceil(stride);
            for t in 0..rows {
                let out = &mut a[t * o..][..o];
                out.copy_from_slice(bias);
                for (at, made) in made.iter().enumerate() {
                    // Before the first frame and after the last there are zeros.
                    let from = t * stride + at;
                    if (1..=n).contains(&from) { zip(out, &made[(from - 1) * o..][..o], |v, m| v + m); }
                }
                each(out, |v| v.larger(V::all(0.0)));
            }
            n = rows;
        }

        let (mut gates, mut more) = ([Real::default(); 4 * HIDDEN], [Real::default(); 4 * HIDDEN]);
        self.w.run(&a[..HIDDEN], 1, &mut gates, 4 * HIDDEN, &mut self.short);
        self.r.run(&self.h, 1, &mut more, 4 * HIDDEN, &mut self.short);
        zip(&mut gates, &more, |a, b| a + b);
        zip(&mut gates, &self.bias, |a, b| a + b);
        cell(&gates, &mut self.h, &mut self.c);
        let all: f32 = self.h.iter().zip(&self.last).map(|(h, w)| h.wide().max(0.0) * w.wide()).sum();
        1.0 / (1.0 + (-all - self.end).exp())
    }
}
