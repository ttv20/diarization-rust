//! pyannote's segmentation 3.0: 10 s of sound to 589 frames of 7 classes. 0 is silence, 1 to 3 one speaker, and 4 to 6
//! two at once. SincNet, then four LSTMs in both directions, then three linear layers.
//!
//! Several windows go through the LSTMs together, as the matrix kernels take several rows in the time of one.

use crate::kern::*;
use crate::linear::{Linear, Q};
use crate::model::Reader;
use crate::product::{Product, Short};
use crate::team::Team;

pub const WINDOW: usize = 160_000;
pub const FRAMES: usize = 589;
pub const CLASSES: usize = 7;
/// How many windows are worth taking together
pub const BATCH: usize = 4;

const HALF: usize = 125; // of a filter's 251 taps, without the middle one
const TAPS: usize = 2 * HALF + 1;
const STRIDE: usize = 10;
const FILTERS: usize = 80;
/// The channels after each of the two convolutions
const MORE: usize = 60;
pub const HIDDEN: usize = 128;

struct Norm {
    scale: Vec<f32>,
    bias: Vec<f32>,
}

struct Direction {
    w: Linear,
    r: Linear,
    bias: Vec<Real>,
}

struct Dense {
    i: usize,
    o: usize,
    w: Product,
    bias: Vec<Real>,
}

pub struct Turns {
    wave: Norm,
    /// The filters that are the same in both directions, and those that change their sign
    even: Product,
    odd: Product,
    norms: Vec<Norm>,
    convs: Vec<Conv>,
    lstms: Vec<[Direction; 2]>,
    dense: Vec<Dense>,
}

/// Over 5 frames
struct Conv {
    w: Product,
    bias: Vec<Real>,
}

#[derive(Default)]
pub struct Space {
    a: Vec<Real>,
    b: Vec<Real>,
    rows: Vec<Real>,
    x: [Vec<Real>; BATCH],
    y: [Vec<Real>; BATCH],
    gates: [Vec<Real>; BATCH],
    q: Vec<Q>,
    short: Short,
    team: Team,
}

impl Dense {
    fn read(r: &mut Reader, i: usize, o: usize) -> Option<Dense> {
        Some(Dense { i, o, w: r.matrix(i, o, |k, d| k * o + d)?, bias: r.reals(o)? })
    }

    /// For `n` rows
    fn run(&self, x: &[Real], n: usize, out: &mut Vec<Real>, short: &mut Short) {
        let out = &mut room(out, n * self.o)[..];
        self.w.run(&x[..n * self.i], n, out, self.o, short);
        for row in out.chunks_exact_mut(self.o) {
            zip(row, &self.bias, |v, b| v + b);
        }
    }
}

impl Conv {
    /// `x` has frames of `i` channels.
    fn run(&self, x: &[Real], i: usize, out: &mut Vec<Real>, rows: &mut Vec<Real>, short: &mut Short) {
        const ROWS: usize = 48;
        let (k, n) = (5 * i, x.len() / i - 4);
        for (at, out) in room(out, n * MORE).chunks_mut(ROWS * MORE).enumerate() {
            let n = out.len() / MORE;
            let rows = room(rows, n * k);
            for (t, row) in rows.chunks_exact_mut(k).enumerate() { row.copy_from_slice(&x[(at * ROWS + t) * i..][..k]); }
            self.w.run(rows, n, out, MORE, short);
            for out in out.chunks_exact_mut(MORE) { zip(out, &self.bias, |v, b| v + b); }
        }
    }
}

fn leaky(x: &mut [Real]) {
    each(x, |v| v.larger(v * V::all(0.01)));
}

/// The most of three rows of `c`, then each channel scaled to its own mean and deviation, then a leaky ReLU, in place.
fn pool(x: &mut [Real], c: usize, rows: usize, norm: &Norm) -> usize {
    let n = rows / 3;
    for t in 0..n {
        for i in (0..c).step_by(W) {
            let m = W.min(c - i);
            let get = |r: usize| { let mut v = [Real::default(); W]; v[..m].copy_from_slice(&x[(3 * t + r) * c + i..][..m]); V::from_array(v) };
            let v = get(0).larger(get(1)).larger(get(2)).to_array();
            x[t * c + i..][..m].copy_from_slice(&v[..m]);
        }
    }
    let x = &mut x[..n * c];
    let (mut mean, mut var) = (vec![0f32; c], vec![0f32; c]);
    for row in x.chunks_exact(c) {
        for (m, v) in mean.iter_mut().zip(row) { *m += v.wide(); }
    }
    for m in &mut mean { *m /= n as f32; }
    for row in x.chunks_exact(c) {
        for ((s, v), m) in var.iter_mut().zip(row).zip(&mean) { let d = v.wide() - m; *s += d * d; }
    }
    let scale: Vec<Real> = (0..c).map(|i| Real::of(norm.scale[i] / (var[i] / n as f32 + 1e-5).sqrt())).collect();
    let bias: Vec<Real> = (0..c).map(|i| Real::of(norm.bias[i])).collect();
    let mean: Vec<Real> = mean.into_iter().map(Real::of).collect();
    for row in x.chunks_exact_mut(c) {
        for i in 0..c { row[i] = (row[i] - mean[i]) * scale[i] + bias[i]; }
    }
    leaky(x);
    n
}

/// A step of an LSTM from the sums of its gates, which are in ONNX's order: input, output, forget, cell.
#[inline(always)]
pub fn cell(gates: &[Real; 4 * HIDDEN], h: &mut [Real; HIDDEN], c: &mut [Real; HIDDEN]) {
    let one = V::all(1.0);
    for i in (0..HIDDEN).step_by(W) {
        let [i_, o, f, new] = [0, 1, 2, 3].map(|k| V::from_slice(&gates[k * HIDDEN + i..]));
        let [i_, o, f] = [i_, o, f].map(|v| one / (one + exp(V::all(0.0) - v)));
        let now = f.fuse(V::from_slice(&c[i..]), i_ * tanh(new));
        now.copy_to_slice(&mut c[i..]);
        (o * tanh(now)).copy_to_slice(&mut h[i..]);
    }
}

impl Direction {
    fn read(r: &mut Reader, i: usize) -> Option<Direction> {
        let mut int8 = |k: usize| r.int8(k, 4 * HIDDEN, |i, j| i * 4 * HIDDEN + j).filter(|w| w.lift == 0.0).map(|w| w.linear);
        Some(Direction { w: int8(i)?, r: int8(HIDDEN)?, bias: r.reals(4 * HIDDEN)? })
    }

    /// For each of `n` windows, writes `HIDDEN` numbers of each frame of `y`, from the one at `at`.
    fn run(&self, x: &[Vec<Real>], y: &mut [Vec<Real>], at: usize, gates: &mut [Vec<Real>], q: &mut Vec<Q>, team: &Team) {
        const G: usize = 4 * HIDDEN;
        let n = x.len();
        // What the inputs give, for all the time at once
        for (x, g) in x.iter().zip(gates.iter_mut()) {
            self.w.run(&x[..FRAMES * self.w.k], FRAMES, room(g, FRAMES * G), q, team);
        }
        let (mut h, mut c) = ([Real::default(); BATCH * HIDDEN], [Real::default(); BATCH * HIDDEN]);
        let mut now = [Real::default(); BATCH * G];
        for step in 0..FRAMES {
            let t = if at == 0 { step } else { FRAMES - 1 - step };
            for b in 0..n {
                now[b * G..][..G].copy_from_slice(&gates[b][t * G..][..G]);
                zip(&mut now[b * G..][..G], &self.bias, |v, b| v + b);
            }
            self.r.add_each(&h[..n * HIDDEN], n, &mut now[..n * G], q, team);
            for b in 0..n {
                let (h, c) = (&mut h.as_chunks_mut().0[b], &mut c.as_chunks_mut().0[b]);
                cell(&now.as_chunks().0[b], h, c);
                y[b][t * 2 * HIDDEN + at..][..HIDDEN].copy_from_slice(h);
            }
        }
    }
}

impl Turns {
    pub fn read(r: &mut Reader) -> Option<Turns> {
        let norm = |r: &mut Reader, c| Some(Norm { scale: r.floats(c)?, bias: r.floats(c)? });
        let wave = norm(r, 1)?;
        let (even, odd) = (r.floats(FILTERS / 2 * (HALF + 1))?, r.floats(FILTERS / 2 * HALF)?);
        let turned = |x: &[f32], k: usize| Product::new(k, FILTERS / 2, |i, j| x[j * k + i]);
        let (even, odd) = (turned(&even, HALF + 1), turned(&odd, HALF));
        let (mut norms, mut convs) = (vec![norm(r, FILTERS)?], Vec::new());
        for i in [FILTERS, MORE] {
            convs.push(Conv { w: r.matrix(5 * i, MORE, |k, d| (d * i + k % i) * 5 + k / i)?, bias: r.reals(MORE)? });
            norms.push(norm(r, MORE)?);
        }
        let mut lstms = Vec::new();
        for i in [MORE, 2 * HIDDEN, 2 * HIDDEN, 2 * HIDDEN] {
            lstms.push([Direction::read(r, i)?, Direction::read(r, i)?]);
        }
        let dense = [(2 * HIDDEN, 128), (128, 128), (128, CLASSES)].into_iter().map(|(i, o)| Dense::read(r, i, o)).collect::<Option<_>>()?;
        Some(Turns { wave, even, odd, norms, convs, lstms, dense })
    }

    /// Up to `BATCH` windows, each of up to `WINDOW` samples with silence after them. `out` gets the scores of each one's
    /// frames, before the softmax.
    pub fn run(&self, windows: &[&[f32]], s: &mut Space, out: &mut [Vec<f32>]) {
        let n = windows.len();
        for (x, y) in windows.iter().zip(&mut s.x) {
            self.sinc(x, &mut s.a, &mut s.b, &mut s.short);
            let mut rows = pool(&mut s.a, FILTERS, (WINDOW - TAPS) / STRIDE + 1, &self.norms[0]);
            for ((conv, norm), i) in self.convs.iter().zip(&self.norms[1..]).zip([FILTERS, MORE]) {
                conv.run(&s.a[..rows * i], i, &mut s.b, &mut s.rows, &mut s.short);
                std::mem::swap(&mut s.a, &mut s.b);
                rows = pool(&mut s.a, MORE, rows - 4, norm);
            }
            assert!(rows == FRAMES);
            room(y, FRAMES * 2 * HIDDEN)[..FRAMES * MORE].copy_from_slice(&s.a[..FRAMES * MORE]);
        }
        for both in &self.lstms {
            for (d, one) in both.iter().enumerate() {
                for y in &mut s.y[..n] { room(y, FRAMES * 2 * HIDDEN); }
                one.run(&s.x[..n], &mut s.y[..n], d * HIDDEN, &mut s.gates[..n], &mut s.q, &s.team);
            }
            std::mem::swap(&mut s.x, &mut s.y);
        }
        for (x, out) in s.x[..n].iter().zip(out) {
            self.dense[0].run(&x[..FRAMES * 2 * HIDDEN], FRAMES, &mut s.a, &mut s.short);
            leaky(&mut s.a[..FRAMES * 128]);
            self.dense[1].run(&s.a[..FRAMES * 128], FRAMES, &mut s.b, &mut s.short);
            leaky(&mut s.b[..FRAMES * 128]);
            self.dense[2].run(&s.b[..FRAMES * 128], FRAMES, &mut s.a, &mut s.short);
            out.clear();
            out.extend(s.a[..FRAMES * CLASSES].iter().map(|v| v.wide()));
        }
    }

    /// The size of each filter's answer every `STRIDE` samples. A filter's two halves mirror each other, so the sound
    /// is folded, which halves the products.
    fn sinc(&self, x: &[f32], out: &mut Vec<Real>, folded: &mut Vec<Real>, short: &mut Short) {
        const ROWS: usize = 48;
        const EVEN: usize = HALF + 1;
        let n = (WINDOW - TAPS) / STRIDE + 1;
        // Over the whole window, with its silence
        let mean = (x.iter().map(|v| *v as f64).sum::<f64>() / WINDOW as f64) as f32;
        let square = x.iter().map(|v| { let d = (v - mean) as f64; d * d }).sum::<f64>() + (WINDOW - x.len()) as f64 * mean as f64 * mean as f64;
        let scale = self.wave.scale[0] / (square / WINDOW as f64 + 1e-5).sqrt() as f32;
        let mut wave = vec![Real::of(self.wave.bias[0] - mean * scale); WINDOW];
        for (w, v) in wave.iter_mut().zip(x) { *w = Real::of((v - mean) * scale + self.wave.bias[0]); }

        let out = room(out, n * FILTERS);
        let (sums, less) = room(folded, ROWS * (EVEN + HALF)).split_at_mut(ROWS * EVEN);
        for from in (0..n).step_by(ROWS) {
            let rows = ROWS.min(n - from);
            for t in 0..rows {
                let x = &wave[(from + t) * STRIDE..][..TAPS];
                let (s, d) = (&mut sums[t * EVEN..][..EVEN], &mut less[t * HALF..][..HALF]);
                let mut i = 0;
                while i < HALF {
                    // The last vector takes some of the one before it again.
                    let at = i.min(HALF - W);
                    let (a, b) = (V::from_slice(&x[at..]), V::from_slice(&x[TAPS - W - at..]).reverse());
                    (a + b).copy_to_slice(&mut s[at..at + W]);
                    (a - b).copy_to_slice(&mut d[at..at + W]);
                    i += W;
                }
                s[HALF] = x[HALF];
            }
            let out = &mut out[from * FILTERS..][..rows * FILTERS];
            self.even.run(sums, rows, out, FILTERS, short);
            self.odd.run(less, rows, &mut out[FILTERS / 2..], FILTERS, short);
            each(out, |v| v.magnitude());
        }
    }
}

