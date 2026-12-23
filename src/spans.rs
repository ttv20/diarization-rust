//! From the classes of each window's frames to spans that hold one voice each, as our website makes them.
//! The network's speakers are its own in each window, so only changes between them count here.

use crate::turns::{FRAMES, WINDOW};

pub const RATE: f64 = 16000.0;
pub const STEP: usize = WINDOW / 2;
const FPS: f64 = FRAMES as f64 / 10.0;
/// A silence of less than this many seconds splits nothing.
const PAUSE: f64 = 0.18;
/// The frames of the shortest span, of a speaker who has settled, and before a change may split
const SHORTEST: usize = 12;
const SETTLED: usize = 8;
const BEFORE_CHANGE: usize = 24;
/// Seconds that a span may have, and about how many its parts get if it has more
const LONGEST: f64 = 3.5;
const PART: f64 = 2.2;

#[derive(Clone, Copy, Debug)]
pub struct Span {
    pub start: f64,
    pub end: f64,
    /// How much of it has two speakers at once
    pub overlap: f64,
}

impl Span {
    pub fn seconds(&self) -> f64 {
        self.end - self.start
    }
}

/// Where the windows over `samples` start
pub fn windows(samples: usize) -> impl Iterator<Item = usize> {
    (0..samples.saturating_sub(WINDOW).div_ceil(STEP) + 1).map(|i| i * STEP)
}

/// The spans of a recording of `samples`, and whether speakers changed. `classes` has each window's start and frames.
pub fn spans<'a>(samples: usize, classes: impl Iterator<Item = (usize, &'a [u8])>) -> (Vec<Span>, bool) {
    let all = ((samples as f64 / RATE * FPS).ceil() as usize).max(1);
    let (mut speech, mut both, mut count) = (vec![0u8; all], vec![0u8; all], vec![0u8; all]);
    let mut change = vec![false; all];
    for (start, classes) in classes {
        let base = (start as f64 / RATE * FPS + 0.5).floor() as usize;
        let (mut last, mut run, mut settled) = (0, 0, 0);
        for (at, &c) in (base..all).zip(classes) {
            count[at] += 1;
            speech[at] += (c != 0) as u8;
            both[at] += (c >= 4) as u8;
            if (1..=3).contains(&c) {
                run = if c == last { run + 1 } else { 1 };
                last = c;
                if run == SETTLED {
                    if settled != 0 && settled != c {
                        change[(at + 1).saturating_sub(SETTLED)] = true;
                    }
                    settled = c;
                }
            }
        }
    }
    let mut on: Vec<bool> = (0..all).map(|f| count[f] > 0 && 2 * speech[f] >= count[f]).collect();
    let bridge = (PAUSE * FPS).round() as usize;
    let mut from = 0;
    while from < all {
        let to = (from..all).find(|f| on[*f] != on[from]).unwrap_or(all);
        if !on[from] && from > 0 && to < all && to - from < bridge {
            on[from..to].fill(true);
        }
        from = to;
    }

    let mut out = Vec::new();
    let mut add = |from: usize, to: usize| {
        if to - from < SHORTEST { return; }
        let (start, end) = (from as f64 / FPS, to as f64 / FPS);
        let parts = if end - start <= LONGEST { 1.0 } else { ((end - start) / PART).ceil() };
        let step = (end - start) / parts;
        for p in 0..parts as usize {
            let (a, b) = if parts == 1.0 { (start, end) } else { (start + p as f64 * step, start + (p + 1) as f64 * step) };
            let frames = (a * FPS).floor() as usize..((b * FPS).ceil() as usize).min(all);
            let heard = frames.clone().filter(|f| count[*f] > 0).count();
            let mixed = frames.filter(|f| count[*f] > 0 && 2 * both[*f] >= count[*f]).count();
            out.push(Span { start: a, end: b, overlap: mixed as f64 / heard.max(1) as f64 });
        }
    };
    let mut start = None;
    for f in 0..all {
        match start {
            None if on[f] => start = Some(f),
            Some(from) if !on[f] || (change[f] && f - from >= BEFORE_CHANGE) => {
                add(from, f);
                start = on[f].then_some(f);
            }
            _ => {}
        }
    }
    if let Some(from) = start { add(from, all); }
    (out, change.contains(&true))
}
