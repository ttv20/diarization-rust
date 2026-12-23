//! Sound in, spans with their speakers out.

use crate::cluster::{Vector, cluster};
use crate::model::{Reader, checked};
use crate::spans::{RATE, Span, spans, windows};
use crate::team::{Shared, Team};
use crate::turns::{BATCH, CLASSES, Turns, WINDOW};
use crate::unpack::unpack;
use crate::voice::Voice;
use crate::{turns, voice};
use std::collections::{BTreeMap, HashMap};

pub struct Engine {
    turns: Turns,
    voice: Voice,
}

/// One recording, whole or while it grows.
#[derive(Default)]
pub struct Session {
    /// Each window's classes, by its first sample
    windows: BTreeMap<usize, Vec<u8>>,
    /// The voices by their first and last sample. Those of the last call stay.
    known: HashMap<(usize, usize), Vector>,
    /// How many samples the last call knew of
    samples: usize,
    /// What the last call that was not cancelled found
    pub spans: Vec<Span>,
    voices: Vec<Option<Vector>>,
    changed: bool,
    /// One for each thread, while there is work
    spaces: Vec<Space>,
}

/// What one thread needs
#[derive(Default)]
struct Space {
    turns: turns::Space,
    voice: voice::Space,
    scores: [Vec<f32>; BATCH],
}

impl Engine {
    /// From a file of tools/convert.py, whole or small.
    pub fn new(file: &[u8]) -> Option<Engine> {
        let file = checked(file)?;
        let whole = if file.starts_with(b"DZP1") { Some(unpack(file)?) } else { None };
        let mut r = Reader::new(whole.as_deref().unwrap_or(file))?;
        let engine = Engine { turns: Turns::read(&mut r)?, voice: Voice::read(&mut r)? };
        r.0.is_empty().then_some(engine)
    }

    /// Does a part of the work for `x`, whose first sample is number `offset` of the recording, and gives how much of it
    /// is done: call it again with the same until that is 1, unless nobody wants the result any more. What came before
    /// `offset` was in earlier calls, and what they computed is used again.
    pub fn hear(&self, s: &mut Session, x: &[f32], offset: usize, threads: usize) -> f32 {
        let team = Team::new(threads);
        let samples = offset + x.len();
        s.spaces.resize_with(team.threads, Space::default);
        let part = |from: usize, to: usize| &x[from - offset..to.min(samples) - offset];
        // There is more sound now for a window that was filled up with silence.
        if s.samples != samples {
            s.windows.retain(|w, _| w + WINDOW <= s.samples.min(samples));
            s.samples = samples;
        }

        let starts: Vec<usize> = windows(samples).collect();
        let todo: Vec<usize> = starts.iter().copied().filter(|w| *w >= offset && !s.windows.contains_key(w)).collect();
        if !todo.is_empty() {
            // Each thread takes as many windows as there are for it, up to a batch.
            let size = todo.len().div_ceil(team.threads).clamp(1, BATCH);
            let some = &todo[..todo.len().min(size * team.threads)];
            let mut classes = vec![Vec::new(); some.len()];
            let (out, own) = (Shared::new(&mut classes), Shared::new(&mut s.spaces));
            team.gather(|| team.run(some.len().div_ceil(size), &|i, me| {
                // SAFETY: each task has its own windows, and each thread its own space.
                let (out, own) = unsafe { (out.part(i * size, size.min(some.len() - i * size)), &mut own.part(me, 1)[0]) };
                let sound: Vec<&[f32]> = some[i * size..][..out.len()].iter().map(|w| part(*w, *w + WINDOW)).collect();
                self.turns.run(&sound, &mut own.turns, &mut own.scores);
                for (out, scores) in out.iter_mut().zip(&own.scores) {
                    *out = scores.as_chunks::<CLASSES>().0.iter().map(|f| (1..CLASSES).fold(0, |best, c| if f[c] > f[best] { c } else { best }) as u8).collect();
                }
            }));
            s.windows.extend(some.iter().copied().zip(classes));
            return 0.2 * (starts.len() - (todo.len() - some.len())) as f32 / starts.len() as f32;
        }
        let seen = starts.iter().filter_map(|w| Some((*w, &s.windows.get(w)?[..])));
        let (found, changed) = spans(samples, seen);

        let key = |v: &Span| ((v.start * RATE).floor() as usize, ((v.end * RATE).floor() as usize).min(samples));
        let mut todo: Vec<(usize, usize)> = found.iter().map(key).filter(|k| k.0 >= offset && !s.known.contains_key(k)).collect();
        if !todo.is_empty() {
            // The longest first, so that no thread starts one while the others have nothing left.
            todo.sort_by_key(|k| std::cmp::Reverse(k.1 - k.0));
            let some = &todo[..todo.len().min(if team.threads > 1 { 6 * team.threads } else { 2 })];
            let mut made: Vec<Vector> = vec![[0.0; voice::DIM]; some.len()];
            let (out, own) = (Shared::new(&mut made), Shared::new(&mut s.spaces));
            team.gather(|| team.run(some.len(), &|i, me| {
                // SAFETY: as above
                let (out, own) = unsafe { (&mut out.part(i, 1)[0], &mut own.part(me, 1)[0]) };
                *out = self.voice.run(part(some[i].0, some[i].1), &mut own.voice);
            }));
            s.known.extend(some.iter().copied().zip(made));
            if some.len() < todo.len() {
                return 0.2 + 0.8 * (found.len() - (todo.len() - some.len())) as f32 / found.len() as f32;
            }
        }
        // Those that start before `x` and aren't known wait for the whole recording.
        s.voices = found.iter().map(|v| s.known.get(&key(v)).copied()).collect();
        s.known = found.iter().map(key).filter_map(|k| Some((k, *s.known.get(&k)?))).collect();
        (s.spans, s.changed) = (found, changed);
        s.spaces.clear();
        1.0
    }
}

impl Session {
    /// Each span's speaker. `count` is 0 if unknown.
    pub fn speakers(&self, count: usize, near: f64) -> Vec<usize> {
        cluster(&self.spans, &self.voices, count, near, self.changed)
    }
}
