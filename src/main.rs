//! dia MODEL.dia SOUND.f32 [--threads N] [--speakers N] [--repeat N]: prints each span's start, end, speaker and overlap.
//! dia nets MODEL.dia SOUND.f32 SCORES VOICES: times each network, and writes what it gives, for tests/parity.py.
//! dia vad MODEL.vad SOUND.f32 OUT: writes how likely there is speech in each 512 samples, for tools/vad.py.
//!
//! Sound is raw little-endian f32 samples at 16 kHz.
#![allow(clippy::needless_range_loop)]
#![cfg_attr(target_feature = "fp16", feature(f16, stdarch_neon_f16))]

mod cluster;
#[path = "../zipformer-rattle/src/coder.rs"]
#[allow(dead_code)]
mod coder;
mod conv;
mod engine;
#[path = "../zipformer-rattle/src/fbank.rs"]
#[allow(dead_code)]
mod fbank;
#[path = "../zipformer-rattle/src/kern.rs"]
#[allow(dead_code)]
mod kern;
#[path = "../zipformer-rattle/src/linear.rs"]
#[allow(dead_code)]
mod linear;
mod model;
mod product;
mod spans;
#[path = "../zipformer-rattle/src/team.rs"]
#[allow(dead_code)]
mod team;
mod turns;
mod unpack;
mod vad;
mod voice;

use std::time::Instant;

fn read(path: &str) -> Result<Vec<u8>, String> {
    std::fs::read(path).map_err(|e| format!("{}: {}", path, e))
}

fn sound(path: &str) -> Result<Vec<f32>, String> {
    Ok(read(path)?.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect())
}

fn write(path: &str, v: impl Iterator<Item = f32>) -> Result<(), String> {
    std::fs::write(path, v.flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()).map_err(|e| format!("{}: {}", path, e))
}

/// The least milliseconds of `n` times
fn least(n: usize, mut f: impl FnMut()) -> f64 {
    (0..n).map(|_| { let start = Instant::now(); f(); start.elapsed().as_secs_f64() * 1e3 }).fold(f64::MAX, f64::min)
}

fn run() -> Result<(), String> {
    let usage = || "usage: dia MODEL.dia SOUND.f32 [--threads N] [--speakers N] [--repeat N]".to_string();
    let args: Vec<String> = std::env::args().skip(1).collect();
    match &args.iter().map(|a| a.as_str()).collect::<Vec<_>>()[..] {
        ["nets", model, path, scores, voices] => return nets(model, path, scores, voices),
        ["vad", model, path, out] => return speech(model, path, out),
        _ => {}
    }
    let (mut threads, mut speakers, mut repeat) = (1usize, 0usize, 1usize);
    let mut files = Vec::new();
    let mut rest = args.iter();
    while let Some(a) = rest.next() {
        let to = match a.as_str() {
            "--threads" => &mut threads,
            "--speakers" => &mut speakers,
            "--repeat" => &mut repeat,
            a if a.starts_with("--") => return Err(usage()),
            a => { files.push(a); continue }
        };
        *to = rest.next().and_then(|v| v.parse().ok()).ok_or(format!("{} needs a number", a))?;
    }
    let [model, path] = files[..] else { return Err(usage()) };
    let start = Instant::now();
    let engine = engine::Engine::new(&read(model)?).ok_or(format!("{}: not a .dia model, or a damaged one", model))?;
    let load = start.elapsed().as_secs_f64() * 1e3;
    let x = sound(path)?;
    let mut found = Vec::new();
    let ms = least(repeat.max(1), || {
        let mut session = engine::Session::default();
        while engine.hear(&mut session, &x, 0, threads) < 1.0 {}
        let names = session.speakers(speakers, cluster::NEAR);
        found = session.spans.into_iter().zip(names).collect();
    });
    for (s, name) in &found {
        println!("{:.4}\t{:.4}\t{}\t{:.3}", s.start, s.end, name, s.overlap);
    }
    let seconds = x.len() as f64 / 16000.0;
    eprintln!("{}: {:.1} s in {:.0} ms, {:.0} x real time, and {:.0} ms to load", path, seconds, ms, seconds * 1e3 / ms, load);
    Ok(())
}

fn nets(model: &str, path: &str, scores: &str, voices: &str) -> Result<(), String> {
    let file = read(model)?;
    let mut r = model::checked(&file).and_then(model::Reader::new).ok_or("not a whole .dia model")?;
    let (turns, voice) = turns::Turns::read(&mut r).zip(voice::Voice::read(&mut r)).ok_or("not a .dia model of this version")?;
    let x = sound(path)?;
    let some = |from: usize, n: usize| x.get(from..from + n).ok_or("takes a sound of 25 seconds");
    let (mut space, mut out) = (turns::Space::default(), vec![Vec::new(); turns::BATCH]);
    for n in [1, turns::BATCH] {
        let windows = (0..n).map(|i| some(i * spans::STEP, turns::WINDOW)).collect::<Result<Vec<_>, _>>()?;
        println!("segmentation, {} at once: {:.1} ms a window", n, least(9, || turns.run(&windows, &mut space, &mut out)) / n as f64);
    }
    write(scores, out.into_iter().flatten())?;
    let (mut space, mut all) = (voice::Space::default(), Vec::new());
    for n in [35200, 56000, 8000, 19744, 96000] {
        let (x, mut v) = (some(16000, n)?, [0.0; voice::DIM]);
        println!("voice of {} samples: {:.1} ms", n, least(9, || v = voice.run(x, &mut space)));
        all.extend(v);
    }
    write(voices, all.into_iter())
}

fn speech(model: &str, path: &str, out: &str) -> Result<(), String> {
    let mut vad = vad::Vad::new(&read(model)?).ok_or(format!("{}: not a .vad model, or a damaged one", model))?;
    let x = sound(path)?;
    let mut found = Vec::new();
    let ms = least(5, || {
        vad.reset();
        found = x.as_chunks().0.iter().map(|x| vad.hear(x)).collect();
    });
    eprintln!("{} steps, {:.1} us each", found.len(), ms * 1e3 / found.len() as f64);
    write(out, found.into_iter())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("{}", e);
        std::process::exit(1);
    }
}
