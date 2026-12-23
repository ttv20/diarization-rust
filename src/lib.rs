//! The interface for other languages, which dia.h describes.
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

use engine::{Engine, Session};
use vad::Vad;

/// Whether this file's INT8 product is exact on this computer. If not, dia.wasm is.
#[cfg(target_arch = "wasm32")]
#[unsafe(no_mangle)]
pub extern "C" fn dia_fits() -> bool {
    linear::fits()
}

/// Room for `size` bytes at a multiple of 4.
#[unsafe(no_mangle)]
pub extern "C" fn dia_alloc(size: usize) -> *mut u8 {
    Box::into_raw(vec![0u32; size.div_ceil(4)].into_boxed_slice()).cast()
}

/// # Safety
/// `at` is from `dia_alloc(size)`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dia_free(at: *mut u8, size: usize) {
    drop(unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(at.cast::<u32>(), size.div_ceil(4))) });
}

/// # Safety
/// `file` has `size` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dia_load(file: *const u8, size: usize) -> *mut Engine {
    Engine::new(unsafe { std::slice::from_raw_parts(file, size) }).map_or(std::ptr::null_mut(), |e| Box::into_raw(Box::new(e)))
}

/// # Safety
/// `engine` is from `dia_load`, and nothing uses it any more.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dia_unload(engine: *mut Engine) {
    drop(unsafe { Box::from_raw(engine) });
}

#[unsafe(no_mangle)]
pub extern "C" fn dia_open() -> *mut Session {
    Box::into_raw(Box::default())
}

/// # Safety
/// `session` is from `dia_open`, and nothing uses it any more.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dia_close(session: *mut Session) {
    drop(unsafe { Box::from_raw(session) });
}

/// # Safety
/// `engine` is from `dia_load` and `session` from `dia_open`, with one call at a time for each session, here and below.
/// `x` has `n` numbers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dia_hear(engine: &Engine, session: &mut Session, x: *const f32, n: usize, offset: usize, threads: usize) -> f32 {
    engine.hear(session, unsafe { std::slice::from_raw_parts(x, n) }, offset, threads)
}

/// # Safety
/// See `dia_hear`. `out` has room for `most` times three numbers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dia_speakers(session: &Session, count: usize, near: f64, out: *mut f32, most: usize) -> usize {
    if most > 0 {
        let near = if near > 0.0 { near } else { cluster::NEAR };
        for (i, (s, k)) in session.spans.iter().zip(session.speakers(count, near)).take(most).enumerate() {
            unsafe { out.add(3 * i).cast::<[f32; 3]>().write([s.start as f32, s.end as f32, k as f32]) };
        }
    }
    session.spans.len()
}

/// # Safety
/// `file` has `size` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dia_vad_load(file: *const u8, size: usize) -> *mut Vad {
    Vad::new(unsafe { std::slice::from_raw_parts(file, size) }).map_or(std::ptr::null_mut(), |v| Box::into_raw(Box::new(v)))
}

/// # Safety
/// `vad` is from `dia_vad_load`, and nothing uses it any more.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn dia_vad_unload(vad: *mut Vad) {
    drop(unsafe { Box::from_raw(vad) });
}

#[unsafe(no_mangle)]
pub extern "C" fn dia_vad_reset(vad: &mut Vad) {
    vad.reset();
}

#[unsafe(no_mangle)]
pub extern "C" fn dia_vad_hear(vad: &mut Vad, x: &[f32; vad::STEP]) -> f32 {
    vad.hear(x)
}
