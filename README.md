# Who speaks when

A small engine that tells who speaks when: sound in, spans with their speakers out. It runs pyannote's segmentation 3.0, WeSpeaker's ResNet34 and clustering, and Silero VAD (16 kHz) apart from them. It needs no ONNX Runtime and no other library, and compiles for Linux, Android and browsers. The kernels, the threads and the range coder are those of [zipformer-rattle](https://github.com/ttv20/zipformer-rattle), which is a submodule here.

```sh
git clone --recursive https://github.com/ttv20/diarization-rust && cd diarization-rust
./build.sh                  # programs for x86 and ARM, libdia.so for Android, and WebAssembly; or only `./build.sh x86`
python tools/convert.py pyannote-seg-3.int8.onnx wespeaker-resnet34.int8.onnx build/speakers.dia [small]
python tools/vad.py silero_vad.onnx build/speech.vad
build/dia-x86-vnni build/speakers.dia SOUND.f32 --threads 4      # 16 kHz floats; prints start, end, speaker, overlap
```

- **C and Android:** `dia.h`. **Browser:** `web/dia.js`, in a worker if it has threads. It imports `zipformer-rattle/web/zfr.js`, so keep both where they are.
- A call does a part of the work and tells how much is done, so that it can be cancelled, which leaves the last whole result. A recording that grows keeps what was computed for it.
- A file ends with a checksum, and one without it, or a damaged one, doesn't load.
- The number of speakers may be given or not, and changed afterwards at no cost.
- **`small`** keeps the weights in a range coder and the other numbers in 16 bits. The engine opens both kinds. With the usual INT8 files that is 5.4 MB in place of 8.2, and 3.8 MB if the voice network was quantized to 3.2 bits a weight first.

## Speed

Milliseconds for 37.8 seconds of sound, all of it, on a Snapdragon 888:

| Threads | 1 | 2 | 4 |
|---|---|---|---|
| **This** | 580 | 428 | 278 |
| ONNX Runtime 1.28.2, only the networks | 1656 | 1251 | 1006 |

In Chromium on a Core Ultra 5: 817 with one thread and 255 with four. In node it takes 840, where onnxruntime-web with the same steps around it took about 2500. It takes 63 MB of memory on the phone with one thread, and 80 MB as WebAssembly.

## Tests

```sh
./build.sh test    # the convolutions against their definition, and the clustering against our website's
node tests/live.mjs build/speakers.dia SOUND.f32 [THREADS]     # a recording that grows, or is cancelled anywhere
build/dia-x86-vnni nets build/speakers.dia SOUND.f32 scores voices      # both networks against ONNX Runtime, the segmentation in floats
python tests/parity.py pyannote-seg-3.onnx wespeaker-resnet34.int8.onnx SOUND.f32 scores voices
```

`tools/wasm.mjs` measures the WebAssembly builds. The result is the same with any number of threads. Builds round differently, which moves some borders by a hundredth of a second and may, in a close call, change the number of speakers.

## Models

They are not here. `convert.py` takes the INT8 ONNX exports that [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx/releases/tag/speaker-segmentation-models) offers of [pyannote's segmentation](https://huggingface.co/pyannote/segmentation-3.0), and of [WeSpeaker's ResNet34](https://github.com/wenet-e2e/wespeaker) after dynamic quantization. `vad.py` takes the ONNX file of [Silero VAD](https://github.com/snakers4/silero-vad). They have licenses of their own.

The INT8 segmentation has a fault: the times that its sound filters are made of were rounded to 8 bits too. `convert.py` makes the filters exactly, at the same size. The engine then gives the class of the float model in 99.2% of the frames of 80 windows, in place of 87.3%, and speech that is missed, false or given to the wrong speaker goes from 13.53% to 12.38% of VoxConverse (85 recordings of its test set), and from 22.69% to 22.28% of AMI's. A `.dia` file from before this is worth making again.

Building takes Rust with the targets `aarch64-unknown-linux-musl`, `aarch64-linux-android`, `wasm32-unknown-unknown` and `wasm32-wasip1-threads`, or fewer for fewer builds, and the Android NDK in `ANDROID_NDK`. The code is under the MIT license.
