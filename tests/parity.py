"""parity.py SEGMENTATION.onnx EMBEDDING.onnx SOUND.f32 SCORES VOICES: compares what `dia nets` wrote with ONNX Runtime."""
import sys, numpy as np, onnxruntime as ort, torch, torchaudio
seg, emb = (ort.InferenceSession(path, providers=['CPUExecutionProvider']) for path in sys.argv[1:3])
x = np.fromfile(sys.argv[3], 'f4')
log = lambda y: y - np.logaddexp.reduce(y, 1, keepdims=True)
for i, y in enumerate(np.fromfile(sys.argv[4], 'f4').reshape(-1, 589, 7)):
    y, want = log(y), seg.run(None, {'x': x[None, None, i * 80000:][..., :160000]})[0][0]
    print(f'window {i}: the same class in {np.mean(y.argmax(1) == want.argmax(1)):.1%} of the frames, probabilities {np.abs(np.exp(y) - np.exp(want)).mean():.4f} apart')
for v, n in zip(np.fromfile(sys.argv[5], 'f4').reshape(-1, 256), [35200, 56000, 8000, 19744, 96000]):
    f = torchaudio.compliance.kaldi.fbank(torch.from_numpy(x[None, 16000:16000 + n]), num_mel_bins=80, dither=0, energy_floor=0).numpy()
    want = emb.run(None, {'feats': (f - f.mean(0))[None]})[0][0]
    print(f'voice of {n / 16000:.1f} s: cosine {v @ want / np.linalg.norm(want):.4f}')
