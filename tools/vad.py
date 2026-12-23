# vad.py SILERO.onnx OUT.vad: the weights for 16 kHz, in the order that src/vad.rs reads them.
# vad.py SILERO.onnx SOUND.f32 PROBABILITIES...: compares what `dia vad` wrote with ONNX Runtime.
import pathlib, sys, time, numpy as np, onnx
from onnx import numpy_helper as h

if sys.argv[2].endswith('.vad'):
    top = next(n for n in onnx.load(sys.argv[1]).graph.node if n.op_type == 'If')
    t = {i.name.removeprefix('16k/'): h.to_array(i) for i in next(a.g for a in top.attribute if a.name == 'then_branch').initializer}
    order = lambda x: x.reshape(4, 128, -1)[[0, 3, 1, 2]].ravel()  # PyTorch: input, forget, cell, output; here as ONNX has it
    sys.path.append(str(pathlib.Path(__file__).resolve().parents[1] / 'zipformer-rattle/tools'))
    from zfr import checksum
    out = bytearray(b'VAD1')
    def half(x): out.extend(x.astype('<f2').tobytes())
    def real(x): out.extend(x.astype('<f4').tobytes())
    for i in range(4):
        half(t[f'encoder.{i}.reparam_conv.weight']); real(t[f'encoder.{i}.reparam_conv.bias'])
    half(order(t['decoder.rnn.weight_ih'])); half(order(t['decoder.rnn.weight_hh']))
    real(order(t['decoder.rnn.bias_ih'] + t['decoder.rnn.bias_hh']))
    real(t['decoder.decoder.2.weight']); real(t['decoder.decoder.2.bias'])
    print(pathlib.Path(sys.argv[2]).write_bytes(out + checksum(out)), 'bytes')
    sys.exit()

import onnxruntime as ort
o = ort.SessionOptions(); o.intra_op_num_threads = 1
s = ort.InferenceSession(sys.argv[1], o)
for sound, ours in zip(sys.argv[2::2], sys.argv[3::2]):
    x, state, theirs = np.fromfile(sound, '<f4'), np.zeros((2, 1, 128), np.float32), []
    x = np.concatenate([np.zeros(64, np.float32), x])
    start = time.perf_counter()
    for i in range(0, len(x) - 575, 512):
        p, state = s.run(None, {'input': x[None, i:i + 576], 'state': state, 'sr': np.array(16000)})
        theirs.append(p.item())
    each = (time.perf_counter() - start) / len(theirs) * 1e6
    theirs, ours = np.array(theirs), np.fromfile(ours, '<f4')
    other = [int(((theirs >= at) != (ours >= at)).sum()) for at in (.2, .5)]
    print(f'{sound}: {len(ours)} steps, most apart {np.abs(ours - theirs).max():.5f}, mean {np.abs(ours - theirs).mean():.6f}, other side of 0.2 / 0.5: {other}, speech {np.mean(theirs >= .5):.0%}, ORT {each:.0f} us')
