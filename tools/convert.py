# convert.py SEGMENTATION.onnx EMBEDDING.onnx OUT.dia [small]: one flat file for the engine, with the weights as they are.
#
# small: as ../src/unpack.rs reads it, the weights through a range coder and the floats in 16 bits.
#
# b"DIA1", then these in the order that src/model.rs reads them, little-endian:
#   a matrix or a convolution: f32 scale, i32 zero, u8 weights in the order of ONNX (i8 ones + 128)
#   floats: f32 each
# and at the end the 12 bytes of `checksum`
import pathlib, struct, sys, numpy as np, onnx
from onnx import numpy_helper as h

seg, emb = (onnx.load(p) for p in sys.argv[1:3])
small, parts = sys.argv[4:] == ['small'], [(0, 4, b'DIA1')]
sys.path.append(str(pathlib.Path(__file__).resolve().parents[1] / 'zipformer-rattle/tools'))
from zfr import checksum
if small:
    from shrink import encode

def tensors(m):
    return {i.name: h.to_array(i) for i in m.graph.initializer}

def floats(x):
    x = np.asarray(x, '<f4')
    if small:
        assert np.abs(x - x.astype('<f2')).max() <= np.abs(x).max() / 1000
    parts.append((1, 4 * x.size, x.astype('<f2').tobytes()) if small else (0, 4 * x.size, x.tobytes()))

def bytes_(q, scale, zero):
    if q.dtype == np.int8: q, zero = (q.astype(np.int16) + 128).astype(np.uint8), int(zero) + 128
    parts.append((0, 8, np.float32(scale).tobytes() + np.int32(zero).tobytes()))
    parts.append((2, q.size, encode(q, 1.0)) if small else (0, q.size, q.tobytes()))

def weight(t, name): bytes_(t[name + '_quantized'], t[name + '_scale'], t[name + '_zero_point'])

# ---- Segmentation: SincNet's filters come from 80 numbers. The graph of the INT8 file makes them from times that
# were rounded to 8 bits, which harms them, so they are made here.
t = tensors(seg)
low = 50 + np.abs(t['sincnet.conv1d.0.filterbank.low_hz_'].astype(float))
high = np.clip(low + 50 + np.abs(t['sincnet.conv1d.0.filterbank.band_hz_']), 50, 8000)
time = 2 * np.pi * np.arange(-125, 0) / 16000
shape = t['sincnet.conv1d.0.filterbank.window_'] / time / (high - low)
even = np.hstack([(np.sin(high * time) - np.sin(low * time)) * shape, np.ones((40, 1))])
odd = (np.cos(low * time) - np.cos(high * time)) * shape
floats(t['sincnet.wav_norm1d.weight']); floats(t['sincnet.wav_norm1d.bias'])
floats(even); floats(odd)
for i in range(3):
    floats(t[f'sincnet.norm1d.{i}.weight']); floats(t[f'sincnet.norm1d.{i}.bias'])
    if i < 2:
        weight(t, f'sincnet.conv1d.{i + 1}.weight'); floats(t[f'sincnet.conv1d.{i + 1}.bias'])
for n in [n for n in seg.graph.node if n.op_type == 'DynamicQuantizeLSTM']:
    w, r, b = n.input[1:4]
    for d in range(2):
        for x in (w, r):
            x = x.removesuffix('_quantized')
            bytes_(t[x + '_quantized'][d], t[x + '_scale'][d], t[x + '_zero_point'][d])
        floats(t[b][d][:512] + t[b][d][512:])
for i, name in enumerate(['linear.0', 'linear.1', 'classifier']):
    weight(t, f'onnx::MatMul_{915 + i}'); floats(t[name + '.bias'])

# ---- Embedding: the convolutions by their numbers, which is the order of the blocks, the shortcut last.
t = tensors(emb)
for n in sorted((n for n in emb.graph.node if n.op_type == 'ConvInteger'), key=lambda n: int(n.output[0].split('_')[0])):
    weight(t, n.input[1].removesuffix('_quantized'))
    shape = next(m for m in emb.graph.node if n.output[0] + '_cast_output' in m.input).output[0]
    bias = next(m for m in emb.graph.node if m.op_type == 'Add' and shape in m.input).input[1]
    floats(t[next(m for m in emb.graph.node if bias in m.output).input[0]])
weight(t, 'model.seg_1.weight_Transposed'); floats(t['model.seg_1.bias'] - t['mean_vec'])
head = b'DZP1' + struct.pack('<I', len(parts)) + b''.join(struct.pack('<BII', kind, n, len(b)) for kind, n, b in parts) if small else b''
out = head + b''.join(b for *_, b in parts)
print(pathlib.Path(sys.argv[3]).write_bytes(out + checksum(out)), 'bytes')
