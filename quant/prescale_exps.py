#!/usr/bin/env python3
"""Give the routed-expert tensors of a BF16 GGUF an NVFP4 weight scale, one power of two per expert.

llama.cpp's NVFP4 needs a "<stem>.scale" tensor next to each NVFP4 weight (for packed experts: one value per
expert), applied after the matmul. With alpha = 2^ceil(log2(amax / (6 * M_FP8))) per expert, W / alpha is exact
in BF16 and every 16-value block scale (amax_block / 6) lands in E4M3's normal range. Same idea as the
Qwen3.8-27B study's prescale.py (M_FP8 256), extended to the [n_in, n_out, n_expert] expert tensors.

usage: prescale_exps.py IN.gguf OUT.gguf GGUF_PY_DIR [M_FP8=256] [NAME_REGEX]
"""
import sys, re, math
sys.path.insert(0, sys.argv[3])
import numpy as np
import gguf

src, dst = sys.argv[1], sys.argv[2]
mfp8 = float(sys.argv[4]) if len(sys.argv) > 4 else 256.0
pat = re.compile(sys.argv[5] if len(sys.argv) > 5 else r"^blk\.\d+\.ffn_(gate|up|down)_exps\.weight$")
r = gguf.GGUFReader(src)
arch = r.fields[gguf.Keys.General.ARCHITECTURE].contents()
w = gguf.GGUFWriter(dst, arch=arch, endianess=r.endianess)
for field in r.fields.values():
    if field.name == gguf.Keys.General.ARCHITECTURE or field.name.startswith("GGUF."):
        continue
    vt = field.types[0]
    st = field.types[-1] if vt == gguf.GGUFValueType.ARRAY else None
    w.add_key_value(field.name, field.contents(), vt, sub_type=st)

def f32(u):
    return (u.astype(np.uint32) << 16).view(np.float32)

plan = []
for t in r.tensors:
    hit = pat.match(t.name) and t.tensor_type == gguf.GGMLQuantizationType.BF16 and t.data.ndim == 3
    plan.append((t, bool(hit)))
    w.add_tensor_info(t.name, t.data.shape, t.data.dtype, t.data.nbytes, t.tensor_type)
    if hit:
        n_exp = t.data.shape[0]  # numpy order is reversed: (n_expert, n_out, n_in)
        w.add_tensor_info(t.name[: -len(".weight")] + ".scale", [n_exp], np.dtype(np.float32), 4 * n_exp, gguf.GGMLQuantizationType.F32)
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_ti_data_to_file()
kmin, kmax, n = 99, -99, 0
for t, hit in plan:
    if not hit:
        w.write_tensor_data(t.data, tensor_endianess=r.endianess)
        continue
    u = np.asarray(t.data).view(np.uint16)
    out = np.empty_like(u); alphas = np.empty(u.shape[0], dtype=np.float32)
    for e in range(u.shape[0]):
        ue = u[e]; fe = f32(ue)
        amax = float(np.abs(fe).max())
        k = math.ceil(math.log2(amax / (6.0 * mfp8))) if amax > 0 else 0
        b = ((fe * np.float32(2.0 ** -k)).view(np.uint32) >> 16).astype(np.uint16)
        nz = (ue & 0x7F80) != 0   # exactness: a power-of-two multiply of a normal BF16 value keeps sign and mantissa
        assert np.array_equal((b & 0x807F)[nz], (ue & 0x807F)[nz]), (t.name, e)
        assert ((b & 0x7F80) != 0)[nz].all(), (t.name, e, "underflow")
        out[e] = b; alphas[e] = 2.0 ** k
        kmin, kmax = min(kmin, k), max(kmax, k)
    w.write_tensor_data(out.view(np.uint8).reshape(t.data.shape), tensor_endianess=r.endianess)
    w.write_tensor_data(alphas, tensor_endianess=r.endianess)
    n += 1
w.close()
print(f"scaled {n} expert tensors per expert, M_FP8={mfp8}, k range {kmin}..{kmax}")
