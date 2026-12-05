#!/usr/bin/env python3
"""Self-test of the codecs in mo_common.py against PyTorch's own FP8 cast and against llama.cpp's packer.
usage: selftest.py   (CPU, a few seconds)"""
import numpy as np, torch
import mo_common as mc

rng = np.random.default_rng(0)
# 1. E4M3 encode equals torch's float8_e4m3fn cast on every float16-representable magnitude up to 448 plus random values
x = np.concatenate([np.arange(0, 1 << 15, dtype=np.uint16).view(np.float16).astype(np.float32),
                    rng.standard_normal(2_000_000).astype(np.float32) * 50,
                    mc.E4M3_MID, -mc.E4M3_MID, mc.E4M3_POS, np.float32([0.0, -0.0, 448.0, -448.0])])
x = x[np.isfinite(x) & (np.abs(x) <= 448)]
mine = mc.e4m3_encode(x)
ref = torch.from_numpy(x).to(torch.float8_e4m3fn).view(torch.uint8).numpy()
bad = mine != ref
print("e4m3 encode vs torch cast: n", x.size, "mismatch", int(bad.sum()))
if bad.any():
    i = np.nonzero(bad)[0][:10]
    print(" first mismatches (x, mine, torch):", [(float(x[j]), int(mine[j]), int(ref[j])) for j in i])
ok = not bad.any()
# 2. E4M3 decode LUT equals torch
codes = np.arange(256, dtype=np.uint8)
t = torch.from_numpy(codes).view(torch.float8_e4m3fn).float().numpy()
same = np.array_equal(np.nan_to_num(t, nan=12345.0), np.nan_to_num(mc.E4M3_LUT, nan=12345.0))
print("e4m3 decode LUT vs torch:", same); ok &= same
# 3. MXFP8 round trip error and no saturation
w = (rng.standard_normal((64, 2048)) * 0.02).astype(np.float32)
c, s = mc.mxfp8_quantize(w)
dq = mc.mxfp8_dequant(c, s)
tq = torch.from_numpy(c).view(torch.float8_e4m3fn).float().numpy().reshape(64, -1, 32) * np.exp2(s.astype(np.float32) - 127)[..., None]
rel = float(np.linalg.norm(dq - w) / np.linalg.norm(w))
print("mxfp8 rel err gaussian:", round(rel, 5), "torch-decode equal:", np.array_equal(tq.reshape(64, -1), dq), "max code", int((c & 0x7F).max()))
ok &= np.array_equal(tq.reshape(64, -1), dq) and rel < 0.05 and int((c & 0x7F).max()) <= 0x7E
# 4. NVFP4 quantizer against a direct transcription of ModelOpt's rule (search 0), and search never worse
s2 = np.float32(np.abs(w).max() / (6.0 * 448.0))
p, sc, sse0 = mc.nvfp4_quantize(w, s2, 0)
b = torch.from_numpy(w).reshape(64, -1, 16)
ref_scale = (b.abs().amax(-1) / (6.0 * float(s2))).to(torch.float8_e4m3fn)
same = np.array_equal(ref_scale.view(torch.uint8).numpy(), sc)
bounds = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])
xs = b / (ref_scale.float() * float(s2)).unsqueeze(-1)
o = torch.searchsorted(bounds, xs.abs().contiguous()).to(torch.uint8)
o = o + torch.isin(xs.abs(), torch.tensor([0.75, 1.75, 3.5])).to(torch.uint8) + ((xs < 0).to(torch.uint8) << 3)
o = o.reshape(64, -1, 2)
ref_packed = (o[..., 0] | (o[..., 1] << 4)).numpy()
print("nvfp4 scale codes equal ModelOpt rule:", same, "packed equal:", np.array_equal(ref_packed, p))
ok &= same and np.array_equal(ref_packed, p)
p3, sc3, sse3 = mc.nvfp4_quantize(w, s2, 3)
dq0, dq3 = mc.nvfp4_dequant(p, sc, s2), mc.nvfp4_dequant(p3, sc3, s2)
r0, r3 = float(np.linalg.norm(dq0 - w) / np.linalg.norm(w)), float(np.linalg.norm(dq3 - w) / np.linalg.norm(w))
print("nvfp4 rel err search0:", round(r0, 5), "search3:", round(r3, 5))
ok &= r3 <= r0 and abs(float(((dq3 - w) ** 2).sum(dtype=np.float64)) - sse3) < 1e-3 * sse3
# 5. ggml <-> ModelOpt NVFP4 repack: inverse of llama.cpp's _nvfp4_pack
wt = rng.integers(0, 256, (48, 1024), dtype=np.uint8)
st = rng.integers(1, 127, (48, 128), dtype=np.uint8)
raw = mc.modelopt_to_ggml_nvfp4(wt, st)
w2, s2b = mc.ggml_nvfp4_to_modelopt(raw)
same = np.array_equal(w2, wt) and np.array_equal(s2b, st)
print("ggml->ModelOpt is the inverse of _nvfp4_pack:", same); ok &= same
# and both decode to the same numbers: ggml kvalues * (e4m3 * 0.5) vs e2m1 * e4m3
kv = np.array([0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12], dtype=np.float32)
r = raw.reshape(48, -1, 36)
gg = np.empty((48, r.shape[1], 4, 16), dtype=np.float32)
for sidx in range(4):
    d = mc.E4M3_LUT[r[:, :, sidx]] * 0.5
    q = r[:, :, 4 + sidx * 8: 12 + sidx * 8]
    gg[:, :, sidx, :8] = kv[q & 0x0F] * d[..., None]
    gg[:, :, sidx, 8:] = kv[q >> 4] * d[..., None]
mo = mc.nvfp4_dequant(wt, st, 1.0)
same = np.array_equal(gg.reshape(48, -1), mo)
print("ggml decode == ModelOpt decode:", same); ok &= same
# 6. bf16_ceil: representable, >= x, and the next BF16 value below is < x
xs = np.abs(rng.standard_normal(10000).astype(np.float32)) * 1e-3 + np.float32(1e-9)
cs = np.array([mc.bf16_ceil(v) for v in xs], dtype=np.float32)
bits = cs.view(np.uint32)
below = (((bits >> 16) - 1) << 16).astype(np.uint32).view(np.float32)
same = bool(((bits & 0xFFFF) == 0).all() and (cs >= xs).all() and (below < xs).all()) and mc.bf16_ceil(0.5) == np.float32(0.5)
print("bf16_ceil:", same); ok &= same
# 7. f32 -> BF16 rounding equals torch's cast
xs = (rng.standard_normal(1_000_000) * 0.05).astype(np.float32)
same = np.array_equal(mc.f32_to_bf16(xs), torch.from_numpy(xs).to(torch.bfloat16).view(torch.int16).numpy().view(np.uint16))
print("f32_to_bf16 vs torch:", same); ok &= same
print("SELFTEST", "PASS" if ok else "FAIL")
raise SystemExit(0 if ok else 1)
