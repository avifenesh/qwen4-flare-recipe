#!/usr/bin/env python3
"""Shared pieces of the ModelOpt mixed-precision checkpoint writer: safetensors I/O, FP8 E4M3 / MXFP8 / NVFP4 codecs,
and the inverse of llama.cpp's NVFP4 repack (conversion/base.py _nvfp4_pack).

Formats (verified against the cloned sources: llama.cpp conversion/base.py and ggml-impl.h, ModelOpt
nvfp4_tensor.py / mxfp8_tensor.py, Flare checkpoint_schema.py):
  NVFP4 (ModelOpt):  <p>.weight U8 [out, in/2], byte = code[2i] | code[2i+1] << 4, code = sign<<3 | e2m1 ordinal
                     <p>.weight_scale F8_E4M3 [out, in/16], <p>.weight_scale_2 F32 scalar
                     value = e2m1(code) * e4m3(weight_scale) * weight_scale_2
  NVFP4 (ggml):      per 64 values 36 bytes: 4 UE4M3 scale bytes, then per 16-value sub-block 8 bytes with
                     byte j = idx[j] | idx[8+j] << 4; ggml value = kvalues[idx] * (e4m3(d) * 0.5) with kvalues = 2*e2m1,
                     so the two decode to the same number from the same code and the same scale byte.
  MXFP8 (ModelOpt):  <p>.weight F8_E4M3 [out, in], <p>.weight_scale U8 [out, in/32], value = e4m3(w) * 2^(scale-127)
"""
import glob, json, os, struct
import numpy as np

ST_BYTES = {"BF16": 2, "F16": 2, "F32": 4, "F8_E4M3": 1, "U8": 1, "I8": 1, "I64": 8, "I32": 4, "U32": 4, "U16": 2}
ST_NP = {"BF16": np.uint16, "F16": np.float16, "F32": np.float32, "F8_E4M3": np.uint8, "U8": np.uint8, "I8": np.int8,
         "I64": np.int64, "I32": np.int32, "U32": np.uint32, "U16": np.uint16}


def prod(shape):
    n = 1
    for x in shape:
        n *= int(x)
    return n


def read_header(path):
    with open(path, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        h = json.loads(fh.read(n))
    h.pop("__metadata__", None)
    return 8 + n, h


class STDir:
    """Lazy reader over every *.safetensors file of a directory (memory maps, nothing is copied until asked)."""

    def __init__(self, d):
        self.dir = d
        self.t = {}
        for f in sorted(glob.glob(os.path.join(d, "*.safetensors"))):
            base, h = read_header(f)
            for k, v in h.items():
                assert k not in self.t, k
                self.t[k] = (f, v["dtype"], tuple(v["shape"]), base + v["data_offsets"][0],
                             v["data_offsets"][1] - v["data_offsets"][0])

    def __contains__(self, name):
        return name in self.t

    def names(self):
        return list(self.t)

    def meta(self, name):
        _, dt, shape, _, _ = self.t[name]
        return dt, shape

    def raw(self, name):
        """Stored bytes in the storage dtype (BF16 as uint16), shaped."""
        f, dt, shape, off, nb = self.t[name]
        if nb == 0:
            return np.zeros(shape, dtype=ST_NP[dt])
        m = np.memmap(f, dtype=ST_NP[dt], mode="r", offset=off, shape=(prod(shape),))
        return m.reshape(shape)

    def f32(self, name):
        dt, _ = self.meta(name)
        r = self.raw(name)
        if dt == "BF16":
            return bf16_to_f32(r)
        assert dt in ("F32", "F16"), (name, dt)
        return np.asarray(r, dtype=np.float32)


def bf16_to_f32(u16):
    return (np.asarray(u16).astype(np.uint32) << 16).view(np.float32)


def f32_to_bf16(x):
    """float32 -> BF16 bits (uint16), round to nearest even; finite inputs."""
    b = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    return ((b + np.uint32(0x7FFF) + ((b >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)).astype(np.uint16)


def bf16_ceil(x):
    """Smallest BF16-representable float32 >= x, for x > 0. Tensor-level scales are written with it: some loaders
    keep them in a BF16 buffer (SGLang's n-gram table scale, the Marlin FP4 global scale), and a scale that BF16
    holds exactly decodes to the same numbers in every engine. Rounding up keeps every block scale <= 448."""
    b = int(np.float32(x).view(np.uint32))
    if b & 0xFFFF:
        b = ((b >> 16) + 1) << 16
    return np.uint32(b).view(np.float32)


class PartWriter:
    """Streamed safetensors writer: header first, then the tensors in the declared order, no holes, no padding
    between tensors (Flare's inspector requires the tensor ranges to tile the file)."""

    def __init__(self, path, entries):
        hdr = {"__metadata__": {"format": "pt"}}
        off = 0
        self.entries = []
        for name, dt, shape in entries:
            nb = prod(shape) * ST_BYTES[dt]
            assert name not in hdr, name
            hdr[name] = {"dtype": dt, "shape": [int(x) for x in shape], "data_offsets": [off, off + nb]}
            self.entries.append((name, nb))
            off += nb
        raw = json.dumps(hdr, separators=(",", ":")).encode()
        raw += b" " * ((8 - len(raw) % 8) % 8)
        self.path = path
        self.tmp = path + ".tmp"
        self.f = open(self.tmp, "wb", buffering=1 << 22)
        self.f.write(struct.pack("<Q", len(raw)))
        self.f.write(raw)
        self.i = 0
        self.payload = off

    def write(self, name, arr):
        want, nb = self.entries[self.i]
        assert name == want, (name, want)
        a = np.ascontiguousarray(arr)
        assert a.nbytes == nb, (name, a.nbytes, nb)
        self.f.write(a.data if a.ndim else a.tobytes())
        self.i += 1

    def close(self):
        assert self.i == len(self.entries), (self.i, len(self.entries))
        self.f.close()
        os.replace(self.tmp, self.path)


# ---------------------------------------------------------------- FP8 E4M3

def _e4m3_table():
    c = np.arange(127)
    e, m = c >> 3, c & 7
    v = np.where(e == 0, m * 2.0 ** -9, (1 + m / 8) * 2.0 ** (e.astype(np.float64) - 7))
    return v.astype(np.float32)


E4M3_POS = _e4m3_table()                      # codes 0..0x7E, ascending, max 448
E4M3_MID = ((E4M3_POS[:-1].astype(np.float64) + E4M3_POS[1:]) / 2).astype(np.float32)
assert np.array_equal(E4M3_MID.astype(np.float64), (E4M3_POS[:-1].astype(np.float64) + E4M3_POS[1:]) / 2)
_E4M3_MIDPAD = np.append(E4M3_MID, np.float32(np.inf))
E4M3_LUT = np.full(256, np.nan, dtype=np.float32)   # signed decode, 0x7F / 0xFF are NaN
E4M3_LUT[:127] = E4M3_POS
E4M3_LUT[128:255] = -E4M3_POS


def e4m3_encode_abs(a):
    """Nearest E4M3 code (0..126) of a non-negative float32 array: round to nearest, ties to even, saturating."""
    a = np.asarray(a, dtype=np.float32)
    idx = np.searchsorted(E4M3_MID, a, side="left")
    idx += (a == _E4M3_MIDPAD[idx]) & ((idx & 1) == 1)
    return idx.astype(np.uint8)


def e4m3_encode(x):
    x = np.asarray(x, dtype=np.float32)
    return e4m3_encode_abs(np.abs(x)) | (np.signbit(x).astype(np.uint8) << 7)


# ---------------------------------------------------------------- MXFP8 (E4M3 values, E8M0 scale per 32 inputs)

def mxfp8_quantize(w):
    """ModelOpt MXFP8QTensor rule: exponent = ceil(log2(amax / 448)) per block of 32 along the input dimension,
    so no value saturates; values rounded to nearest even E4M3. Returns (codes uint8 [out,in], scale uint8 [out,in/32])."""
    w = np.asarray(w, dtype=np.float32)
    out, n = w.shape
    assert n % 32 == 0, w.shape
    b = w.reshape(out, n // 32, 32)
    amax = np.abs(b).max(-1)
    m, p = np.frexp(amax)                       # amax = m * 2^p, m in [0.5, 1); 448 = 0.875 * 2^9
    e = np.where(m <= 0.875, p - 9, p - 8).astype(np.int32)
    e = np.where(amax > 0, e, 0)                # an all-zero block gets scale 1.0
    e = np.clip(e, -127, 127)
    codes = e4m3_encode(np.ldexp(b, -e[..., None])).reshape(out, n)
    return codes, (e + 127).astype(np.uint8)


def mxfp8_dequant(codes, scale):
    out, n = codes.shape
    v = E4M3_LUT[codes].reshape(out, n // 32, 32)
    return np.ldexp(v, scale.astype(np.int32)[..., None] - 127).reshape(out, n)


# ---------------------------------------------------------------- NVFP4

E2M1 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=np.float32)
E2M1_LUT = np.concatenate([E2M1, -E2M1]).astype(np.float32)
_E2M1_BOUNDS = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=np.float32)


def e2m1_encode(x):
    """ModelOpt NVFP4QTensor._cast_fp4: nearest E2M1 value, ties to even, sign in bit 3, saturating at 6."""
    a = np.abs(x)
    o = np.searchsorted(_E2M1_BOUNDS, a, side="left").astype(np.uint8)
    o += (a == np.float32(0.75)) | (a == np.float32(1.75)) | (a == np.float32(3.5))
    o |= (x < 0).astype(np.uint8) << 3
    return o


def nvfp4_quantize(w, s2, search=0):
    """Weight-only NVFP4 of a float32 [rows, cols] matrix with tensor scale s2 (ModelOpt: amax / (6 * 448)).

    Block scale = amax_block / (6 * s2) rounded to E4M3 (ModelOpt's rule). With search > 0 the scale codes within
    +-search of that one are tried and the code with the lowest squared error of the block is kept (the same idea
    as llama.cpp's NVFP4 scale search). Returns (packed uint8 [rows, cols/2], scale codes uint8 [rows, cols/16], sse).
    """
    w = np.asarray(w, dtype=np.float32)
    rows, n = w.shape
    assert n % 16 == 0, w.shape
    s2 = np.float32(s2)
    b = w.reshape(rows, n // 16, 16)
    amax = np.abs(b).max(-1)
    base = e4m3_encode_abs(amax / (np.float32(6.0) * s2)).astype(np.int16)
    base = np.where(amax > 0, np.maximum(base, 1), 0x38)      # all-zero block: scale 1.0, like ModelOpt
    best_q = best_c = best_err = None
    for delta in ([0] if search <= 0 else [0] + [s * k for k in range(1, search + 1) for s in (-1, 1)]):
        c = np.clip(base + delta, 1, 126).astype(np.uint8)
        d = (E4M3_POS[c] * s2)[..., None]
        q = e2m1_encode(b / d)
        r = E2M1_LUT[q] * d - b
        err = np.einsum("ijk,ijk->ij", r, r)
        if best_err is None:
            best_q, best_c, best_err = q, c, err
        else:
            better = err < best_err
            if better.any():
                best_q[better] = q[better]
                best_c[better] = c[better]
                best_err[better] = err[better]
    q = best_q.reshape(rows, n // 2, 2)
    packed = q[..., 0] | (q[..., 1] << 4)
    return packed, best_c, float(best_err.sum(dtype=np.float64))


def nvfp4_dequant(packed, scale_codes, s2):
    rows, half = packed.shape
    q = np.stack([packed & 0x0F, packed >> 4], axis=-1).reshape(rows, half // 8, 16)
    d = (E4M3_LUT[scale_codes] * np.float32(s2))[..., None]
    return (E2M1_LUT[q] * d).reshape(rows, half * 2)


def ggml_nvfp4_to_modelopt(raw):
    """Inverse of llama.cpp conversion/base.py _nvfp4_pack for a stack of rows.

    raw: uint8 [..., out, n_super * 36] (ggml block_nvfp4 rows). Returns (weight uint8 [..., out, in/2],
    scale bytes uint8 [..., out, in/16]) in ModelOpt order; the scale bytes are the UE4M3 bytes unchanged.
    """
    lead = raw.shape[:-1]
    n_super = raw.shape[-1] // 36
    assert raw.shape[-1] == n_super * 36
    r = raw.reshape(*lead, n_super, 36)
    d = np.ascontiguousarray(r[..., :4]).reshape(*lead, n_super * 4)
    qs = r[..., 4:].reshape(*lead, n_super * 4, 8)
    w = np.empty((*lead, n_super * 4, 8), dtype=np.uint8)
    lo, hi = qs & 0x0F, qs >> 4                  # values 0..7 and 8..15 of each 16-value block
    w[..., 0:4] = lo[..., 0::2] | (lo[..., 1::2] << 4)
    w[..., 4:8] = hi[..., 0::2] | (hi[..., 1::2] << 4)
    return w.reshape(*lead, n_super * 32), d


def modelopt_to_ggml_nvfp4(weight, scale):
    """llama.cpp's _nvfp4_pack in numpy (used by the self-test to prove the inverse above)."""
    out, half = weight.shape
    n_blocks = scale.shape[1]
    w = weight.reshape(out, n_blocks, 8)
    vals = np.stack([w & 0x0F, w >> 4], axis=-1).reshape(out, n_blocks, 16)
    d = scale.reshape(out, n_blocks) & 0x7F
    qs = (vals[:, :, :8] | (vals[:, :, 8:] << 4)).astype(np.uint8)
    n_super = n_blocks // 4
    return np.concatenate([d.reshape(out, n_super, 4), qs.reshape(out, n_super, 32)], axis=-1).reshape(out, n_super * 36)
