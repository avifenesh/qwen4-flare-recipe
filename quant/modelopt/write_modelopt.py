#!/usr/bin/env python3
"""Weight-only ModelOpt mixed-precision checkpoint writer for Qwen/Qwen4-35B-A3B (CPU, numpy).

Routed experts are not quantized here: their 4-bit codes and 16-value block scales are taken bit for bit from a
llama.cpp NVFP4 GGUF (trunk arm and MTP arm) and re-laid out in ModelOpt's per-expert tensors, the inverse of
llama.cpp's conversion/base.py _nvfp4_pack. The GGUF's per-expert power-of-two "<stem>.scale" becomes weight_scale_2.

  --experts shared (default)  gate_proj and up_proj of one expert carry ONE weight_scale_2 (the larger of the two
                              GGUF scales); the other projection's block-scale bytes are lowered by 8*n (an exact
                              2^-n in E4M3), so every weight decodes to exactly the GGUF value. Needed because the
                              loaders fuse gate/up into one w13 with one tensor scale per expert
                              (vLLM modelopt.py: w13_weight_scale_2[:, 0]).
  --experts exact             gate_proj and up_proj keep their own GGUF scale; block-scale bytes unchanged
                              (the literal inverse of the converter; used for the byte-identity round trip).

Everything else comes from the BF16 safetensors source:
  dense projections   MXFP8 (E4M3 values, one power-of-two E8M0 scale byte per 32 inputs), ModelOpt's rule
  vision (--vision q) attn.qkv / attn.proj MXFP8, mlp.linear_fc1/2 and merger.linear_fc1/2 W4A16 NVFP4
  n-gram table        --ple nvfp4: packed 4-bit + E4M3 scale per 16 values + one global weight_scale_2
                      --ple fp8:   E4M3 values + one global weight_scale
  the rest            BF16, copied byte for byte

One call writes one checkpoint directory. Parts (safetensors files) that an earlier directory already holds with
the same content key are hard-linked from it (--link-from), so variants share files.
"""
import argparse, json, math, os, re, shutil, sys, time
from multiprocessing import get_context

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import numpy as np
import mo_common as mc

TEXT = "model.language_model"
PLE = TEXT + ".layers.1.ple.ple_embedding"
DENSE_CORE = re.compile(r"^model\.language_model\.layers\.\d+\.(linear_attn\.(in_proj_qkv|in_proj_z|out_proj)"
                        r"|self_attn\.(q_proj|k_proj|v_proj|o_proj))\.weight$")
DENSE_EXTRA = re.compile(r"^model\.language_model\.layers\.\d+\.(linear_attn\.(in_proj_a|in_proj_b)"
                         r"|self_attn\.indexer\.index_qk_proj|mlp\.shared_expert\.(gate_proj|up_proj|down_proj))\.weight$")
# in_proj_b + in_proj_a are loaded as one fused in_proj_ba of output width 2 * 32 = 64. FlashInfer's CUTLASS MXFP8 GEMM
# (the dense MXFP8 kernel of SGLang on SM120) needs both sides >= 128, so --dense-ba bf16 keeps these two in BF16.
DENSE_BA = re.compile(r"^model\.language_model\.layers\.\d+\.linear_attn\.(in_proj_a|in_proj_b)\.weight$")
VIS_MXFP8 = re.compile(r"^model\.visual\.blocks\.\d+\.attn\.(proj|qkv)\.weight$")
VIS_NVFP4 = re.compile(r"^model\.visual\.(blocks\.\d+\.mlp\.linear_fc[12]|merger\.linear_fc[12])\.weight$")
EXP_PACKED = re.compile(r"\.mlp\.experts\.(gate_up_proj|down_proj)$")
PLE_SHARD = re.compile(r"\.ngram_embedding\.shard_(\d+)\.weight$")
PROJS = ("gate_proj", "up_proj", "down_proj")
GGUF_PROJ = {"gate_proj": "ffn_gate_exps", "up_proj": "ffn_up_exps", "down_proj": "ffn_down_exps"}


def natkey(s):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s)]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


_SRC = None


def src():
    global _SRC
    if _SRC is None:
        _SRC = mc.STDir(os.environ["MO_SRC"])
    return _SRC


# ------------------------------------------------------------------ generic items (copy / mxfp8 / nvfp4)

MX_SCALE = "_scale"      # ModelOpt / vLLM / Flare: <p>.weight_scale; SGLang's block-FP8 parameter: <p>.weight_scale_inv


def item_entries(kind, name, dt, shape):
    if kind == "copy":
        return [(name, dt, shape)]
    out, n = shape
    if kind == "mxfp8":
        return [(name, "F8_E4M3", (out, n)), (name + MX_SCALE, "U8", (out, n // 32))]
    if kind == "nvfp4":
        return [(name, "U8", (out, n // 2)), (name + "_scale", "F8_E4M3", (out, n // 16)), (name + "_scale_2", "F32", ())]
    raise ValueError(kind)


def quant_item(args):
    kind, name, search = args
    w = src().f32(name)
    assert np.isfinite(w).all(), name
    amax = float(np.abs(w).max())
    if kind == "mxfp8":
        c, s = mc.mxfp8_quantize(w)
        dq = mc.mxfp8_dequant(c, s)
        out = [c, s]
    else:
        s2 = mc.bf16_ceil(np.float32(amax) / np.float32(6.0 * 448.0)) if amax > 0 else np.float32(1.0)
        p, sc, _ = mc.nvfp4_quantize(w, s2, search)
        dq = mc.nvfp4_dequant(p, sc, s2)
        out = [p, sc, np.array(s2, dtype=np.float32)]
    r = (dq - w).astype(np.float64)
    den = float((w.astype(np.float64) ** 2).sum())
    stat = {"kind": kind, "shape": list(w.shape), "rel_err": math.sqrt(float((r ** 2).sum()) / den) if den else 0.0,
            "max_abs_err_over_amax": float(np.abs(r).max()) / amax if amax else 0.0}
    return name, out, stat


def write_item_part(path, items, pool, search, stats):
    s = src()
    entries = []
    for kind, name in items:
        dt, shape = s.meta(name)
        entries += item_entries(kind, name, dt, shape)
    pw = mc.PartWriter(path, entries)
    quant = [(k, n, search) for k, n in items if k != "copy"]
    it = pool.imap(quant_item, quant, chunksize=1) if quant else iter(())
    for kind, name in items:
        if kind == "copy":
            pw.write(name, s.raw(name))
            continue
        qname, out, stat = next(it)
        assert qname == name
        for (ename, _, _), arr in zip(item_entries(kind, name, *s.meta(name)), out):
            pw.write(ename, arr)
        stats[name] = stat
    pw.close()
    return entries


# ------------------------------------------------------------------ routed experts from the GGUF arm

def expert_entries(prefix, n_exp, shapes):
    e = []
    for x in range(n_exp):
        for p in PROJS:
            out, n = shapes[p]
            base = f"{prefix}.{x}.{p}"
            e += [(base + ".weight", "U8", (out, n // 2)), (base + ".weight_scale", "F8_E4M3", (out, n // 16)),
                  (base + ".weight_scale_2", "F32", ())]
    return e


def expert_part(args):
    path, arm, info, prefix, mode, bf16_prefix = args
    n_exp = None
    W, D, K, shapes = {}, {}, {}, {}
    st = {"prefix": prefix, "mode": mode}
    for p in PROJS:
        off, shape = info[p]["weight"]
        raw = np.memmap(arm, dtype=np.uint8, mode="r", offset=off, shape=tuple(shape))
        w, d = mc.ggml_nvfp4_to_modelopt(raw)          # [E, out, in/2], [E, out, in/16]
        n_exp = w.shape[0]
        sc = np.asarray(info[p]["scale"], dtype=np.float32)
        k = np.log2(sc.astype(np.float64))
        assert sc.shape == (n_exp,) and np.array_equal(k, np.round(k)), (prefix, p)
        W[p], D[p], K[p] = w, d, k.astype(np.int64)
        shapes[p] = (w.shape[1], w.shape[2] * 2)
        st[p] = {"scale_byte_min": int(d.min()), "scale_byte_max": int(d.max()), "zero_scale_bytes": int((d == 0).sum())}
        assert int(d.max()) <= 0x7E, (prefix, p, "block scale byte is not a finite UE4M3 value")
    shift = {p: np.zeros(n_exp, dtype=np.int64) for p in PROJS}
    k2 = dict(K)
    if mode == "shared":
        kgu = np.maximum(K["gate_proj"], K["up_proj"])
        for p in ("gate_proj", "up_proj"):
            shift[p] = kgu - K[p]
            k2[p] = kgu
            if shift[p].any():
                d = D[p].astype(np.int16)
                n = shift[p][:, None, None]
                # exact only while the shifted scale stays a normal E4M3 number (exponent field >= 1); a normal
                # scale is also what the Marlin W4A16 kernels keep (they zero block scales below 2^-6)
                assert (((d >> 3) > n) | (n == 0) | (d == 0)).all(), (prefix, p, "block scale would leave the normal E4M3 range")
                D[p] = np.where(d != 0, d - 8 * n, 0).astype(np.uint8)
            st[p]["scale_byte_min_out"] = int(D[p].min())
            st[p]["experts_shifted"] = int((shift[p] > 0).sum())
            st[p]["max_shift_log2"] = int(shift[p].max())
    # which half of the BF16 gate_up_proj each projection reproduces (naming sanity), first and last expert
    if bf16_prefix:
        s = src()
        gu, dn = s.raw(bf16_prefix + ".gate_up_proj"), s.raw(bf16_prefix + ".down_proj")
        half = gu.shape[1] // 2
        chk = {}
        for x in (0, n_exp - 1):
            ref = {"first": mc.bf16_to_f32(gu[x, :half]), "second": mc.bf16_to_f32(gu[x, half:]), "down": mc.bf16_to_f32(dn[x])}
            for p in PROJS:
                dq = mc.nvfp4_dequant(W[p][x], D[p][x], 2.0 ** float(k2[p][x]))
                for rname, r in ref.items():
                    if r.shape == dq.shape:
                        chk[f"e{x}.{p}~{rname}"] = round(float(np.linalg.norm(dq - r) / np.linalg.norm(r)), 4)
        st["bf16_rel_err"] = chk
    pw = mc.PartWriter(path, expert_entries(prefix, n_exp, shapes))
    for x in range(n_exp):
        for p in PROJS:
            base = f"{prefix}.{x}.{p}"
            pw.write(base + ".weight", W[p][x])
            pw.write(base + ".weight_scale", D[p][x])
            pw.write(base + ".weight_scale_2", np.array(2.0 ** float(k2[p][x]), dtype=np.float32))
    pw.close()
    st["tensors"] = n_exp * 9
    return st


def arm_index(arm, gguf_py):
    sys.path.insert(0, gguf_py)
    import gguf
    r = gguf.GGUFReader(arm)
    out = {}
    for t in r.tensors:
        m = re.match(r"^blk\.(\d+)\.(ffn_(?:gate|up|down)_exps)\.(weight|scale)$", t.name)
        if not m:
            continue
        d = out.setdefault(int(m.group(1)), {}).setdefault(m.group(2), {})
        if m.group(3) == "weight":
            assert t.tensor_type.name == "NVFP4", (t.name, t.tensor_type.name)
            d["weight"] = (int(t.data_offset), [int(x) for x in t.data.shape])
        else:
            d["scale"] = [float(x) for x in np.asarray(t.data, dtype=np.float32)]
    return out


# ------------------------------------------------------------------ n-gram (PLE) table

def ple_amax_bits(name):
    u = src().raw(name)
    return int((np.asarray(u) & 0x7FFF).max())


def ple_entries(mode, shards, shapes, with_global):
    e = []
    if with_global:
        e.append((PLE + ".ngram_embedding." + ("weight_scale_2" if mode == "nvfp4" else "weight_scale"), "F32", (1,)))
    for i, name in shards:
        rows, n = shapes[name]
        if mode == "nvfp4":
            e += [(name, "U8", (rows, n // 2)), (name + "_scale", "F8_E4M3", (rows, n // 16))]
        else:
            e.append((name, "F8_E4M3", (rows, n)))
    return e


def ple_decoded_part(args):
    """BF16 shards holding the decoded values of an NVFP4 table (same codes, block scales and global scale)."""
    path, shards, donor_dir = args
    s, d = src(), mc.STDir(donor_dir)
    s2 = float(d.raw(PLE + ".ngram_embedding.weight_scale_2").reshape(-1)[0])
    pw = mc.PartWriter(path, [(name, "BF16", s.meta(name)[1]) for _, name in shards])
    sse = den = rnd = dq2 = 0.0
    CH = 65536
    for i, name in shards:
        p, sc, u = d.raw(name), d.raw(name + "_scale"), s.raw(name)
        out = np.empty(u.shape, dtype=np.uint16)
        for r0 in range(0, u.shape[0], CH):
            dq = mc.nvfp4_dequant(np.asarray(p[r0:r0 + CH]), np.asarray(sc[r0:r0 + CH]), s2)
            b = mc.f32_to_bf16(dq)
            out[r0:r0 + CH] = b
            w, back = mc.bf16_to_f32(u[r0:r0 + CH]), mc.bf16_to_f32(b)
            r = back - w
            sse += float(np.einsum("ij,ij->", r, r, dtype=np.float64))
            den += float(np.einsum("ij,ij->", w, w, dtype=np.float64))
            r = back - dq
            rnd += float(np.einsum("ij,ij->", r, r, dtype=np.float64))
            dq2 += float(np.einsum("ij,ij->", dq, dq, dtype=np.float64))
        pw.write(name, out)
    pw.close()
    return {"shards": [i for i, _ in shards], "sse": sse, "den": den, "round_sse": rnd, "dq_den": dq2}


def ple_part(args):
    path, mode, shards, shapes, scale, with_global, search = args
    s = src()
    pw = mc.PartWriter(path, ple_entries(mode, shards, shapes, with_global))
    if with_global:
        pw.write(pw.entries[0][0], np.array([scale], dtype=np.float32))
    sse = den = 0.0
    CH = 65536
    for i, name in shards:
        u = s.raw(name)
        rows, n = u.shape
        if mode == "nvfp4":
            packed = np.empty((rows, n // 2), dtype=np.uint8)
            codes = np.empty((rows, n // 16), dtype=np.uint8)
        else:
            packed = np.empty((rows, n), dtype=np.uint8)
        for r0 in range(0, rows, CH):
            w = mc.bf16_to_f32(u[r0:r0 + CH])
            den += float(np.einsum("ij,ij->", w, w, dtype=np.float64))
            if mode == "nvfp4":
                p, c, e = mc.nvfp4_quantize(w, scale, search)
                packed[r0:r0 + CH], codes[r0:r0 + CH] = p, c
                sse += e
            else:
                c = mc.e4m3_encode(w / np.float32(scale))
                packed[r0:r0 + CH] = c
                r = mc.E4M3_LUT[c] * np.float32(scale) - w
                sse += float(np.einsum("ij,ij->", r, r, dtype=np.float64))
        pw.write(name, packed)
        if mode == "nvfp4":
            pw.write(name + "_scale", codes)
    pw.close()
    return {"shards": [i for i, _ in shards], "sse": sse, "den": den}


# ------------------------------------------------------------------ config

def quantized_layers(src_names, o):
    q = {}
    layers = sorted({int(m.group(1)) for n in src_names for m in [re.match(r"^model\.language_model\.layers\.(\d+)\.", n)] if m})
    dense = [n[: -len(".weight")] for n in sorted(src_names, key=natkey)
             if (o.dense_core == "q" and DENSE_CORE.match(n))
             or (DENSE_BA.match(n) and o.dense_ba == "q")
             or (o.dense_extra == "q" and DENSE_EXTRA.match(n) and not DENSE_BA.match(n))]
    for i in layers:
        pre = f"{TEXT}.layers.{i}."
        for d in dense:
            if d.startswith(pre):
                q[d] = {"quant_algo": "MXFP8", "group_size": 32}
        # "NVFP4" declares calibrated 4-bit activations (every expert linear then carries an input_scale)
        q[pre + "mlp.experts"] = {"quant_algo": "NVFP4" if o.trunk_act == "a4" else "W4A16_NVFP4", "group_size": 16}
    if o.lm_head == "q":
        q["lm_head"] = {"quant_algo": "MXFP8", "group_size": 32}
    if o.ple == "nvfp4":
        q[PLE + ".ngram_embedding"] = {"quant_algo": "NVFP4", "group_size": 16}
    elif o.ple == "fp8":
        q[PLE + ".ngram_embedding"] = {"quant_algo": "FP8"}
    if o.mtp_experts == "q":
        q["mtp.layers.0.mlp.experts"] = {"quant_algo": "W4A16_NVFP4", "group_size": 16}
    if o.vision == "q":
        for n in sorted(src_names, key=natkey):
            if VIS_MXFP8.match(n):
                q[n[: -len(".weight")]] = {"quant_algo": "MXFP8", "group_size": 32}
            elif VIS_NVFP4.match(n):
                q[n[: -len(".weight")]] = {"quant_algo": "W4A16_NVFP4", "group_size": 16}
    return q


def excluded_modules(o):
    """Unquantized modules named the way the published checkpoints do. Kept to entries that cannot touch a quantized
    module under any loader's matching rule (vLLM also matches by substring, SGLang needs the key to be a list)."""
    ex = [TEXT + ".embed_tokens"]
    if o.lm_head == "bf16":
        ex.insert(0, "lm_head")
    if o.vision == "bf16":
        ex.append("model.visual*")
    return ex


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--mtp-arm", required=True)
    ap.add_argument("--gguf-py", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--link-from", action="append", default=[])
    ap.add_argument("--experts", choices=("shared", "exact"), default="shared")
    ap.add_argument("--mtp-experts", choices=("q", "bf16"), default="q")
    ap.add_argument("--dense-core", choices=("q", "bf16"), default="q")
    ap.add_argument("--dense-extra", choices=("q", "bf16"), default="q")
    ap.add_argument("--dense-ba", choices=("same", "q", "bf16"), default="same",
                    help="in_proj_a / in_proj_b (fused width 64): follow --dense-extra, or MXFP8, or BF16")
    ap.add_argument("--trunk-act", choices=("a16", "a4"), default="a16",
                    help="a4: declare the trunk's routed experts NVFP4 (W4A4) and add <expert>.<proj>.input_scale, copied "
                         "from --input-scales. Weight codes and scales are unchanged; the input scales go in a part of "
                         "their own, so the expert files stay the same files. Flare's tiered expert offload needs a4.")
    ap.add_argument("--trunk-experts-from", default=None,
                    help="take the trunk's routed experts whole (codes, block scales, weight_scale_2, input_scale) from this "
                         "calibrated W4A4 ModelOpt checkpoint instead of the GGUF arm; implies --trunk-act a4")
    ap.add_argument("--input-scales", default=None,
                    help="calibrated W4A4 ModelOpt checkpoint directory to take the trunk expert input_scale tensors from")
    ap.add_argument("--lm-head", choices=("q", "bf16"), default="bf16",
                    help="output head: BF16, or MXFP8 under the entry 'lm_head' (vLLM only, and only a build whose Qwen4 "
                         "model hands its quant config to the head; Flare's schema and SGLang's loader want BF16)")
    ap.add_argument("--vision", choices=("q", "bf16"), default="q")
    ap.add_argument("--ple", choices=("nvfp4", "fp8", "bf16-of-nvfp4", "none"), default="nvfp4",
                    help="bf16-of-nvfp4: a plain BF16 table holding the decoded values of the NVFP4 table in --ple-from "
                         "(rounded to BF16), for loaders with no NVFP4 table path (SGLang)")
    ap.add_argument("--ple-from", default=None, help="directory holding the NVFP4 table for --ple bf16-of-nvfp4")
    ap.add_argument("--search", type=int, default=3, help="NVFP4 scale-code search half-window for vision and PLE")
    ap.add_argument("--ple-per-part", type=int, default=8)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--mxfp8-scale-name", choices=("weight_scale", "weight_scale_inv"), default="weight_scale",
                    help="tensor name of the E8M0 block scale of MXFP8 linears (SGLang's parameter is weight_scale_inv)")
    ap.add_argument("--stats", default=None, help="write per-tensor stats json here (default: OUT/writer_manifest.json only)")
    o = ap.parse_args()
    global MX_SCALE
    MX_SCALE = "_scale" if o.mxfp8_scale_name == "weight_scale" else "_scale_inv"
    dq = "q" if MX_SCALE == "_scale" else "qinv"
    if o.dense_ba == "same":
        o.dense_ba = o.dense_extra
    os.environ["MO_SRC"] = o.src
    os.makedirs(o.out, exist_ok=True)
    s = src()
    names = sorted(s.names(), key=natkey)
    t0 = time.time()

    text, core, extra, vision, ple = [], [], [], [], {}
    for n in names:
        if EXP_PACKED.search(n):
            continue
        m = PLE_SHARD.search(n)
        if m:
            ple[int(m.group(1))] = n
        elif n.startswith("model.visual."):
            vision.append(n)
        elif DENSE_CORE.match(n):
            core.append(n)
        elif DENSE_EXTRA.match(n):
            extra.append(n)
        else:
            text.append(n)
    n_layers = 1 + max(int(re.match(r"^model\.language_model\.layers\.(\d+)\.", n).group(1))
                       for n in names if n.startswith(TEXT + ".layers."))
    arm = arm_index(o.arm, o.gguf_py)
    marm = arm_index(o.mtp_arm, o.gguf_py)
    assert sorted(arm) == list(range(n_layers)), sorted(arm)
    assert len(marm) == 1, sorted(marm)

    # parts: (content key, kind, payload); the key names the content, so equal keys are the same bytes
    parts = [("text-bf16", "items", [("copy", n) for n in text]),
             (f"dense-core-{dq if o.dense_core == 'q' else 'bf16'}", "items", [("mxfp8" if o.dense_core == "q" else "copy", n) for n in core]),
             (f"dense-extra-{dq if o.dense_extra == 'q' else 'bf16'}", "items", [("mxfp8" if o.dense_extra == "q" else "copy", n) for n in extra])]
    if o.dense_ba != o.dense_extra:
        # in_proj_a / in_proj_b stored differently from the indexer projection and the shared experts: two parts
        parts[-1:] = [(f"dense-ixsh-{dq if o.dense_extra == 'q' else 'bf16'}", "items",
                       [("mxfp8" if o.dense_extra == "q" else "copy", n) for n in extra if not DENSE_BA.match(n)]),
                      (f"dense-ba-{dq if o.dense_ba == 'q' else 'bf16'}", "items",
                       [("mxfp8" if o.dense_ba == "q" else "copy", n) for n in extra if DENSE_BA.match(n)])]
    if o.lm_head == "q":
        # the output head leaves the BF16 part and becomes its own MXFP8 part
        parts[0] = ("text-bf16-nohead", "items", [("copy", n) for n in text if n != "lm_head.weight"])
        parts.insert(1, (f"lm-head-{dq}", "items", [("mxfp8", "lm_head.weight")]))
    if o.trunk_experts_from:
        o.trunk_act = "a4"
        donor = mc.STDir(o.trunk_experts_from)
        tag = os.path.basename(os.path.normpath(o.trunk_experts_from))
        for i in range(n_layers):
            dn = []
            for x in range(256):
                pre = f"{TEXT}.layers.{i}.mlp.experts.{x}."
                for suf in ("weight_scale_2", "input_scale"):   # the fused gate/up GEMM has one of each per expert
                    g, u = (donor.raw(pre + p + "." + suf).reshape(-1)[0] for p in ("gate_proj", "up_proj"))
                    if not (g == u and g > 0):
                        raise SystemExit(f"{pre}gate_proj/up_proj {suf} differ in {o.trunk_experts_from}: {g} vs {u}")
                dn += [pre + p + "." + suf for p in PROJS for suf in ("weight", "weight_scale", "weight_scale_2", "input_scale")]
            parts.append((f"exp-from-{tag}-L{i:02d}", "copyfrom", (o.trunk_experts_from, dn)))
    else:
        for i in range(n_layers):
            parts.append((f"exp-{o.experts}-L{i:02d}", "experts",
                          (o.arm, {p: arm[i][GGUF_PROJ[p]] for p in PROJS}, f"{TEXT}.layers.{i}.mlp.experts", o.experts,
                           f"{TEXT}.layers.{i}.mlp.experts")))
    if o.trunk_act == "a4" and not o.trunk_experts_from:
        if not o.input_scales:
            raise SystemExit("--trunk-act a4 needs --input-scales DIR")
        donor = mc.STDir(o.input_scales)
        isn = [f"{TEXT}.layers.{i}.mlp.experts.{x}.{p}.input_scale" for i in range(n_layers) for x in range(256) for p in PROJS]
        for i in range(n_layers):          # the fused gate/up GEMM has one activation scale per expert
            for x in range(256):
                g, u = (donor.raw(f"{TEXT}.layers.{i}.mlp.experts.{x}.{p}.input_scale").reshape(-1)[0] for p in ("gate_proj", "up_proj"))
                assert g == u and g > 0, (i, x, float(g), float(u))
        parts.append(("exp-input-scales-" + os.path.basename(os.path.normpath(o.input_scales)), "copyfrom", (o.input_scales, isn)))
    if o.mtp_experts == "q":
        (mb, minfo), = marm.items()
        parts.append((f"mtp-exp-{o.experts}", "experts",
                      (o.mtp_arm, {p: minfo[GGUF_PROJ[p]] for p in PROJS}, "mtp.layers.0.mlp.experts", o.experts,
                       "mtp.layers.0.mlp.experts")))
    else:
        parts.append(("mtp-exp-bf16", "items", [("copy", n) for n in names if n.startswith("mtp.") and EXP_PACKED.search(n)]))
    if o.vision == "q":
        vis = [("mxfp8" if VIS_MXFP8.match(n) else "nvfp4" if VIS_NVFP4.match(n) else "copy", n) for n in vision]
        parts.append((f"vision-{dq}-s{o.search}-b16", "items", vis))
    else:
        parts.append(("vision-bf16", "items", [("copy", n) for n in vision]))
    ple_idx = sorted(ple)
    if o.ple != "none":
        for j in range(0, len(ple_idx), o.ple_per_part):
            key = f"ple-{o.ple}-{j // o.ple_per_part:02d}" + (f"-s{o.search}" if o.ple in ("nvfp4", "bf16-of-nvfp4") else "") + "-b16"
            parts.append((key, "ple", [(i, ple[i]) for i in ple_idx[j:j + o.ple_per_part]]))
    n_parts = len(parts)
    fname = {key: f"model-{i + 1:05d}-of-{n_parts:05d}.safetensors" for i, (key, _, _) in enumerate(parts)}

    # earlier directories whose parts can be linked
    donors = {}
    for d in o.link_from:
        mf = os.path.join(d, "writer_manifest.json")
        if os.path.isfile(mf):
            for key, f in json.load(open(mf))["parts"].items():
                if os.path.isfile(os.path.join(d, f)):
                    donors.setdefault(key, os.path.join(d, f))
    mpath = os.path.join(o.out, "writer_manifest.json")
    manifest = json.load(open(mpath)) if os.path.isfile(mpath) else {}
    old = manifest.get("parts", {})
    stats = manifest.get("stats", {})
    if old and old != {k: fname[k] for k in old if k in fname}:
        raise SystemExit(f"{o.out} holds parts of another layout; use a new directory")

    def save_manifest(done):
        manifest.update({"parts": {k: fname[k] for k in done}, "stats": stats, "options": vars(o)})
        with open(mpath + ".tmp", "w") as f:
            json.dump(manifest, f, indent=1)
        os.replace(mpath + ".tmp", mpath)

    done = [k for k in old if os.path.isfile(os.path.join(o.out, fname[k]))]
    ctx = get_context("fork")
    pool = ctx.Pool(o.threads)
    todo_exp, todo_ple = [], []
    ple_scale = None
    for key, kind, payload in parts:
        path = os.path.join(o.out, fname[key])
        if key in done:
            continue
        if key in donors:
            os.link(donors[key], path)
            dm = json.load(open(os.path.join(os.path.dirname(donors[key]), "writer_manifest.json")))
            for k2, v2 in dm.get("stats", {}).items():
                if k2 == key or (isinstance(v2, dict) and v2.get("part") == key):
                    stats[k2] = v2
            done.append(key)
            log("linked", key, "<-", donors[key])
            continue
        if kind == "items":
            st = {}
            write_item_part(path, payload, pool, o.search, st)
            for k2, v2 in st.items():
                v2["part"] = key
                stats[k2] = v2
            done.append(key)
            save_manifest(done)
            log("wrote", key, fname[key], f"{os.path.getsize(path) / 2**30:.3f} GiB", f"{time.time() - t0:.0f}s")
        elif kind == "copyfrom":
            ddir, dnames = payload
            donor = mc.STDir(ddir)
            pw = mc.PartWriter(path, [(n,) + donor.meta(n) for n in dnames])
            for n in dnames:
                pw.write(n, donor.raw(n))
            pw.close()
            stats[key] = {"part": key, "from": ddir, "tensors": len(dnames), "bytes": pw.payload}
            done.append(key)
            save_manifest(done)
            log("wrote", key, fname[key], len(dnames), "tensors from", ddir, f"{time.time() - t0:.0f}s")
        elif kind == "experts":
            todo_exp.append((key, (path,) + payload))
        else:
            todo_ple.append((key, path, payload))
    if todo_exp:
        for (key, a), st in zip(todo_exp, pool.imap(expert_part, [a for _, a in todo_exp], chunksize=1)):
            st["part"] = key
            stats[key] = st
            done.append(key)
            save_manifest(done)
            log("wrote", key, fname[key], {p: st[p].get("experts_shifted") for p in ("gate_proj", "up_proj")},
                st.get("bf16_rel_err", {}).get("e0.gate_proj~first"), f"{time.time() - t0:.0f}s")
    if todo_ple and o.ple == "bf16-of-nvfp4":
        if not o.ple_from:
            raise SystemExit("--ple bf16-of-nvfp4 needs --ple-from DIR")
        jobs = [(path, shards, o.ple_from) for _, path, shards in todo_ple]
        for (key, path, _), st in zip(todo_ple, pool.imap(ple_decoded_part, jobs, chunksize=1)):
            st["part"] = key
            st["from"] = o.ple_from
            stats[key] = st
            done.append(key)
            save_manifest(done)
            log("wrote", key, fname[key], "rel_err vs BF16 source", round(math.sqrt(st["sse"] / st["den"]), 5),
                "BF16 rounding of the decoded values", f"{math.sqrt(st['round_sse'] / st['dq_den']):.2e}", f"{time.time() - t0:.0f}s")
    elif todo_ple:
        shapes = {n: s.meta(n)[1] for n in ple.values()}
        bits = max(pool.imap_unordered(ple_amax_bits, [ple[i] for i in ple_idx], chunksize=1))
        amax = float(mc.bf16_to_f32(np.array([bits], dtype=np.uint16))[0])
        ple_scale = float(mc.bf16_ceil(np.float32(amax) / np.float32(6.0 * 448.0 if o.ple == "nvfp4" else 448.0)))
        log("ple amax", amax, "global scale", ple_scale)
        jobs = [(path, o.ple, shards, shapes, ple_scale, shards[0][0] == ple_idx[0], o.search) for _, path, shards in todo_ple]
        for (key, path, _), st in zip(todo_ple, pool.imap(ple_part, jobs, chunksize=1)):
            st["part"] = key
            st["amax"] = amax
            st["scale"] = ple_scale
            stats[key] = st
            done.append(key)
            save_manifest(done)
            log("wrote", key, fname[key], "rel_err", round(math.sqrt(st["sse"] / st["den"]), 5), f"{time.time() - t0:.0f}s")
    pool.close()
    pool.join()
    save_manifest([k for k, _, _ in parts])

    # index, config, quant config, frontend files
    weight_map, total = {}, 0
    for key, _, _ in parts:
        _, h = mc.read_header(os.path.join(o.out, fname[key]))
        for n, v in h.items():
            assert n not in weight_map, n
            weight_map[n] = fname[key]
            total += v["data_offsets"][1] - v["data_offsets"][0]
    with open(os.path.join(o.out, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {"total_size": total}, "weight_map": dict(sorted(weight_map.items(), key=lambda kv: natkey(kv[0])))}, f, indent=1)
    for fn in sorted(os.listdir(o.src)):
        p = os.path.join(o.src, fn)
        if fn.endswith(".safetensors") or fn.startswith(".") or fn in ("model.safetensors.index.json", "config.json", "README.md"):
            continue
        q = os.path.join(o.out, fn)
        if os.path.isdir(p):
            shutil.copytree(p, q, dirs_exist_ok=True)
        else:
            shutil.copy2(p, q)
    cfg = json.load(open(os.path.join(o.src, "config.json")))
    ql = quantized_layers(names, o)
    ex = excluded_modules(o)
    if o.ple == "nvfp4":
        cfg["text_config"]["ple_embedding_dtype"] = "nvfp4"
    # "modelopt" names the layout for the loaders; the files were written by this script, not by the ModelOpt library
    producer = {"name": "modelopt", "version": "0.0.0"}
    qc = {"quant_method": "modelopt", "quant_algo": "MIXED_PRECISION", "kv_cache_quant_algo": None, "producer": producer,
          "quantized_layers": ql}
    hq = {"producer": producer, "quantization": {"quant_algo": "MIXED_PRECISION", "kv_cache_quant_algo": None, "quantized_layers": ql}}
    qc["ignore"] = ex
    hq["quantization"]["exclude_modules"] = ex
    cfg["quantization_config"] = qc
    with open(os.path.join(o.out, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
    with open(os.path.join(o.out, "hf_quant_config.json"), "w") as f:
        json.dump(hq, f, indent=2)
    if o.stats:
        with open(o.stats, "w") as f:
            json.dump(stats, f, indent=1)
    log("DONE", o.out, "parts", n_parts, "tensors", len(weight_map), "payload GiB", round(total / 2**30, 3), f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
