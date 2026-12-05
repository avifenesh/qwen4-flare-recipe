#!/usr/bin/env python3
"""Checks on the shipped checkpoint directories that need no conversion:
  - every routed-expert block-scale byte is a normal, finite E4M3 value (1.. 0x7E with exponent field >= 1): the
    Marlin W4A16 kernels of vLLM and SGLang zero block scales below 2^-6, so a subnormal scale would change a weight
  - gate_proj and up_proj of every expert carry the same weight_scale_2, every weight_scale_2 is a power of two
  - expert tensors of the variants are the same files (hard links) or byte-identical
  - MXFP8 scale tensor naming per variant; every F32 tensor-level scale is exactly representable in BF16
  - every quantized_layers entry matches the stored tensors and the reverse; the fused output / input width of every
    text-model MXFP8 linear (the dense MXFP8 GEMM of SGLang and vLLM needs both >= 128)
usage: verify_shipped.py REFERENCE_DIR [DIR | flare:DIR ...]
The first directory is the reference for the expert-file identity (the Flare layout). The width rule fails the run only
for the directories after it, and not for those given as flare:DIR (Flare's schema requires MXFP8 in_proj_a / in_proj_b
and its GEMM is not FlashInfer's CUTLASS one)."""
import json, os, re, sys, collections
import numpy as np
import mo_common as mc

ok = True
first = None
FLARE = {a[len("flare:"):] for a in sys.argv[2:] if a.startswith("flare:")}
for d in [sys.argv[1]] + [a[len("flare:"):] if a.startswith("flare:") else a for a in sys.argv[2:]]:
    ck = mc.STDir(d)
    names = ck.names()
    ex = [n for n in names if re.search(r"\.mlp\.experts\.\d+\.(gate|up|down)_proj\.weight_scale$", n)]
    lo, hi, n_bytes = 255, 0, 0
    for n in ex:
        r = ck.raw(n)
        lo, hi, n_bytes = min(lo, int(r.min())), max(hi, int(r.max())), n_bytes + r.size
    s2 = {n: float(ck.raw(n).reshape(-1)[0]) for n in names if re.search(r"\.mlp\.experts\.\d+\.(gate|up|down)_proj\.weight_scale_2$", n)}
    gu_diff = sum(1 for n, v in s2.items() if ".gate_proj." in n and s2[n.replace(".gate_proj.", ".up_proj.")] != v)
    pow2 = all(v > 0 and np.log2(v) == round(np.log2(v)) for v in s2.values())
    k = collections.Counter(int(np.log2(v)) for v in s2.values())
    inputs = sum(1 for n in names if n.endswith(".input_scale"))
    mx = collections.Counter("weight_scale_inv" if n.endswith(".weight_scale_inv") else "weight_scale"
                             for n in names if n.endswith((".weight_scale", ".weight_scale_inv")) and ck.meta(n)[0] == "U8"
                             and ".ngram_embedding." not in n)
    fl = [n for n in names if ck.meta(n)[0] == "F32" and n.endswith(("weight_scale", "weight_scale_2"))]
    fl_bf16 = sum(1 for n in fl if (int(ck.raw(n).reshape(-1)[0].view(np.uint32)) & 0xFFFF) == 0)
    files = sorted({ck.t[n][0] for n in ex})
    ino = [(os.stat(f).st_ino, os.stat(f).st_nlink) for f in files]
    # input scales: none for weight-only experts; three per expert where the config declares NVFP4 (W4A4), gate == up
    cfg0 = json.load(open(os.path.join(d, "config.json")))["quantization_config"]["quantized_layers"]
    a4 = [k for k, e in cfg0.items() if k.endswith(".mlp.experts") and e["quant_algo"] == "NVFP4"]
    in_names = [n for n in names if n.endswith(".input_scale")]
    in_ok = len(in_names) == 3 * 256 * len(a4) and all(
        (k + f".{x}.{p}.input_scale") in ck for k in a4 for x in (0, 255) for p in ("gate_proj", "up_proj", "down_proj"))
    in_ok &= all(float(ck.raw(n).reshape(-1)[0]) > 0 and ck.raw(n).reshape(-1)[0] == ck.raw(n.replace(".gate_proj.", ".up_proj.")).reshape(-1)[0]
                 for n in in_names if ".gate_proj." in n)
    good = lo >= 8 and hi <= 0x7E and gu_diff == 0 and pow2 and in_ok and fl_bf16 == len(fl)
    ok &= good
    print(f"{os.path.basename(d.rstrip('/'))}: expert scale tensors {len(ex)}, block-scale bytes {n_bytes}, byte min {lo} max {hi} "
          f"(normal E4M3: {lo >= 8 and hi <= 0x7E}); weight_scale_2 tensors {len(s2)}, powers of two {pow2}, log2 range "
          f"{min(k)}..{max(k)}, experts whose gate/up scale differ {gu_diff}; input_scale tensors {inputs} (W4A4 layers {len(a4)}, consistent {in_ok}); "
          f"MXFP8 scale names {dict(mx)}; F32 tensor scales exact in BF16 {fl_bf16}/{len(fl)}; "
          f"expert files {len(files)}, link counts {sorted(set(n for _, n in ino))}")
    if first is None:
        first = [i for i, _ in ino]
    else:
        same = first == [i for i, _ in ino]
        print("   expert files are the same inodes as in the first directory:", same)
        ok &= same
    cfg = json.load(open(os.path.join(d, "config.json")))
    q = cfg["quantization_config"]
    # every quantized_layers entry against the stored tensors, and every stored quantized linear against the entries
    ql, bad = q["quantized_layers"], []
    for k, e in ql.items():
        a = e["quant_algo"]
        if k.endswith(".mlp.experts"):
            w = k + ".0.gate_proj.weight"
            good_e = (a in ("W4A16_NVFP4", "NVFP4") and w in ck and ck.meta(w)[0] == "U8" and (k + ".gate_up_proj") not in ck
                      and ((k + ".0.gate_proj.input_scale") in ck) == (a == "NVFP4"))
        elif k.endswith(".ngram_embedding"):
            dt = ck.meta(k + ".shard_0.weight")[0]
            good_e = (a == "FP8" and dt == "F8_E4M3" and (k + ".weight_scale") in ck) or (
                a == "NVFP4" and dt == "U8" and (k + ".weight_scale_2") in ck and (k + ".shard_0.weight_scale") in ck)
        elif a == "MXFP8":
            w = k + ".weight"
            sc = [x for x in (w + "_scale", w + "_scale_inv") if x in ck]
            good_e = w in ck and ck.meta(w)[0] == "F8_E4M3" and len(sc) == 1 and ck.meta(sc[0]) == ("U8", (ck.meta(w)[1][0], ck.meta(w)[1][1] // 32))
        elif a == "W4A16_NVFP4":
            w = k + ".weight"
            good_e = w in ck and ck.meta(w)[0] == "U8" and (w + "_scale") in ck and (w + "_scale_2") in ck
        else:
            good_e = False
        if not good_e:
            bad.append(k)
    for n in names:
        if not n.endswith(".weight") or ".mlp.experts." in n or ".ngram_embedding." in n:
            continue
        stored_q = ck.meta(n)[0] in ("F8_E4M3", "U8")
        if stored_q != (n[: -len(".weight")] in ql):
            bad.append(n)
    # output and input width of every MXFP8 linear as the loaders fuse them (FlashInfer CUTLASS MXFP8 needs both >= 128)
    fuse = {"in_proj_qkv": "in_proj_qkvz", "in_proj_z": "in_proj_qkvz", "in_proj_a": "in_proj_ba", "in_proj_b": "in_proj_ba",
            "q_proj": "qkv_proj", "k_proj": "qkv_proj", "v_proj": "qkv_proj", "gate_proj": "gate_up_proj", "up_proj": "gate_up_proj"}
    widths = collections.defaultdict(lambda: [0, 1 << 30])
    for k, e in ql.items():
        if e["quant_algo"] != "MXFP8" or k.startswith("model.visual."):
            continue
        out_w, in_w = ck.meta(k + ".weight")[1]
        parent, _, leaf = k.rpartition(".")
        g = widths[(parent + "." if parent else "") + fuse.get(leaf, leaf)]
        g[0] += out_w
        g[1] = min(g[1], in_w)
    small = sorted(k for k, (o_w, i_w) in widths.items() if o_w < 128 or i_w < 128)
    ab = collections.Counter(ck.meta(n)[0] for n in names if re.search(r"\.linear_attn\.in_proj_[ab]\.weight$", n))
    # the first directory is the reference (the Flare layout, whose schema requires MXFP8 in_proj_a / in_proj_b and
    # whose GEMM is not FlashInfer's CUTLASS one): narrow widths are reported there but do not fail the run
    ok &= not bad and (not small or d == sys.argv[1] or d in FLARE)
    print(f"   config entries {len(ql)} consistent with stored tensors: {not bad}" + (f" (first bad: {bad[:3]})" if bad else "")
          + f"; fused MXFP8 linears {len(widths)}, min output width {min([o_w for o_w, _ in widths.values()], default=None)}, "
          f"min input width {min([i_w for _, i_w in widths.values()], default=None)}, under 128: {len(small)}" + (f" (e.g. {small[0]})" if small else "")
          + f"; in_proj_a/b stored as {dict(ab)}")
    print("   quantization_config:", {k2: v for k2, v in q.items() if k2 != "quantized_layers"},
          "entries:", dict(collections.Counter(v["quant_algo"] for v in q["quantized_layers"].values())),
          "ple_embedding_dtype:", cfg["text_config"].get("ple_embedding_dtype"))
print("VERIFY", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
