#!/usr/bin/env python3
"""Fidelity panel: next-token distribution of a served engine at fixed positions against the BF16 reference
(panel_extract.py). KL(reference || engine) in nats over the reference's kept support (llama.cpp drops reference terms
clipped at 16 below the maximum; so does this), and top-1 agreement. Requests are uncached raw token prompts.

usage: fidelity_panel.py PANEL.npz ENGINE BASE_URL OUT.json [--limit N]   ENGINE: sglang | llamacpp | flare
"""
import base64, json, sys, time, urllib.request, urllib.error, uuid
import numpy as np

panel, engine, base, out = sys.argv[1:5]
limit = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None
z = np.load(panel, allow_pickle=True)
ref, prefixes, meta = z["ref"], z["prefix"], z["meta"]
V = ref.shape[1]

def post(path, body, timeout=600):
    req = urllib.request.Request(base + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"{path} HTTP {e.code}: {e.read(600).decode(errors='replace')}") from e

def sglang(tokens):
    body = {"input_ids": tokens, "sampling_params": {"temperature": 0, "max_new_tokens": 1}, "return_logprob": True,
            "top_logprobs_num": V, "cache_salt": uuid.uuid4().hex}
    m = post("/generate", body)["meta_info"]
    lq = np.full(V, -np.inf, dtype=np.float64)
    for lp, tid, _ in m["output_top_logprobs"][0]:
        lq[tid] = lp
    return lq

def llamacpp(tokens):
    r = post("/completion", {"prompt": tokens, "n_predict": 1, "n_probs": V, "temperature": 0, "cache_prompt": False,
                             "post_sampling_probs": False})
    lq = np.full(V, -np.inf, dtype=np.float64)
    for e in r["completion_probabilities"][0]["top_logprobs"]:
        lq[e["id"]] = e["logprob"]
    return lq

FLARE_K = 1024
def flare(tokens, ref_lp):
    # Flare returns log-probabilities for requested token ids, not the full vocabulary: ask for the reference's top
    # FLARE_K tokens and treat the rest as one tail bucket (the KL over this coarser partition is a lower bound of the
    # full-vocabulary KL; with 1,024 tokens the tail mass is tiny)
    fin = np.flatnonzero(np.isfinite(ref_lp))   # the reference keeps only tokens within 16 nats of its maximum
    ids = fin[np.argsort(-ref_lp[fin], kind="stable")[:FLARE_K]]
    top, sampled = {}, None
    for s in range(0, len(ids), 128):   # the API takes at most 128 ids per request; the prompt is cached after the first
        r = post("/v1/completions", {"model": "qwen4", "prompt": tokens, "temperature": 0, "max_tokens": 1,
                                     "return_tokens_as_token_ids": True, "logprobs": 1, "logprob_token_ids": [int(i) for i in ids[s:s + 128]]})
        data = r["choices"][0]["logprobs"]
        top.update({int(k.removeprefix("token_id:")): v for k, v in data["top_logprobs"][0].items()})
        if sampled is None:
            sampled = int(data["tokens"][0].removeprefix("token_id:"))
    return ids, np.array([top[int(i)] for i in ids], dtype=np.float64), sampled

fn = {"sglang": sglang, "llamacpp": llamacpp, "flare": None}[engine]
rows = []
n = len(ref) if limit is None else min(limit, len(ref))
t0 = time.time()
for k in range(n):
    lp = ref[k].astype(np.float64); keep = np.isfinite(lp)
    if engine == "flare":
        ids, lqk, sampled = flare([int(t) for t in prefixes[k]], lp)
        pk = np.exp(lp[ids]); p_tail = max(1e-12, float(np.exp(lp[keep]).sum()) - float(pk.sum())); q_tail = max(1e-12, 1.0 - float(np.exp(lqk).sum()))
        kl = float((pk * (lp[ids] - lqk)).sum()) + p_tail * (np.log(p_tail) - np.log(q_tail))
        # top-1 is the argmax of the returned log-probabilities (the reference's top token is always among the requested
        # ids); the token Flare returns at temperature 0 is not always that argmax, so it is kept only as a side figure
        rows.append(dict(set=str(meta[k][0]), chunk=int(meta[k][1]), row=int(meta[k][2]), kl=kl, same_top1=bool(int(ids[int(np.argmax(lqk))]) == int(meta[k][4])),
                         sampled_same_top1=bool(sampled == int(meta[k][4])), returned=int(len(ids)), norm=float(np.exp(lqk).sum()), ref_tail=p_tail))
        if k % 24 == 23:
            print(f"{k+1}/{n} mean KL so far {np.mean([r['kl'] for r in rows]):.5f} ({time.time()-t0:.0f}s)", flush=True)
        continue
    lq = fn([int(t) for t in prefixes[k]])
    got = np.isfinite(lq)
    norm = float(np.exp(lq[got]).sum())
    # tokens the engine did not return share the leftover mass equally (none are expected with a full-vocabulary request)
    miss = keep & ~got
    if miss.any():
        lq = lq.copy(); lq[miss] = np.log(max(1e-12, 1.0 - norm) / miss.sum())
    p = np.exp(lp[keep])
    kl = float((p * (lp[keep] - lq[keep])).sum())
    rows.append(dict(set=str(meta[k][0]), chunk=int(meta[k][1]), row=int(meta[k][2]), kl=kl, same_top1=bool(int(np.argmax(lq)) == int(meta[k][4])),
                     returned=int(got.sum()), norm=norm))
    if k % 24 == 23:
        print(f"{k+1}/{n} mean KL so far {np.mean([r['kl'] for r in rows]):.5f} ({time.time()-t0:.0f}s)", flush=True)
res = {"engine": engine, "n": len(rows), "rows": rows}
for s in sorted({r["set"] for r in rows}) + ["all"]:
    rs = [r for r in rows if s == "all" or r["set"] == s]
    kls = np.array([r["kl"] for r in rs])
    res[s] = dict(n=len(rs), mean_kl=float(kls.mean()), sem=float(kls.std(ddof=1) / np.sqrt(len(kls))), median_kl=float(np.median(kls)),
                  same_top1=float(np.mean([r["same_top1"] for r in rs])), min_returned=int(min(r["returned"] for r in rs)), mean_norm=float(np.mean([r["norm"] for r in rs])))
    print(f"PANEL {engine} {s}: n={len(rs)} mean KL {res[s]['mean_kl']:.5f} +- {res[s]['sem']:.5f} median {res[s]['median_kl']:.5f} same top-1 {100*res[s]['same_top1']:.1f}% (returned >= {res[s]['min_returned']} of {V}, mass {res[s]['mean_norm']:.4f})")
json.dump(res, open(out, "w"))
