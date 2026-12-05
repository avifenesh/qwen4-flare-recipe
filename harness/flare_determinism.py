#!/usr/bin/env python3
"""Flare: does the same prompt give the same next-token log-probabilities at different times in one server?
Pass A asks N panel positions once each; pass B asks them again in reverse order; pass C once more in the first order.
Reports KL to the BF16 reference per pass (top-128 reference tokens) and how many positions changed between passes.
usage: flare_determinism.py PANEL.npz BASE_URL OUT.json [--every K]"""
import json, sys, urllib.request
import numpy as np
panel, base, out = sys.argv[1:4]
every = int(sys.argv[sys.argv.index("--every") + 1]) if "--every" in sys.argv else 6
z = np.load(panel, allow_pickle=True)
ref, prefixes, meta = z["ref"], z["prefix"], z["meta"]
def ask(tokens, ids):
    body = {"model": "qwen4", "prompt": tokens, "temperature": 0, "max_tokens": 1, "return_tokens_as_token_ids": True,
            "logprobs": 1, "logprob_token_ids": [int(i) for i in ids]}
    req = urllib.request.Request(base + "/v1/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        r = json.load(r)
    d = r["choices"][0]["logprobs"]
    top = {int(k.removeprefix("token_id:")): v for k, v in d["top_logprobs"][0].items()}
    return np.array([top[int(i)] for i in ids]), (r.get("usage", {}).get("prompt_tokens_details") or {}).get("cached_tokens", 0)
rows = list(range(0, len(ref), every))
ids = {}; res = {p: {} for p in "ABC"}
for k in rows:
    lp = ref[k].astype(np.float64); fin = np.flatnonzero(np.isfinite(lp)); ids[k] = fin[np.argsort(-lp[fin], kind="stable")[:128]]
for p, order in (("A", rows), ("B", rows[::-1]), ("C", rows)):
    for k in order:
        a, cached = ask([int(t) for t in prefixes[k]], ids[k])
        lp = ref[k].astype(np.float64)[ids[k]]
        res[p][k] = dict(lq=a, cached=int(cached), kl=float((np.exp(lp) * (lp - a)).sum()))
    kls = np.array([res[p][k]["kl"] for k in rows])
    print(f"PASS {p}: n={len(rows)} mean KL(top128) {kls.mean():.4f} median {np.median(kls):.4f} max {kls.max():.3f} fully-cached prompts {sum(res[p][k]['cached'] >= len(prefixes[k]) for k in rows)} partly-cached {sum(0 < res[p][k]['cached'] < len(prefixes[k]) for k in rows)}", flush=True)
for a, b in (("A", "B"), ("A", "C"), ("B", "C")):
    d = np.array([np.abs(res[a][k]["lq"] - res[b][k]["lq"]).max() for k in rows])
    dk = np.array([abs(res[a][k]["kl"] - res[b][k]["kl"]) for k in rows])
    print(f"CHANGE {a}->{b}: positions with max|dlogprob|>0.01: {int((d > 0.01).sum())}/{len(rows)}; >0.5: {int((d > 0.5).sum())}; median max|d| {np.median(d):.4f}; |dKL|>0.1: {int((dk > 0.1).sum())}")
worst = sorted(rows, key=lambda k: -max(res[p][k]["kl"] for p in "ABC"))[:6]
for k in worst:
    print(f"  {meta[k][0]}:{meta[k][1]}:{meta[k][2]} KL A/B/C {res['A'][k]['kl']:.3f}/{res['B'][k]['kl']:.3f}/{res['C'][k]['kl']:.3f} cached A/B/C {res['A'][k]['cached']}/{res['B'][k]['cached']}/{res['C'][k]['cached']} of {len(prefixes[k])}")
json.dump({p: {str(k): dict(kl=v["kl"], cached=v["cached"]) for k, v in res[p].items()} for p in res}, open(out, "w"))
