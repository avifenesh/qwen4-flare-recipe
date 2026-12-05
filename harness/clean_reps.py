#!/usr/bin/env python3
"""Median of the cold cells over repetitions that the throttle join did not flag, pooled over several runs of one
configuration.   usage: clean_reps.py OUT_DIR LABEL [LABEL ...]"""
import json, re, statistics, sys
out, labels = sys.argv[1], sys.argv[2:]
rows = {}
for lab in labels:
    ok = set()
    for line in open(f"{out}/{lab}-throttle.txt"):
        m = re.match(r"OK\s+\('cold', '([^']+)', (\d+), (\d+)\)", line)
        if m: ok.add((m.group(1), int(m.group(2)), int(m.group(3))))
    for l in open(f"{out}/{lab}-probe.jsonl"):
        if not l.strip(): continue
        r = json.loads(l)
        if r.get("part") != "cold" or "error" in r: continue
        key = (r["cell"], r["conc"], r["rep"])
        if key in ok: rows.setdefault((r["cell"], r["conc"]), {}).setdefault((lab, r["rep"]), []).append(r)
for (cell, c), reps in sorted(rows.items(), key=lambda kv: (kv[0][0] != "short", kv[0][0], kv[0][1])):
    ttft = [statistics.median(x["ttft_s"] for x in rs) for rs in reps.values()]
    dec = [statistics.median(x["decode_tps"] for x in rs if x.get("decode_tps")) for rs in reps.values()]
    agg = [sum(x["completion_tokens"] for x in rs) / max(x["total_s"] for x in rs) for rs in reps.values()]
    print(f"{cell} c{c}: clean reps {len(reps)} ttft {statistics.median(ttft):.2f}s decode/req {statistics.median(dec):.1f} tok/s aggregate {statistics.median(agg):.1f} tok/s")
