#!/usr/bin/env python3
"""Join probe rows with the 1 Hz GPU log and apply the rig's rule for timed cells: a cell is not banked when software
thermal slowdown shows on more than 5% of its samples, the card was at 86 C or more at its start, or the AC adapter
dropped during it. Prints one line per cell batch with the verdict.
usage: throttle_join.py PROBE.jsonl SAMPLES.csv"""
import csv, json, sys, collections
rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
S = []
for r in csv.DictReader(open(sys.argv[2])):
    try:
        S.append((float(r["epoch"]), float(r["temp_c"]), float(r["power_w"]), float(r["clock_mhz"]), r["sw_thermal"], r["hw_thermal"], r["ac_online"]))
    except (ValueError, KeyError, TypeError):
        pass
groups = collections.OrderedDict()
for r in rows:
    if "t0" not in r:
        continue
    key = (r["part"], r.get("cell", f"s{r.get('sessions')}"), r.get("conc", r.get("turn")), r["rep"])
    g = groups.setdefault(key, [r["t0"], r["t1"]]); g[0] = min(g[0], r["t0"]); g[1] = max(g[1], r["t1"])
bad = 0
for key, (t0, t1) in groups.items():
    w = [s for s in S if t0 <= s[0] <= t1] or [s for s in S if abs(s[0] - t0) < 2]
    if not w:
        print(f"{key}: no samples"); continue
    sw = sum(1 for s in w if s[4] == "Active") / len(w); hw = any(s[5] == "Active" for s in w); ac = any(s[6] != "1" for s in w)
    verdict = "OK" if sw <= 0.05 and w[0][1] < 86 and not ac and not hw else "RETAKE"
    bad += verdict != "OK"
    print(f"{verdict:6s} {key}: n={len(w)} start={w[0][1]:.0f}C max={max(s[1] for s in w):.0f}C sw_thermal={100*sw:.0f}% "
          f"power={sum(s[2] for s in w)/len(w):.0f}W clock={sum(s[3] for s in w)/len(w):.0f}MHz" + (" AC-DROP" if ac else "") + (" HW-THERMAL" if hw else ""))
print(f"THROTTLE_SUMMARY cells={len(groups)} retake={bad}")
