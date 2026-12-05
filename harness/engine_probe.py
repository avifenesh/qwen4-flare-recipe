#!/usr/bin/env python3
"""Engine-agnostic speed probe over an OpenAI-compatible /v1/chat/completions endpoint.

Same client for every engine. Sampled decoding with the model card's settings (temperature 1.0, top_p 0.95,
top_k 20, min_p 0), a seed per repetition. Prompt sizes are given in tokens; one calibration request measures this
engine's characters per token on the corpus, and the engine's own usage.prompt_tokens is recorded.

Two parts:
  cold    for each cell and each concurrency level, that many sessions start together, each with a unique first
          line so nothing is reused: TTFT is a cold prefill. Reports per-request TTFT and decode rate
          ((completion_tokens - 1) / (end - first token)) and the aggregate rate (all completion tokens / wall time).
  turns   N sessions in parallel, each a conversation of several turns over its own document: turn 1 is cold, later
          turns append the reply and a new question, so their TTFT shows per-session prefix reuse while the other
          sessions interleave.

usage: engine_probe.py --base URL --model NAME --label L --corpus FILE --out FILE.jsonl
         [--cells "short:600:1,2,4;32k:30000:1,2,4;120k:120000:1"] [--reps 3] [--max-tokens 384]
         [--turns "4:8000:3"]  (sessions:doc tokens:turns; empty string skips)  [--extra JSON]
"""
import argparse, json, statistics, threading, time, urllib.request, urllib.error, uuid

SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0}
QUESTIONS = ["Describe the main responsibilities of this code and name three functions that matter most, with one sentence each.",
             "Which part of this code is most likely to hide a bug, and why? Answer in a short paragraph.",
             "Suggest one refactoring for this code and say what it would improve.",
             "Which data structures does this code rely on most? List them briefly."]

def stream(base, body, timeout):
    req = urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    start = time.perf_counter(); t0 = time.time(); first = None; usage = {}; finish = None; parts = []
    try:
        resp = urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"HTTP {e.code}: {e.read(600).decode(errors='replace')}") from e
    with resp:
        for line in resp:
            if not line.startswith(b"data:"):
                continue
            payload = line.partition(b":")[2].strip()
            if payload == b"[DONE]":
                break
            pkt = json.loads(payload)
            if pkt.get("usage"):
                usage = pkt["usage"]
            for ch in pkt.get("choices", []):
                d = ch.get("delta") or {}
                if d.get("content") or d.get("reasoning_content") or d.get("reasoning"):
                    if first is None:
                        first = time.perf_counter()
                    if d.get("content"):
                        parts.append(d["content"])
                finish = ch.get("finish_reason") or finish
    end = time.perf_counter()
    if first is None:
        raise RuntimeError(f"no visible token (usage={usage}, finish={finish})")
    return dict(start=start, first=first, end=end, t0=t0, t1=time.time(), usage=usage, finish=finish, text="".join(parts))

def row_of(r):
    u = r["usage"]; pt = u.get("prompt_tokens"); ct = u.get("completion_tokens"); ttft = r["first"] - r["start"]; dec = r["end"] - r["first"]
    cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens")
    return dict(prompt_tokens=pt, completion_tokens=ct, cached_tokens=cached, ttft_s=round(ttft, 3),
                prefill_tps=round(pt / ttft, 1) if pt else None,
                decode_tps=round((ct - 1) / dec, 2) if ct and ct > 1 and dec > 0 else None, total_s=round(r["end"] - r["start"], 3), finish=r["finish"],
                t0=round(r["t0"], 1), t1=round(r["t1"], 1))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True); ap.add_argument("--model", required=True); ap.add_argument("--label", required=True)
    ap.add_argument("--corpus", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--cells", default="short:600:1,2,4;32k:30000:1,2,4;120k:120000:1")
    ap.add_argument("--turns", default="4:8000:3")
    ap.add_argument("--reps", type=int, default=3); ap.add_argument("--max-tokens", type=int, default=384)
    ap.add_argument("--timeout", type=int, default=1800); ap.add_argument("--extra", default="{}")
    a = ap.parse_args()
    text = open(a.corpus, encoding="utf-8", errors="replace").read()
    extra = json.loads(a.extra)
    def emit(row):
        with open(a.out, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)
    def body(messages, seed):
        return {"model": a.model, "messages": messages, "stream": True, "stream_options": {"include_usage": True},
                "max_tokens": a.max_tokens, "seed": seed, **SAMPLING, **extra}
    def doc(chars, offset):
        offset = offset % max(1, len(text) - chars)
        return text[offset:offset + chars]
    cal_chars = 60000
    cal = json.load(urllib.request.urlopen(urllib.request.Request(a.base + "/v1/chat/completions", json.dumps(
        {"model": a.model, "messages": [{"role": "user", "content": text[:cal_chars]}], "max_tokens": 1, **extra}).encode(),
        {"Content-Type": "application/json"}), timeout=a.timeout))
    cpt = cal_chars / cal["usage"]["prompt_tokens"]
    print(f"CALIBRATION {a.label}: {cpt:.3f} chars/token", flush=True)

    def batch(jobs):  # jobs: list of (messages, seed); all start together
        gate = threading.Event(); res = [None] * len(jobs)
        def run(i, messages, seed):
            gate.wait()
            try:
                res[i] = stream(a.base, body(messages, seed), a.timeout)
            except Exception as e:
                res[i] = e
        th = [threading.Thread(target=run, args=(i, m, s)) for i, (m, s) in enumerate(jobs)]
        for t in th: t.start()
        gate.set()
        for t in th: t.join()
        return res

    summary = []
    for cell in [c for c in a.cells.split(";") if c]:
        name, toks, concs = cell.split(":"); chars = int(int(toks) * cpt)
        for conc in [int(x) for x in concs.split(",")]:
            aggs, ttfts, decs = [], [], []
            for rep in range(a.reps):
                jobs = []
                for s in range(conc):
                    user = (f"Session {uuid.uuid4().hex}.\n\nBelow is source code from a C++ project.\n\n" + doc(chars, s * chars) + "\n\n" + QUESTIONS[0])
                    jobs.append(([{"role": "user", "content": user}], 1000 + rep * 10 + s))
                res = batch(jobs)
                ok = [r for r in res if not isinstance(r, Exception)]
                for s, r in enumerate(res):
                    base_row = dict(label=a.label, part="cold", cell=name, conc=conc, rep=rep, session=s)
                    emit({**base_row, "error": str(r)[:500]} if isinstance(r, Exception) else {**base_row, **row_of(r)})
                if len(ok) == conc:
                    wall = max(r["end"] for r in ok) - min(r["start"] for r in ok)
                    aggs.append(sum(r["usage"].get("completion_tokens", 0) for r in ok) / wall)
                    ttfts += [r["first"] - r["start"] for r in ok]
                    decs += [row_of(r)["decode_tps"] for r in ok if row_of(r)["decode_tps"]]
            if aggs:
                line = (f"MEDIAN {a.label} cold {name} c{conc}: reps={len(aggs)}/{a.reps} ttft={statistics.median(ttfts):.2f}s "
                        f"decode/req={statistics.median(decs) if decs else float('nan'):.1f} tok/s aggregate={statistics.median(aggs):.1f} tok/s")
            else:
                line = f"MEDIAN {a.label} cold {name} c{conc}: all {a.reps} repetitions failed"
            summary.append(line); print(line, flush=True)

    if a.turns:
        n_sess, doc_toks, n_turns = [int(x) for x in a.turns.split(":")]
        chars = int(doc_toks * cpt)
        for rep in range(a.reps):
            convs = [[{"role": "user", "content": f"Session {uuid.uuid4().hex}.\n\nBelow is source code from a C++ project.\n\n" + doc(chars, (7 + s) * chars) + "\n\n" + QUESTIONS[0]}] for s in range(n_sess)]
            for turn in range(n_turns):
                res = batch([(convs[s], 2000 + rep * 100 + turn * 10 + s) for s in range(n_sess)])
                for s, r in enumerate(res):
                    base_row = dict(label=a.label, part="turns", sessions=n_sess, rep=rep, turn=turn, session=s)
                    if isinstance(r, Exception):
                        emit({**base_row, "error": str(r)[:500]}); continue
                    emit({**base_row, **row_of(r)})
                    convs[s] = convs[s] + [{"role": "assistant", "content": r["text"] or "(no visible answer)"},
                                           {"role": "user", "content": QUESTIONS[(turn + 1) % len(QUESTIONS)]}]
        rows = [json.loads(l) for l in open(a.out) if l.strip()]
        for turn in range(n_turns):
            tr = [r for r in rows if r.get("part") == "turns" and r.get("label") == a.label and r.get("turn") == turn and "error" not in r]
            if tr:
                line = (f"MEDIAN {a.label} turns s{n_sess} turn{turn}: n={len(tr)} prompt={statistics.median(r['prompt_tokens'] for r in tr):.0f} "
                        f"ttft={statistics.median(r['ttft_s'] for r in tr):.2f}s decode/req={statistics.median([r['decode_tps'] for r in tr if r['decode_tps']] or [float('nan')]):.1f} tok/s")
                summary.append(line); print(line, flush=True)
    print("\n".join(["SUMMARY"] + summary), flush=True)

if __name__ == "__main__":
    main()
