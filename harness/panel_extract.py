#!/usr/bin/env python3
"""Cut a fidelity panel out of llama-perplexity's BF16 reference files (--kl-divergence-base).

File layout (tools/perplexity/perplexity.cpp): "_logits_", n_ctx i32, n_vocab i32, n_chunk i32, tokens i32[n_chunk*n_ctx],
then per chunk (n_ctx - 1 - n_ctx/2) rows of nv = 2*((n_vocab+1)/2)+4 uint16: two float32 (scale, min_log_prob) and
n_vocab codes q, with log p = scale*q + min_log_prob (code 0 = clipped, stored here as -inf). Row i of a chunk is the next-token distribution after the chunk's
first n_ctx/2 + i + 1 tokens.

Writes an .npz with, per panel position: the prefix token ids, the reference log-probabilities (float32, full
vocabulary) and the reference next token. usage: panel_extract.py OUT.npz NAME=FILE.kld [NAME=FILE.kld ...] [--rows A:B:C]
"""
import sys, struct, numpy as np
ROWS = [127, 383, 639, 895, 1151, 1407, 1663, 1919]   # 8 positions per chunk, fixed before any engine was scored
if "--rows" in sys.argv:   # --rows START:STOP:STEP, e.g. 63:2047:64 (31 per chunk, a superset of the default rows)
    k = sys.argv.index("--rows"); ROWS = list(range(*[int(x) for x in sys.argv[k + 1].split(":")])); del sys.argv[k:k + 2]
out = sys.argv[1]
prefixes, refs, meta = [], [], []
for spec in sys.argv[2:]:
    name, path = spec.split("=", 1)
    with open(path, "rb") as f:
        assert f.read(8) == b"_logits_"
        n_ctx, n_vocab, n_chunk = struct.unpack("<iii", f.read(12))
        tokens = np.frombuffer(f.read(4 * n_chunk * n_ctx), dtype="<i4").reshape(n_chunk, n_ctx)
        base = f.tell(); first = n_ctx // 2; nrow = n_ctx - 1 - first; nv = 2 * ((n_vocab + 1) // 2) + 4
        for c in range(n_chunk):
            for i in ROWS:
                f.seek(base + (c * nrow + i) * nv * 2)
                row = np.frombuffer(f.read(nv * 2), dtype="<u2")
                scale, min_lp = struct.unpack("<ff", row[:4].tobytes())
                q = row[4:4 + n_vocab]
                lp = (scale * q.astype(np.float32) + np.float32(min_lp)).astype(np.float32)
                # code 0 is the clipping floor (logit more than 16 below the maximum): llama.cpp drops those terms
                # from its KL sum, so mark them as absent instead of counting the floor value as probability
                lp[q == 0] = -np.inf
                s = float(np.exp(lp[q > 0].astype(np.float64)).sum())
                assert 0.97 < s < 1.001, (name, c, i, s)
                prefixes.append(tokens[c, : first + i + 1].copy()); refs.append(lp)
                meta.append((name, c, i, int(tokens[c, first + i + 1]), int(lp.argmax())))
    print(name, "chunks", n_chunk, "n_ctx", n_ctx, "n_vocab", n_vocab, "positions so far", len(refs))
top1 = sum(1 for m in meta if m[3] == m[4]) / len(meta)
print(f"panel positions {len(refs)}; reference top-1 equals the actual next token on {100*top1:.1f}% of them")
np.savez(out, ref=np.stack(refs), prefix=np.array(prefixes, dtype=object), meta=np.array(meta, dtype=object), allow_pickle=True)
