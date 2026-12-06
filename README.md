# Qwen4-35B-A3B on a 24 GB laptop GPU with Flare

Qwen4-35B-A3B served on one RTX 5090 Laptop GPU (24 GB) with 60 GB of system memory: 4 sessions, a KV cache of 147,456 to 167,936 tokens, our own NVFP4 quantization of the routed experts. The engine is NVIDIA's Flare ([hyperflare-inference](https://github.com/NVIDIA/hyperflare-inference) with [hyperflare-recipes](https://github.com/local-inference-lab/hyperflare-recipes)) and its tiered MoE offload: part of the experts live on the GPU, the rest in pinned host memory and on disk.

Everything here was measured on that one laptop.

## Checkpoints

The same 4-bit expert weights, in the layout each engine reads ([collection](https://huggingface.co/collections/Avifenesh/qwen4-35b-a3b-nvfp4-6b142256df931a58263fdd8a)):

| You run | Repo | |
|---|---|---|
| Flare | [Avifenesh/Qwen4-35B-A3B-NVFP4-Flare](https://huggingface.co/Avifenesh/Qwen4-35B-A3B-NVFP4-Flare) | `quality` here: BF16 dense, closest to the original, use it for code |
| Flare, fastest | [Avifenesh/Qwen4-35B-A3B-NVFP4-MXFP8-Flare](https://huggingface.co/Avifenesh/Qwen4-35B-A3B-NVFP4-MXFP8-Flare) | `speed` here: MXFP8 dense |
| SGLang or vLLM | [Avifenesh/Qwen4-35B-A3B-NVFP4](https://huggingface.co/Avifenesh/Qwen4-35B-A3B-NVFP4) | BF16 dense |
| SGLang on 24 GB, fastest | [Avifenesh/Qwen4-35B-A3B-NVFP4-MXFP8-SGLang](https://huggingface.co/Avifenesh/Qwen4-35B-A3B-NVFP4-MXFP8-SGLang) | MXFP8 dense |
| llama.cpp | [Avifenesh/Qwen4-35B-A3B-NVFP4-MTP-GGUF](https://huggingface.co/Avifenesh/Qwen4-35B-A3B-NVFP4-MTP-GGUF) | GGUF model, n-gram table, MTP draft heads |

## Why it is quantized this way

Short version; the model cards have the long one.

- **Experts get 4 bits.** 256 experts per layer, 8 used per token: most of the weights (60 GiB in BF16), each touching few tokens. As NVFP4 they are 16.9 GiB and Blackwell GPUs multiply them natively.
- **What every token passes through stays 16-bit.** Attention, the state layers, the shared experts and the head are 2.7 GiB in BF16. Storing them at 8 bits saves 1.3 GiB and doubles the divergence on code.
- **Activations stay 16-bit.** 4-bit activations (W4A4) are faster on long prompts and were the largest single loss on prose.
- **The n-gram table is compressed.** It is looked up, not multiplied: NVFP4 for Flare (10.7 GiB), FP8 for SGLang and vLLM, with no measured loss.
- **The 4 bits are chosen carefully.** A block-scale search, an importance matrix from text and code, and one exact power-of-two scale per expert.

This repository holds:

- [`build.sh`](build.sh), [`export.sh`](export.sh), [`serve.sh`](serve.sh): build the engine at pinned revisions, export a core, serve it. [`env.sh`](env.sh) has the pins and paths.
- [`quant/`](quant/): how the checkpoints were made from the BF16 model.
- [`harness/`](harness/) and [`bench.sh`](bench.sh): the speed probe and the fidelity panel behind every number below.
- [CHANGES.md](CHANGES.md): what differs from upstream, why, and what each change measured.
- [NEGATIVE.md](NEGATIVE.md): what we measured and did not keep, with the numbers.

## Base

| | |
|---|---|
| Hardware | RTX 5090 Laptop GPU (GB203, 24 GB), 60 GB system memory, NVMe. Balanced power profile, about 94 W on the GPU. |
| Engine | hyperflare-inference `6de4d169` (main on 2026-12-05), FlashInfer `3c5c7b14` (the revision that engine pins) |
| Recipes | hyperflare-recipes `31b3156c` (main on 2026-12-05), unmodified. Both variants run on upstream as it is. |
| Model | [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B): 40 layers, 256 routed experts per layer (8 active), a 20.5B-value n-gram embedding table, an MTP head |
| Weights | routed experts NVFP4 (ours, see quant/), 16-bit expert activations, n-gram table NVFP4, MTP head as the drafter (5 draft tokens). Published: table above. |
| Serving | tiered MoE offload with the direct predictor, 2,048-token prefill chunks (4,096 is an opt-in, see below), 4 sessions, 17 GiB pinned host pool |

## Two variants

Same experts, same activations. They differ in the dense projections (attention, Gated DeltaNet, shared experts) and the vision tower.

| | `quality` | `speed` |
|---|---|---|
| Dense projections | BF16 | MXFP8 |
| Experts on the GPU | 12 GiB | 14 GiB |
| KV tokens | 167,936 | 147,456 |
| GPU memory loaded | 23.7 GiB | 23.7 GiB |
| KL to BF16, prose / code | 0.049 / 0.042 | 0.059 / 0.082 |
| Top-1 agreement, prose / code | 92.1% / 96.6% | 91.2% / 95.8% |
| Kernel search at export | off | on |
| Decode, 1 session | 94 tok/s | 126 tok/s |
| Decode, 4 sessions, aggregate | 175 tok/s | 209 tok/s |

Use `quality` for code. MXFP8 dense projections cost little on prose and about twice the divergence on code.

## Results

### Speed

Sampled decoding with the model card's settings, 384 new tokens, 3 repetitions per cell (median), cells with a thermal or adapter event retaken. "Cold" means nothing of the prompt is cached. One server start per column, except `speed`: medians of three starts of the export with the kernel search it now runs (below).

| | `quality` | `speed` | Flare upstream (W4A4) | SGLang | llama.cpp |
|---|---|---|---|---|---|
| Short prompt, 1 session, tok/s | 94 | 126 | 117 | 83 | 99-102 |
| Short prompt, 4 sessions, aggregate tok/s | 175 | 209 | 224 | 182 | 196-204 |
| 30k prompt, 1 session: cold TTFT / decode | 9.8 s / 98 | 8.1 s / 128 | 6.7 s / 117 | 9.1 s / 92 | 10.2-13.9 s / 75-92 |
| 30k prompt, 4 sessions: cold TTFT / aggregate | 39.1 s / 31 | 33.2 s / 39 | 27.3 s / 45 | 23.6 s / 35 | - |
| 120k prompt: cold TTFT / decode | 40.9 s / 97 | 34.1 s / 123 | 28.4 s / 115 | 37.2 s / 93 | 44-63 s / 41-64 |
| Later turn of a conversation, TTFT | 0.64 / 0.52 s | 0.63 / 0.52 s | 0.57 / 0.45 s | 0.33 / 0.26 s | 0.8-1.4 s |

"Flare upstream" is the same build serving the W4A4 checkpoint, which was all that tiered offload accepted when these columns were measured. SGLang ran the same experts as W4A16 with MXFP8 dense, 176 of 256 experts per layer on the GPU, and one unmerged upstream fix (NEGATIVE.md). llama.cpp ran the GGUF the experts come from, everything on the GPU. vLLM did not fit at 128k.

### Distance from the BF16 model

KL(BF16 || served) of the next-token distribution at 1,116 fixed positions (744 from wikitext-2 test, 372 from C++ source), after 2,112 to 4,095 tokens of context. Six server starts per row, mean and standard error over starts. Flare returns the top 1,024 tokens, so its KL is a lower bound (the rest is one tail bucket).

| Flare configuration | prose KL | code KL | prose top-1 |
|---|---|---|---|
| W4A4 experts, MXFP8 dense (upstream) | 0.0835 +- 0.0020 | 0.0917 +- 0.0080 | 89.2% |
| W4A16 experts, MXFP8 dense (`speed`) | 0.0587 +- 0.0009 | 0.0818 +- 0.0047 | 91.2% |
| W4A4 experts, BF16 dense | 0.0759 +- 0.0007 | 0.0598 +- 0.0022 | 89.3% |
| W4A16 experts, BF16 dense (`quality`) | 0.0494 +- 0.0009 | 0.0421 +- 0.0020 | 92.1% |

Against SGLang with the same formats, on the 192 prose positions both engines scored: `speed` minus SGLang = -0.005 +- 0.004, `quality` minus SGLang = -0.001 +- 0.003. The engines agree once the formats agree.

The tables above were measured at earlier pins (engine `9ae01a6d`, FlashInfer `6aff33c4`, a fork branch with two recipes changes). Upstream has since merged both changes in its own form (CHANGES.md), and unmodified upstream gives the same figures (next table).

### Check of this recipe

At the current pins, which are unmodified upstream, the engine was built, both cores exported without kernel search and both variants measured from the scripts in this repository, one server start each (`bench.sh` with the 1,116-position panel and the full probe):

| | `quality` | `speed` |
|---|---|---|
| Prose KL / top-1 | 0.0520 / 92.1% | 0.0586 / 91.8% |
| Code KL / top-1 | 0.0409 / 97.3% | 0.0708 / 95.2% |
| Short prompt, 1 session / 4 sessions aggregate | 94 / 176 tok/s | 119 / 206 tok/s |
| 30k prompt, cold TTFT / decode | 9.9 s / 94 | 8.1 s / 123 |
| 30k prompt, 4 sessions, cold TTFT | 41.5 s | 33.7 s |
| 120k prompt, cold TTFT / decode | 42.6 s / 92 | 34.3 s / 116 |
| Later turn TTFT | 0.63 / 0.52 s | 0.60 / 0.48 s |
| Export time (warm kernel cache) | 17 min | 17 min |

One of the three repetitions of the `speed` 30k four-session cell ran during an adapter dip; the value is the median of the three.

Earlier checks, one start each: on upstream `0c1b258` plus our BF16-dense commit, 0.0476 / 0.0395 and 93 / 177 tok/s for `quality`, 0.0578 / 0.0852 and 118 / 208 tok/s for `speed`; at the first pins, 0.0446 / 0.0360 and 93 / 176 tok/s, 0.0572 / 0.1034 and 121 / 206 tok/s.

Code KL has a heavy tail (median 0.0002 to 0.0004), so a single start moves more there than on prose.

One start is not a measurement here. The model amplifies tiny numeric differences: the same uncached prompt gives different log-probabilities within one server, and means over 288 positions move by about 0.01 between starts. Compare configurations with several starts and paired positions.

### Prefill chunk size: 4,096 as an opt-in

`PREFILL_CHUNK=4096 ./export.sh quality` exports with 4,096-token prefill chunks. Against 2,048 on the same binary, three alternating server starts per setting (medians) and six starts for fidelity:

| `quality` | 2,048 | 4,096 |
|---|---|---|
| 30k prompt, 4 sessions: cold TTFT, median session | 39.6 s | 27.9 s |
| 30k prompt, 4 sessions: cold TTFT, slowest session | 43.0 s | 42.7 s |
| 30k prompt, 1 session, cold TTFT | 9.9 s | 8.8 s |
| 120k prompt, cold TTFT | 41.0 s | 36.7 s |
| Later turn TTFT | 0.71 / 0.55 s | 0.70 / 0.56 s |
| Short prompt, 1 session / 4 sessions aggregate | 94.5 / 174 tok/s | 91.6 / 171 tok/s |
| KV tokens | 167,936 | 131,072 |
| Prose KL / code KL (six starts) | 0.0494 / 0.0421 | 0.0473 / 0.0404 |

The paired difference in KL per position is -0.002 +- 0.002 on prose and -0.002 +- 0.003 on code: no change.

It is not the default for one reason. With the smaller KV pool, the engine at this pin can leave a long prompt waiting forever when it follows sessions whose cached prefixes hold the pool (we saw a 120k prompt wait more than 600 s on an idle server). The fix is open as [hyperflare-inference#757](https://github.com/NVIDIA/hyperflare-inference/pull/757); the 4,096 column was measured on a binary that includes it. Use 4,096 without that fix only if no prompt comes near the pool size.

### Follow-up turns: checkpoint work as an opt-in

`./serve.sh quality --scheduler-checkpoint-extra-work-fraction 0` tells the scheduler to spend nothing on optional prefix checkpoints. On the stock engine and one core, three alternating server starts per setting (medians) and six starts per setting for fidelity:

| `quality` | Default | Fraction 0 |
|---|---|---|
| Second turn TTFT, 4 sessions | 0.63 s | 0.35 s |
| Third turn TTFT, 4 sessions | 0.49 s | 0.27 s |
| First turn with a shared prefix, 4 sessions | 11.2 s | 10.2 s |
| 30k prompt, 4 sessions: cold TTFT, median / slowest | 39.3 / 42.0 s | 39.1 / 41.2 s |
| 120k prompt, cold TTFT | 40.7 s | 40.7 s |
| Short prompt, 1 session | 93.9 tok/s | 93.3 tok/s |
| Short prompt, 4 sessions aggregate | 173.7 tok/s | 167.8 tok/s |
| Prose KL / code KL (six starts) | 0.0483 / 0.0406 | 0.0483 / 0.0400 |

The paired difference in KL per position is 0.000 +- 0.001 on prose and -0.001 +- 0.002 on code: no change. Earlier prompts were still restored from the cache in every follow-up.

It is a trade, so it is not the default: follow-up turns answer sooner, and four short sessions at once lose about 3% of their throughput (lower in all three pairs). The follow-up probe replays the visible answer of the previous turn, not hidden reasoning. Use it for chat-like work with few sessions.

### Kernel search at export: on for `speed`, opt-in for `quality`

With `--autotune-effort default` the export times candidate kernels on your GPU instead of taking the first valid one. `export.sh speed` does it. `AUTOTUNE=default ./export.sh quality` turns it on for `quality`, and `AUTOTUNE=off ./export.sh speed` turns it off. Against exports without the search, on the same binary and checkpoints, three alternating server starts per setting (medians):

| | `quality` | `quality`, searched | `speed`, no search | `speed` |
|---|---|---|---|---|
| Short prompt, 1 session, tok/s | 95.2 | 98.6 | 120.4 | 125.9 |
| Short prompt, 2 sessions, aggregate tok/s | 119.0 | 138.5 | 150.1 | 160.1 |
| Short prompt, 4 sessions, aggregate tok/s | 180.5 | 183.1 | 211.0 | 209.3 |
| 30k prompt, 1 session: cold TTFT / decode | 9.75 s / 98.6 | 10.02 s / 102.5 | 8.13 s / 120.8 | 8.12 s / 127.9 |
| 30k prompt, 4 sessions: cold TTFT, median / slowest | 39.1 / 42.2 s | 40.3 / 43.0 s | 33.2 / 35.4 s | 33.2 / 34.9 s |
| 120k prompt: cold TTFT / decode | 40.8 s / 92.8 | 41.6 s / 99.2 | 34.0 s / 117.2 | 34.1 s / 123.2 |
| Later turn TTFT, 4 sessions | 0.73 / 0.49 s | 0.69 / 0.50 s | 0.65 / 0.46 s | 0.63 / 0.52 s |
| Prose KL / code KL | 0.0481 / 0.0422 | 0.0492 / 0.0426 | 0.0596 / 0.0745 | 0.0593 / 0.0636 |
| Export time | 17 min | 47 min | 17 min | 45 min |

The paired difference in KL per position is +0.001 +- 0.001 on prose and 0.000 +- 0.003 on code for `quality` (three starts per setting; an earlier series of six starts on another pair of exports gave -0.001 +- 0.001 and 0.000 +- 0.002), and 0.000 +- 0.002 on prose and -0.011 +- 0.007 on code for `speed` (six starts per setting): no change.

The search buys decode speed with one or two sessions (higher in all three pairs of each of those rows, on both variants) and nothing with four. On `quality` it costs long prompts: the first token of the 120k prompt and of the one-session 30k prompt came later in all three pairs, as in the earlier series. On `speed` long prompts did not move; the third turn of a four-session conversation came 0.01 to 0.06 s later in the three pairs. So `speed` searches by default and `quality` does not. What the search picks depends on the GPU, so measure on yours.

## Reproduce

Needs git, uv, a Rust toolchain, the CUDA toolkit, about 60 GB of disk for the engine state and 35 GB per checkpoint.

```bash
# 1. Engine. QWEN4_FLARE_HOME is where everything lives (default ~/.local/share/qwen4-flare); set it in local.env.
./build.sh
# 2. Checkpoints, into the directory names export.sh expects (or make them yourself: quant/README.md)
hf download Avifenesh/Qwen4-35B-A3B-NVFP4-Flare --local-dir ~/.local/share/qwen4-flare/qwen4-35b-a3b-nvfp4-w4a16-bf16dense
hf download Avifenesh/Qwen4-35B-A3B-NVFP4-MXFP8-Flare --local-dir ~/.local/share/qwen4-flare/qwen4-35b-a3b-nvfp4-w4a16
# 3. Export, once: quality about 20 minutes, speed about 45 with its kernel search (PREFILL_CHUNK=4096 is the opt-in described above)
./export.sh quality
./export.sh speed
# 4. Serve on 127.0.0.1:30000, OpenAI and Anthropic APIs, model name qwen4
./serve.sh quality
# 5. Measure
./bench.sh quality my-label
```

The export signs the core with a development key that it creates next to `config.toml`; `serve.sh` approves exactly that key.

## Limits

- Nothing here needs a fork. Four changes found on the way are open upstream and are not required at the defaults: [hyperflare-inference#757](https://github.com/NVIDIA/hyperflare-inference/pull/757) (a long prompt can wait forever behind cached prefixes; matters for `PREFILL_CHUNK=4096`), [flashinfer#172](https://github.com/local-inference-lab/flashinfer/pull/172) (a prefill kernel tiling), [hyperflare-recipes#190](https://github.com/local-inference-lab/hyperflare-recipes/pull/190) (asks for the next expert tile earlier during prefill: first token on four 30k prompts 38.4 to 35.7 s, on a 120k prompt 40.0 to 37.3 s, fidelity unchanged) and [hyperflare-recipes#191](https://github.com/local-inference-lab/hyperflare-recipes/pull/191) (the extents reuse described in the next point).
- Flare reuses packed expert weights across exports when the layer shapes match, without comparing the bytes. A re-quantized checkpoint exported into the same extents directory would be served with the earlier experts. `export.sh` avoids this by naming the extents directory after a hash of the checkpoint's expert tensors (`extents_key.py`). If you call `ignition export` yourself, give each expert set an empty `--offload-extents-dir`. The upstream fix is #191.
- DFlash2 drafting is not used. The MTP head drafts.
- Numbers are from one laptop at one power profile. The adapter on this machine dips under load; cells measured during a dip were retaken.
- The speed columns for `quality` and `speed` come from one server start each.
