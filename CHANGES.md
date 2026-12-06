# Changes

What differs from upstream Flare and from the published Qwen4 NVFP4 checkpoint, why, and what it measured. Fidelity numbers are KL to the BF16 model on the 1,116-position panel, six server starts per configuration, against a control on the same build (README). Speed numbers are from the probe in `harness/`.

## 1. Our NVFP4 experts

**What.** The routed experts are quantized by llama.cpp's NVFP4 quantizer ([ggml-org/llama.cpp#25153](https://github.com/ggml-org/llama.cpp/pull/25153)) with three things on: its block-scale search (`NVFP4_SCALE_SEARCH=12`), an importance matrix from 400 chunks of calibration text, and one power-of-two weight scale per expert chosen so every 16-value block scale lands in E4M3's normal range. Every other weight comes from the BF16 model. `quant/modelopt/write_modelopt.py` then lays the expert codes and block scales out in ModelOpt's format bit for bit.

**Why.** We wanted to control the quantization and to serve the same expert weights in every engine, so that engine comparisons compare engines.

**Measured.** In Flare with W4A4 experts, ours against the published (RadixArk) experts: no difference we could resolve (+0.023 +- 0.012 prose KL on one pair of starts, reversed on the next pair). The gain of this work is not the experts; it is the activations and the dense projections below.

**Files.** `quant/`.

## 2. 16-bit expert activations under tiered offload

**What.** Flare's tiered MoE offload accepted only W4A4 experts: 4-bit weights and 4-bit activations with calibrated activation scales. The recipes branch lets the tiered packer take FlashInfer's packed W4A16 layout, so the experts keep 4-bit weights and run with BF16 activations in prefill and decode.

**Why.** 4-bit activations were the largest part of Flare's distance from BF16 on this model.

**Measured.** Prose KL 0.0835 to 0.0587 (-0.0248 +- 0.0022). Code KL 0.0917 to 0.0818 (-0.0099 +- 0.0093, not resolved). Decode at 1 session 117 to 120 tok/s. Prefill is about 20% slower: cold 120k prompt 28.4 to 34.2 s. 4 sessions aggregate 224 to 203 tok/s.

**Files.** Commit [`ef646e51`](https://github.com/avifenesh/hyperflare-recipes/commit/ef646e51c36e73b63fa857eac84dcb53fa439fcd) on the recipes fork (branch `qwen4-tiered-w4a16`). Designed and implemented by GPT-6.2 Astra (OpenAI Codex), following the project's authorship rule for GPU execution code.

**Upstream.** No longer needed. [hyperflare-recipes#169](https://github.com/local-inference-lab/hyperflare-recipes/pull/169) by the project lead, merged 2026-12-05, makes the tiered packer accept the W4A16 representation, and this recipe uses upstream's path. One difference matters: our commit addressed W4A16 extents by content; upstream reuses the extents directory when the layer shapes match (see change 6).

## 3. BF16 dense projections

**What.** The Qwen recipe rejected a checkpoint whose dense projections are left out of the quantization map, which is how ModelOpt writes an unquantized matrix. The branch accepts an undeclared dense projection when the checkpoint holds a full-width BF16 weight for it, and rejects leftover scale tensors and mixed storage inside a fused projection group. The loader and the projection kernels already handled BF16.

**Why.** MXFP8 dense projections cost little on prose and a lot on code.

**Measured.** With W4A4 experts: prose KL 0.0835 to 0.0759 (-0.0076 +- 0.0021), code KL 0.0917 to 0.0598 (-0.0319 +- 0.0083). Together with change 2: prose 0.0494, code 0.0421 (-0.0341 +- 0.0022 and -0.0497 +- 0.0082 against the control); the two effects add. BF16 dense takes 1.8 GiB more, which comes out of the experts kept on the GPU (14 to 12 GiB), and decode is about 20% slower: 94 against 117 tok/s at 1 session.

**Files.** Commit [`2ace70de`](https://github.com/avifenesh/hyperflare-recipes/commit/2ace70dece6f5e6dfc9673fc10eb2a6a05fa4c98) on the recipes fork (same author as change 2). Not used any more.

**Upstream.** No longer needed. [hyperflare-recipes#167](https://github.com/local-inference-lab/hyperflare-recipes/pull/167), merged 2026-12-05, accepts undeclared BF16 dense projections for Qwen4, and the loader already rejects mixed storage inside a fused group. Our [#176](https://github.com/local-inference-lab/hyperflare-recipes/pull/176) is closed as superseded. Unmodified upstream at `31b3156c` exports and serves `quality`: prose KL 0.0520, code KL 0.0409, 94 tok/s at 1 session, 176 aggregate at 4 (one start).

## 4. FlashInfer revision

**What.** Qwen4 needs a FlashInfer whose Gated DeltaNet kernels take its 2:1 value-to-key head ratio (16 key heads, 32 value heads); `6aff33c4` was the first. The first measurements here used engine `9ae01a6d` built against that revision.

**Upstream.** Our pin change (NVIDIA/hyperflare-inference#731) was superseded: the engine's main branch pins FlashInfer `3c5c7b14`, which includes it, and this recipe now uses the engine's own pin.

## 5. Prefill chunk size 4,096 (opt-in) and the admission fix it needs

**What.** `PREFILL_CHUNK=4096` on `export.sh`. No code change in the recipes; the engine needs [hyperflare-inference#757](https://github.com/NVIDIA/hyperflare-inference/pull/757) to be safe with it. That change retries admission without a cached prefix when the prefix pins more KV storage than it saves and nothing else can free storage. Designed and implemented by GPT-6.2 Astra (OpenAI Codex); we checked that its regression test fails on engine main and passes with the change, and that the engine's release suite passes (2,046 tests).

**Why.** With 2,048-token chunks four sessions with 30k prompts each take about 40 s to the first token. Larger chunks need fewer expert transfers: host-to-device traffic for that cell drops from 265 to 154 GiB.

**Measured.** README, "Prefill chunk size". 30k prompt at 4 sessions, median session: 39.6 to 27.9 s. 120k prompt: 41.0 to 36.7 s. KV tokens 167,936 to 131,072. Fidelity unchanged over six starts.

## 6. Extents directory per expert set

**What.** `export.sh` names the extents directory after a hash of the checkpoint's routed-expert tensors (`extents_key.py`).

**Why.** Upstream reuses packed experts in the extents directory when the layer count and slab sizes match and does not compare the bytes. A re-quantized checkpoint exported into the same directory is served with the earlier experts, with no error. A two-layer test reproduces it on upstream main.

**Upstream.** [hyperflare-recipes#191](https://github.com/local-inference-lab/hyperflare-recipes/pull/191) (GPT-6.2 Astra): packed layers are named by their SHA-256 and a repeat export reuses them only after checking the checkpoint's routed-expert bytes. On this card the packing step takes 72.0 s on an empty directory and 23.0 s on a repeat, against 52.3 s and 5.4 s for the unchecked reuse; the packed experts are byte-identical to stock. Only Qwen checkpoints get the verified reuse; the other tiered loaders repack on every export. We checked that its regression tests fail on upstream main and pass with the change, and that no other CPU test changes.

## 7. Earlier request for the next expert tile (upstream PR, not in the pins)

**What.** [hyperflare-recipes#190](https://github.com/local-inference-lab/hyperflare-recipes/pull/190): during tiered prefill, ask for the following expert tile before computing the staged one, so the copy overlaps the computation. Designed and implemented by GPT-6.2 Astra.

**Measured.** Three alternating server starts per arm on one binary, medians: four 30k prompts 38.4 to 35.7 s to the first token (slowest session 42.2 to 39.1 s), one 120k prompt 40.0 to 37.3 s, later turns and decode unchanged. Six fidelity panels per arm: paired difference -0.0022 +- 0.0009 on prose and -0.0004 +- 0.0020 on code. The recipe stays on unmodified upstream until it merges.

## 8. Kernel search at export for `speed`

**What.** `export.sh speed` passes `--autotune-effort default`; `quality` keeps `off`. `AUTOTUNE=off|default` overrides either.

**Why.** Measured through this recipe's scripts, three alternating starts per setting: `speed` decodes 120.4 to 125.9 tok/s with one session and 150.1 to 160.1 with two, long prompts unchanged, fidelity unchanged over six starts per setting. On `quality` the same search gives 95.2 to 98.6 and 119.0 to 138.5 tok/s but delays the first token of a 120k prompt from 40.8 to 41.6 s in every pair, so it stays an opt-in there. The export takes about 45 minutes instead of 17. README "Kernel search at export".

## Serve settings

`export.sh` and `serve.sh` carry them. The ones that matter: `--tiered-moe-offload --offload-predictor direct`, `--prefill-chunk-size 2048` (or 4096, change 5), `--speculative-method mtp --mtp-draft-tokens 5`, `--autotune-effort` default (`speed`) or off (`quality`, change 8), 4 sessions (optionally `--scheduler-checkpoint-extra-work-fraction 0`, README "Follow-up turns"), `--pool-vram-memory` 12G (`quality`) or 14G (`speed`), `--pool-ram-memory 17G`. The n-gram table stays on disk with Flare's default 4 GiB row cache.
