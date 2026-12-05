# Changes

What differs from upstream Flare and from the published Qwen4 NVFP4 checkpoint, why, and what it measured. Fidelity numbers are KL to the BF16 model on the 1,116-position panel, six server starts per configuration, against a control on the same build (README). Speed numbers are from the probe in `harness/`.

## 1. Our NVFP4 experts

**What.** The routed experts are quantized by llama.cpp's NVFP4 quantizer ([ggml-org/llama.cpp#25153](https://github.com/ggml-org/llama.cpp/pull/25153)) with three things on: its block-scale search (`NVFP4_SCALE_SEARCH=12`), an importance matrix from 400 chunks of calibration text, and one power-of-two weight scale per expert chosen so every 16-value block scale lands in E4M3's normal range. Every other weight comes from the BF16 model. `quant/modelopt/write_modelopt.py` then lays the expert codes and block scales out in ModelOpt's format bit for bit.

**Why.** We wanted to control the quantization and to serve the same expert weights in every engine, so that engine comparisons compare engines.

**Measured.** In Flare with W4A4 experts, ours against the published (RadixArk) experts: no difference we could resolve (+0.023 +- 0.012 prose KL on one pair of starts, reversed on the next pair). The gain of this work is not the experts; it is the activations and the dense projections below.

**Files.** `quant/`.

## 2. 16-bit expert activations under tiered offload

**What.** Flare's tiered MoE offload accepted only W4A4 experts: 4-bit weights and 4-bit activations with calibrated activation scales. The recipes branch lets the tiered packer take FlashInfer's packed W4A16 layout, so the experts keep 4-bit weights and run with BF16 activations in prefill and decode. Extents for W4A16 are addressed by their content, so a second checkpoint with the same shapes cannot be served another checkpoint's weights.

**Why.** 4-bit activations were the largest part of Flare's distance from BF16 on this model.

**Measured.** Prose KL 0.0835 to 0.0587 (-0.0248 +- 0.0022). Code KL 0.0917 to 0.0818 (-0.0099 +- 0.0093, not resolved). Decode at 1 session 117 to 120 tok/s. Prefill is about 20% slower: cold 120k prompt 28.4 to 34.2 s. 4 sessions aggregate 224 to 203 tok/s.

**Files.** Commit [`ef646e51`](https://github.com/avifenesh/hyperflare-recipes/commit/ef646e51c36e73b63fa857eac84dcb53fa439fcd) on the recipes fork (branch `qwen4-tiered-w4a16`). Designed and implemented by GPT-6.2 Astra (OpenAI Codex), following the project's authorship rule for GPU execution code.

**Upstream.** No longer needed. [hyperflare-recipes#169](https://github.com/local-inference-lab/hyperflare-recipes/pull/169) by the project lead, merged 2026-12-05, makes the tiered packer accept the W4A16 representation. Upstream main at `0c1b258` exports and serves the `speed` checkpoint unchanged: prose KL 0.0578, code KL 0.0852, 118 tok/s at 1 session, 208 aggregate at 4, cold 120k prompt in 33.9 s (one start), the same as with our commit. This recipe now uses upstream's path.

## 3. BF16 dense projections

**What.** The Qwen recipe rejected a checkpoint whose dense projections are left out of the quantization map, which is how ModelOpt writes an unquantized matrix. The branch accepts an undeclared dense projection when the checkpoint holds a full-width BF16 weight for it, and rejects leftover scale tensors and mixed storage inside a fused projection group. The loader and the projection kernels already handled BF16.

**Why.** MXFP8 dense projections cost little on prose and a lot on code.

**Measured.** With W4A4 experts: prose KL 0.0835 to 0.0759 (-0.0076 +- 0.0021), code KL 0.0917 to 0.0598 (-0.0319 +- 0.0083). Together with change 2: prose 0.0494, code 0.0421 (-0.0341 +- 0.0022 and -0.0497 +- 0.0082 against the control); the two effects add. BF16 dense takes 1.8 GiB more, which comes out of the experts kept on the GPU (14 to 12 GiB), and decode is about 20% slower: 94 against 117 tok/s at 1 session.

**Files.** Commit [`2ace70de`](https://github.com/avifenesh/hyperflare-recipes/commit/2ace70dece6f5e6dfc9673fc10eb2a6a05fa4c98) on the recipes fork, branch `qwen4-bf16-dense-main`: the original `efa64609` rebased onto upstream main `0c1b258` without change (same author as change 2). It is the only commit this recipe carries over upstream.

**Upstream.** Sent as [hyperflare-recipes#176](https://github.com/local-inference-lab/hyperflare-recipes/pull/176). [#165](https://github.com/local-inference-lab/hyperflare-recipes/pull/165) and [#167](https://github.com/local-inference-lab/hyperflare-recipes/pull/167) accept undeclared dense projections for Qwen4 as part of larger changes. On upstream main plus this commit, `quality` measured prose KL 0.0476, code KL 0.0395, 93 tok/s at 1 session, 177 aggregate at 4 (one start).

## 4. FlashInfer revision

**What.** Qwen4 needs a FlashInfer whose Gated DeltaNet kernels take its 2:1 value-to-key head ratio (16 key heads, 32 value heads); `6aff33c4` was the first. The first measurements here used engine `9ae01a6d` built against that revision.

**Upstream.** Our pin change (NVIDIA/hyperflare-inference#731) was superseded: the engine's main branch pins FlashInfer `3c5c7b14`, which includes it, and this recipe now uses the engine's own pin.

## Serve settings

`export.sh` and `serve.sh` carry them. The ones that matter: `--tiered-moe-offload --offload-predictor direct`, `--prefill-chunk-size 2048`, `--speculative-method mtp --mtp-draft-tokens 5`, 4 sessions, `--pool-vram-memory` 12G (`quality`) or 14G (`speed`), `--pool-ram-memory 17G`. The n-gram table stays on disk with Flare's default 4 GiB row cache.
