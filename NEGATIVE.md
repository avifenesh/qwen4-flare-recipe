# Measured and not kept

Each item was measured on the same laptop. Fidelity is KL to the BF16 model (README); "prose" is the wikitext-2 part of the panel.

## W4A4 experts (what Flare's tiered offload takes upstream)

Fastest, and furthest from BF16: prose KL 0.0835, code 0.0917, against 0.0494 and 0.0421 for `quality`. An estimate from llama.cpp (4-bit against 8-bit activations on the same weights: +0.005) undercounted the cost in Flare five times.

## The 4-bit n-gram table is not the problem

SGLang with the NVFP4 table's values against the FP8 table, same everything else: -0.0075 +- 0.0055 prose KL. The NVFP4 table stays.

## The published activation scales do not clip

Over 32,768 tokens, 27 of about 500 million activation blocks exceeded the published W4A4 input scales. The W4A4 loss is quantization, not clipping.

## Our experts against the published experts, under W4A4

No resolvable difference in Flare (+0.023 +- 0.012 on one pair of starts, the opposite sign on the next).

## SGLang

Same experts as W4A16 with MXFP8 dense, 176 of 256 experts per layer on the GPU. Fidelity equals Flare's with the same formats. Speed: 83 tok/s at 1 session, 182 aggregate at 4, cold 120k prompt in 37.2 s, later turns in 0.33 s. It needs two fixes that are not merged: [sglang#55454](https://github.com/sgl-project/sglang/pull/55454) (ours: an MXFP8 linear narrower than 128 crashed the server) and [sglang#52724](https://github.com/sgl-project/sglang/pull/52724) (not ours: without it the second turn of a conversation recomputed the whole prompt, 6.8 s instead of 0.33 s). The number of experts on the GPU decides its speed: 168 per layer gave 49 tok/s, 184 gave 88 but left room for only 3 concurrent requests.

## llama.cpp

Fits everything on the GPU at 128k and matches Flare on short prompts (99-102 tok/s at 1 session, 196-204 aggregate at 4). Long prompts are slower: cold 120k in 44 to 63 s, decode 41 to 64 tok/s after it. Its DFlash drafter conversion fails for Qwen4 targets ([llama.cpp#33728](https://github.com/ggml-org/llama.cpp/issues/33728)).

## vLLM

Does not fit a 128k-class cache on 24 GB with this model.

## One start as a measurement

Two starts of one Flare configuration differ by 0.004 to 0.006 KL at the median position, and single positions move by several nats. Means over 288 positions are good to about +-0.01 on prose. Early single-start comparisons pointed the wrong way more than once; the tables in the README use six starts.
