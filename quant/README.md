# Checkpoints

The finished checkpoints are on Hugging Face (see the top-level README); this is how they were made. CPU only. Set `QWEN4_WORK` to a directory with about 400 GB free; the BF16 model alone is 114 GB.

| Step | What it does |
|---|---|
| `00-download.sh` | downloads Qwen/Qwen4-35B-A3B |
| `build-llama.sh`, `01-prep.sh` | llama.cpp at master (CPU), with the NVFP4 quantizer of [llama.cpp#25153](https://github.com/ggml-org/llama.cpp/pull/25153) on top (`patch_quant_wiring.py`, `patch_quant_scale_check.py` re-apply what no longer applies), the converter environment, the evaluation texts |
| `02-convert-imatrix.sh` | BF16 GGUFs (trunk, n-gram table, MTP head, vision projector) and the importance matrix: 400 chunks of 512 tokens of `data/calib.txt` |
| `03-reference-logits.sh` | BF16 reference logits for the fidelity panel (`../harness/panel_extract.py` reads them) |
| `04-quantize.sh` | `prescale_exps.py` gives each expert a power-of-two weight scale, then llama-quantize writes the experts as NVFP4 with scale search 12 and the importance matrix (arm `x8gsim`), and the MTP head's experts (arm `mtp-x8gs`) |
| `05-write-checkpoints.sh` | `modelopt/write_modelopt.py` writes the two ModelOpt-layout checkpoints Flare exports from, with the expert codes and block scales copied bit for bit from the GGUF arms; `verify_shipped.py` checks them |

The scripts are the ones that produced the checkpoints, with the work directory made a variable. They also write arms that this recipe does not use (controls for the comparison in NEGATIVE.md).

`data/calib.txt` is the calibration text: the head of wikitext-2 train (CC BY-SA 3.0) and C/C++ from the ggml sources (MIT). It shares nothing with the evaluation texts.

Gate and up projections of one expert share one tensor-level scale in the written checkpoint (the larger of the two GGUF scales; the other projection's block scales are lowered by the same exact power of two), because the engines fuse the two into one matrix with one scale per expert. Every weight still decodes to exactly the GGUF value.
