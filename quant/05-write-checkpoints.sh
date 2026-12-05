#!/usr/bin/env bash
# CPU only. Writes the two ModelOpt-layout checkpoints Flare exports from. They share every file that is the same
# (hard links): the routed experts, the MTP head, the n-gram table.
#   qwen4-35b-a3b-nvfp4-w4a16             experts NVFP4 with BF16 activations, dense projections MXFP8   ("speed")
#   qwen4-35b-a3b-nvfp4-w4a16-bf16dense   the same experts, dense projections and vision tower BF16      ("quality")
# The expert codes and block scales are copied bit for bit from the GGUF arms of 04-quantize.sh.
set -euo pipefail
W=${QWEN4_WORK:?set QWEN4_WORK to a work directory with about 400 GB free}
here=$(cd "$(dirname "$0")" && pwd); PY=$W/venv/bin/python; M=$W/modelopt; mkdir -p "$M"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=1
common=(--src "$W/src/Qwen4-35B-A3B" --arm "$W/arms/q4-x8gsim.gguf" --mtp-arm "$W/arms/q4-mtp-x8gs.gguf"
        --gguf-py "$W/llama.cpp/gguf-py" --threads 16)
cd "$here/modelopt"
nice -n 10 "$PY" selftest.py
nice -n 10 "$PY" write_modelopt.py "${common[@]}" --out "$M/qwen4-35b-a3b-nvfp4-w4a16" --vision q --ple nvfp4
nice -n 10 "$PY" write_modelopt.py "${common[@]}" --out "$M/qwen4-35b-a3b-nvfp4-w4a16-bf16dense" \
    --link-from "$M/qwen4-35b-a3b-nvfp4-w4a16" --dense-core bf16 --dense-extra bf16 --vision bf16 --ple nvfp4 --trunk-act a16
nice -n 10 "$PY" verify_shipped.py "$M/qwen4-35b-a3b-nvfp4-w4a16" "flare:$M/qwen4-35b-a3b-nvfp4-w4a16-bf16dense"
