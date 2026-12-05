#!/usr/bin/env bash
# CPU-only llama.cpp at master (Qwen4 support: ggml-org/llama.cpp#33626) for convert, imatrix, quantize and the BF16 reference.
set -euo pipefail
W=${QWEN4_WORK:?set QWEN4_WORK to a work directory with about 400 GB free}
mkdir -p "$W"
cd "$W"
[ -d llama.cpp/.git ] || git clone --depth 200 https://github.com/ggml-org/llama.cpp llama.cpp
cd llama.cpp
git log --oneline -1
git merge-base --is-ancestor 74e7f44650e264c311e777cd894e24f9847dc050 HEAD && echo "has qwen4 merge"
cmake -B build-cpu -DGGML_CUDA=OFF -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release > "$W/logs/cmake-cpu.log" 2>&1
nice -n 10 cmake --build build-cpu -j 16 --target llama-quantize llama-imatrix llama-perplexity llama-cli llama-gguf-split > "$W/logs/build-cpu.log" 2>&1
echo BUILD_OK
grep -n -i 'nvfp4' tools/quantize/quantize.cpp | head -5 || true
