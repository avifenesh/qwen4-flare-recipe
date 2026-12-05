#!/usr/bin/env bash
# Downloads the BF16 source of Qwen/Qwen4-35B-A3B (114 GB).
set -euo pipefail
W=${QWEN4_WORK:?set QWEN4_WORK to a work directory with about 400 GB free}
mkdir -p "$W/src" "$W/logs"
exec nice -n 10 ionice -c2 -n6 uvx --from 'huggingface_hub[hf_xet]' hf download Qwen/Qwen4-35B-A3B --local-dir "$W/src/Qwen4-35B-A3B"
