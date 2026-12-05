#!/usr/bin/env bash
# Export a Flare core for the RTX 5090 Laptop GPU (24 GB, gb203-tp1) with tiered MoE offload.
# usage: export.sh [quality|speed] [extra ignition export args...]
# Takes 20 to 60 minutes of GPU time; the kernel cache makes a second export faster.
set -euo pipefail
. "$(dirname "$0")/env.sh"
variant "${1:-quality}"; shift || true
mkdir -p "$STATE/extents" "$STATE/logs"
log=$STATE/logs/export-$CORE_NAME.log
cd "$ENGINE/hyperflare-recipes"
# PYTORCH_CUDA_ALLOC_CONF is cleared: expandable_segments backs PyTorch's pool with CUDA virtual memory, and the
# export's capture step rejects such ranges. The same extents directory serves both variants: W4A16 extents are
# addressed by content, and both checkpoints hold the same experts.
GPU_WRAP=${GPU_WRAP_EXPORT:-} wrap_cmd "${MEM_CAP:-36G}" env -u PYTORCH_CUDA_ALLOC_CONF -u PYTORCH_ALLOC_CONF nice -n 10 \
    "$VIRTUAL_ENV/bin/ignition" export "$CHECKPOINT" --config "$STATE/config.toml" --gpus 0 \
    --tiered-moe-offload --offload-predictor direct --offload-extents-dir "$STATE/extents" \
    --max-concurrency 4 --prefill-chunk-size 2048 --speculative-method mtp --mtp-draft-tokens 5 \
    --speculative-token-capacity 128 --image-concurrency 4 --autotune-effort off --compile-workers 1 --verbose "$@"
"${WRAPPED[@]}" > "$log" 2>&1 || { tail -n 30 "$log"; exit 1; }
grep '^Exported cache entry: ' "$log"
