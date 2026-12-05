#!/usr/bin/env bash
# Serve an exported core on 127.0.0.1:30000 (OpenAI and Anthropic APIs), 4 sessions, 128k-class KV cache.
# usage: serve.sh [quality|speed] [extra flare run args...]      env: HOST, PORT, CORE (a core directory)
set -euo pipefail
. "$(dirname "$0")/env.sh"
variant "${1:-quality}"; shift || true
core=${CORE:-$(ls -d "$STATE/cores/models/$CORE_NAME"/gb203-tp1-* | tail -n 1)}
# The export signs the core with a development key kept next to config.toml; approve exactly that key.
fingerprint=$(python3 - "$STATE/development-publisher.json" << 'EOF'
import hashlib, json, sys
profile, = [p for p in json.load(open(sys.argv[1])) if p["namespace"] == "local-development"]
print(hashlib.sha256(bytes(profile["public_key"])).hexdigest())
EOF
)
# 17 GiB of pinned host memory holds the experts that are not on the GPU; lower it on a machine with less RAM.
GPU_WRAP=${GPU_WRAP_SERVE:-} wrap_cmd "${MEM_CAP:-40G}" env -u PYTORCH_CUDA_ALLOC_CONF -u PYTORCH_ALLOC_CONF "$FLARE" run "$core" --config "$STATE/config.toml" \
    --publisher-keys "$STATE/development-publisher.json" --trust-store "$STATE/trust.toml" \
    --dangerously-approve-key "$fingerprint" --dangerously-accept-publisher local-development \
    --gpus 0 --host "${HOST:-127.0.0.1}" --port "${PORT:-30000}" --no-advertise --served-model-name qwen4 \
    --max-concurrency 4 --pool-vram-memory "$POOL_VRAM" --pool-ram-memory "${POOL_RAM:-17G}" "$@"
exec "${WRAPPED[@]}"
