#!/usr/bin/env bash
# Start a variant, run the speed probe (and the fidelity panel when PANEL is set), stop the server.
# usage: bench.sh [quality|speed] LABEL        env: PANEL (a panel .npz from harness/panel_extract.py), PROBE_ARGS, OUT
set -uo pipefail
. "$(dirname "$0")/env.sh"
v=${1:-quality}; label=${2:-$v}; out=${OUT:-$STATE/bench}; mkdir -p "$out"
h=$RECIPE_DIR/harness
# Hold the GPU lease (when there is one) for the whole run; the server below then starts without its own.
if [ -n "${GPU_WRAP_SERVE:-}" ] && [ -z "${QWEN4_BENCH_LEASED:-}" ]; then
    # shellcheck disable=SC2086
    exec env QWEN4_BENCH_LEASED=1 $GPU_WRAP_SERVE "$0" "$@"
fi
GPU_WRAP_SERVE="" "$RECIPE_DIR/serve.sh" "$v" > "$out/$label-server.log" 2>&1 &
server=$!
trap 'kill "$server" 2> /dev/null; wait "$server" 2> /dev/null' EXIT
until curl -fs -o /dev/null http://127.0.0.1:${PORT:-30000}/health; do
    kill -0 "$server" 2> /dev/null || { echo "server exited"; tail -n 20 "$out/$label-server.log"; exit 2; }
    sleep 5
done
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader > "$out/$label-vram.txt"
python3 "$h/gpu_sampler.py" "$out/$label-gpu.csv" & sampler=$!
if [ -n "${PANEL:-}" ]; then
    "$VIRTUAL_ENV/bin/python" "$h/fidelity_panel.py" "$PANEL" flare http://127.0.0.1:${PORT:-30000} "$out/$label-panel.json" \
        > "$out/$label-panel.log" 2>&1
    tail -n 3 "$out/$label-panel.log"
fi
if [ "${PROBE:-1}" = 1 ]; then
    # shellcheck disable=SC2086
    python3 "$h/engine_probe.py" --base http://127.0.0.1:${PORT:-30000} --model qwen4 --label "$label" \
        --corpus "${CORPUS:-$RECIPE_DIR/quant/data/code-llamacpp-src.txt}" --out "$out/$label-probe.jsonl" --timeout 600 ${PROBE_ARGS:-} \
        > "$out/$label-probe.log" 2>&1
    grep -E 'MEDIAN' "$out/$label-probe.log" | sort -u
fi
kill "$sampler" 2> /dev/null; wait "$sampler" 2> /dev/null
if [ -s "$out/$label-probe.jsonl" ]; then
    python3 "$h/throttle_join.py" "$out/$label-probe.jsonl" "$out/$label-gpu.csv" > "$out/$label-throttle.txt" 2>&1
    grep -E 'RETAKE|THROTTLE_SUMMARY' "$out/$label-throttle.txt"
fi
echo "GPU memory loaded: $(cat "$out/$label-vram.txt")"
