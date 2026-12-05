# Pins and paths shared by build.sh, export.sh and serve.sh. Source it; do not run it.
# Override QWEN4_FLARE_HOME (and anything else) in local.env next to this file; local.env is not tracked.

ENGINE_REPO=https://github.com/NVIDIA/hyperflare-inference.git
ENGINE_REV=50eb71a94e685c43d179e6f3bfbeab7c668edf0d
# Fork branch qwen4-bf16-dense-main: upstream main 0c1b258 plus one commit, BF16 dense projections for Qwen4
# (CHANGES.md). The speed variant needs no fork: set RECIPES_REPO to upstream and RECIPES_REV to 0c1b258 for it.
RECIPES_REPO=https://github.com/avifenesh/hyperflare-recipes.git
RECIPES_REV=2ace70dece6f5e6dfc9673fc10eb2a6a05fa4c98
FLASHINFER_REPO=https://github.com/local-inference-lab/flashinfer.git
FLASHINFER_REV=3c5c7b14886a7b8904e2963f7d678dbf3a4a755e

RECIPE_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
if [ -f "$RECIPE_DIR/local.env" ]; then . "$RECIPE_DIR/local.env"; fi

QWEN4_FLARE_HOME=${QWEN4_FLARE_HOME:-$HOME/.local/share/qwen4-flare}
ENGINE=$QWEN4_FLARE_HOME/engine          # source checkouts, the Python environment, the flare binary
STATE=$QWEN4_FLARE_HOME/state            # config.toml, signing key, trust store, kernel and core caches, extents

# Two checkpoints with the same NVFP4 experts and 16-bit expert activations. They differ in the dense projections:
#   quality  BF16 dense    closest to the BF16 model on prose and code; 12 GiB of experts on the GPU
#   speed    MXFP8 dense   about 25% faster decode; further from BF16 on code; 14 GiB of experts on the GPU
variant() {
    case ${1:-quality} in
        quality) CHECKPOINT=$QWEN4_FLARE_HOME/qwen4-35b-a3b-nvfp4-w4a16-bf16dense; POOL_VRAM=12G;;
        speed) CHECKPOINT=$QWEN4_FLARE_HOME/qwen4-35b-a3b-nvfp4-w4a16; POOL_VRAM=14G;;
        *) echo "variant: quality or speed" >&2; return 64;;
    esac
    CORE_NAME=$(basename "$CHECKPOINT")   # the core cache names a core after its checkpoint directory
}

FLARE=$ENGINE/hyperflare-inference/flare-cli/target/release/flare
export VIRTUAL_ENV=$ENGINE/hyperflare-recipes/.venv
export PATH="$VIRTUAL_ENV/bin:$PATH"
export TORCHINDUCTOR_CACHE_DIR=$STATE/inductor TRITON_CACHE_DIR=$STATE/triton

# wrap_cmd CAP CMD...: sets WRAPPED to CMD under a systemd scope with a host memory limit of CAP (when systemd-run works
# for the user) and behind the optional prefix GPU_WRAP. local.env sets GPU_WRAP_EXPORT and GPU_WRAP_SERVE on a machine
# whose GPU is shared through a lease tool, for example "gpulock run --ttl 8h --for qwen4 --".
wrap_cmd() {
    local cap=$1; shift
    WRAPPED=("$@")
    if systemd-run --user --scope -q true 2> /dev/null; then
        WRAPPED=(systemd-run --user --scope -q -p MemoryMax="$cap" -p MemorySwapMax=0 -- "${WRAPPED[@]}")
    fi
    # shellcheck disable=SC2206
    WRAPPED=(${GPU_WRAP:-} "${WRAPPED[@]}")
}
