#!/usr/bin/env bash
# Build Flare at the pinned revisions: the flare binary, the Python environment with the recipes, and config.toml.
# Needs git, uv, a Rust toolchain and the CUDA toolkit. No GPU use. BUILD_JOBS sets the cargo job count (default 4).
set -euo pipefail
. "$(dirname "$0")/env.sh"
mkdir -p "$ENGINE" "$STATE"

checkout() {   # URL DIR REV
    [ -d "$2/.git" ] || git clone -q "$1" "$2"
    git -C "$2" remote set-url origin "$1"   # an existing checkout may come from an earlier pin's repository
    git -C "$2" cat-file -e "$3^{commit}" 2> /dev/null || git -C "$2" fetch -q origin
    git -C "$2" checkout -q --detach "$3"
}
checkout "$ENGINE_REPO" "$ENGINE/hyperflare-inference" "$ENGINE_REV"
checkout "$RECIPES_REPO" "$ENGINE/hyperflare-recipes" "$RECIPES_REV"

cd "$ENGINE/hyperflare-recipes"
nice -n 10 uv sync --extra test
# The recipes lockfile can pin an older engine and FlashInfer. Replace both with the revisions this recipe was
# measured on: the engine from the checkout above, and the FlashInfer revision that engine pins.
nice -n 10 uv pip install --python .venv/bin/python --no-deps \
    -e "$ENGINE/hyperflare-inference" "flashinfer-python @ git+$FLASHINFER_REPO@$FLASHINFER_REV"
# The engine's native Python module, built from the same checkout.
( cd "$ENGINE/hyperflare-inference" && CARGO_BUILD_JOBS=${BUILD_JOBS:-4} nice -n 10 uv build --wheel heliopause \
    --python "$VIRTUAL_ENV/bin/python" --out-dir "$ENGINE/dist" )
uv pip install --python .venv/bin/python --no-deps --force-reinstall "$ENGINE"/dist/flare_heliopause-*.whl

( cd "$ENGINE/hyperflare-inference" && nice -n 10 cargo build --release -j "${BUILD_JOBS:-4}" --manifest-path flare-cli/Cargo.toml )

if [ ! -f "$STATE/config.toml" ]; then
    cat > "$STATE/config.toml" << EOF
[paths]
hub_cache = "$STATE/hub"
kernel_cache = "$STATE/kernels"
core_cache = "$STATE/cores"
[preparation]
compile_workers = 2
EOF
fi
"$FLARE" --version
"$VIRTUAL_ENV/bin/python" - << 'EOF'
import importlib.metadata as m, json, pathlib
for name in ("ignition", "hyperflare-recipes", "flashinfer-python", "flare-heliopause", "torch"):
    d = m.distribution(name)
    url = d.read_text("direct_url.json")
    print(name, d.version, json.loads(url).get("vcs_info", {}).get("commit_id") or json.loads(url).get("url") if url else "")
EOF
echo BUILD_DONE
