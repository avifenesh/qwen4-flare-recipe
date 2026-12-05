#!/usr/bin/env bash
# PR #25153 (NVFP4 scale search + imatrix + ftype) on top of master, converter venv, calibration and eval texts.
set -uo pipefail
W=${QWEN4_WORK:?set QWEN4_WORK to a work directory with about 400 GB free}
L=$W/llama.cpp
mkdir -p $W/data $W/logs
exec > $W/logs/prep.log 2>&1
set -x
git -C $L fetch --depth 30 origin pull/25153/head:pr25153 || echo FETCH_PR_FAIL
git -C $L log --oneline -6 pr25153
[ -d $W/llama-pr ] || git -C $L worktree add --detach $W/llama-pr HEAD
N=$(git -C $L rev-list --count pr25153 --not origin/HEAD 2>/dev/null || echo 0)
echo "pr commits not in master: $N"
if git -C $W/llama-pr cherry-pick -X theirs $(git -C $L rev-list --reverse pr25153 | tail -n 4); then echo CHERRY_OK; else git -C $W/llama-pr cherry-pick --abort; echo CHERRY_FAIL; fi
git -C $W/llama-pr log --oneline -5
git -C $W/llama-pr diff --stat HEAD~4 | tail -5
# converter venv
if [ ! -x $W/venv/bin/python ]; then
  uv venv -q $W/venv --python 3.12
  VIRTUAL_ENV=$W/venv uv pip install -q -r $L/requirements/requirements-convert_hf_to_gguf.txt --index-strategy unsafe-best-match
  echo "venv rc=$?"
fi
# the converter's pinned transformers 4.57.6 cannot load tokenizer-compat/ (class TokenizersBackend); 5.26.0 can
VIRTUAL_ENV=$W/venv uv pip install -q -U 'transformers>=5'
# eval texts: wikitext-2 raw test, and llama.cpp src/ at 969d733 (the commit the Qwen3.8 study used)
if [ ! -s $W/data/wiki.test.raw ]; then
  curl -sSL -o $W/data/wikitext-2-raw-v1.zip https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip
  (cd $W/data && unzip -o -q wikitext-2-raw-v1.zip && cp wikitext-2-raw/wiki.test.raw . )
fi
if [ ! -s $W/data/code-llamacpp-src.txt ]; then
  git -C $L fetch --depth 1 origin 969d7333172c522d6a60fffb8dd35288ce8df236
  rm -rf $W/data/code-src && mkdir -p $W/data/code-src
  git -C $L archive 969d7333172c522d6a60fffb8dd35288ce8df236 src | tar -x -C $W/data/code-src
  find $W/data/code-src/src -type f \( -name '*.cpp' -o -name '*.h' \) | LC_ALL=C sort | xargs cat > $W/data/code-llamacpp-src.txt
fi
set +x
sha256sum $W/data/wiki.test.raw $W/data/code-llamacpp-src.txt $W/data/calib.txt
wc -c $W/data/wiki.test.raw $W/data/code-llamacpp-src.txt $W/data/calib.txt
echo PREP_DONE
