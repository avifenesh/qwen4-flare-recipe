#!/usr/bin/env bash
# stage 1 (CPU only, low priority): wait for the BF16 download, convert to GGUF (trunk without the n-gram table,
# the table alone, the MTP head, the vision projector), quantize the table to Q8_0, then the imatrix on the BF16 trunk.
# usage: 02-convert-imatrix.sh DOWNLOAD_PID
set -uo pipefail
W=${QWEN4_WORK:?set QWEN4_WORK to a work directory with about 400 GB free}; L=$W/llama.cpp; B=$L/build-cpu/bin; Q=$W/llama-pr/build-cpu/bin/llama-quantize; PY=$W/venv/bin/python
SRC=$W/src/Qwen4-35B-A3B; REF=$W/ref; mkdir -p $REF $W/out $W/imatrix $W/arms
P=$W/out/progress.log; log(){ echo "$(date +%T) $*" >> $P; }
fail(){ log "FAIL $*"; exit 1; }
log "stage1 start, waiting for download pid ${1:-none}"
[ -n "${1:-}" ] && tail --pid=$1 -f /dev/null
# hf download is idempotent: a second pass verifies that every file is present
nice -n 10 uvx --from 'huggingface_hub[hf_xet]' hf download Qwen/Qwen4-35B-A3B --local-dir $SRC > $W/logs/download-verify.log 2>&1 || fail "download verify"
log "download complete: $(du -sb $SRC | cut -f1) bytes"
conv(){ local name=$1; shift
  [ -s $REF/$name.done ] && return 0
  log "convert $name start"
  nice -n 10 $PY $L/convert_hf_to_gguf.py $SRC --outtype bf16 "$@" --outfile $REF/$name.gguf > $W/logs/convert-$name.log 2>&1
  local rc=$?; log "convert $name rc=$rc size=$(stat -c %s $REF/$name.gguf 2>/dev/null)"
  [ $rc = 0 ] || fail "convert $name"; echo ok > $REF/$name.done; }
conv trunk-BF16 --no-mtp --no-ple
conv ple-BF16 --ple-only
conv mtp-BF16 --mtp
conv mmproj-BF16 --mmproj
if [ ! -s $REF/ple-Q8_0.done ]; then
  nice -n 10 $Q --tensor-type per_layer_token_embd=q8_0 $REF/ple-BF16.gguf $REF/ple-Q8_0.gguf Q8_0 32 > $W/logs/quant-ple.log 2>&1
  rc=$?; log "ple Q8_0 rc=$rc size=$(stat -c %s $REF/ple-Q8_0.gguf 2>/dev/null)"; [ $rc = 0 ] && echo ok > $REF/ple-Q8_0.done
fi
# imatrix: 400 chunks x 512 tokens of the calibration text (wikitext-2 train head + ggml C/C++), disjoint from both eval texts
if [ ! -s $W/imatrix/calib.done ]; then
  log "imatrix start"
  nice -n 10 $B/llama-imatrix -m $REF/trunk-BF16.gguf --ple $REF/ple-BF16.gguf -f $W/data/calib.txt -c 512 --chunks 400 -t 32 \
    -o $W/imatrix/q4-calib.gguf > $W/logs/imatrix.log 2>&1
  rc=$?; log "imatrix rc=$rc"; [ $rc = 0 ] || fail imatrix; echo ok > $W/imatrix/calib.done
fi
log "STAGE1_DONE"
