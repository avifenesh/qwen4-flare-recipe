#!/usr/bin/env bash
# stage 2b (CPU): prescale the expert tensors (power-of-two weight scale per expert), then the arms.
#   x8gs    routed experts NVFP4 (prescaled, scale search 12), every other weight Q8_0              [24 GB layout, no imatrix]
#   x8gsim  the same with the imatrix                                                               [24 GB layout, target]
#   q4km    plain Q4_K_M with the same imatrix                                                      [control at similar size]
#   mtp-x8gs / mtp-q8   the MTP head with NVFP4 experts + Q8_0 rest, and all Q8_0
set -uo pipefail
W=${QWEN4_WORK:?set QWEN4_WORK to a work directory with about 400 GB free}; L=$W/llama.cpp; Q=$W/llama-pr/build-cpu/bin/llama-quantize; PY=$W/venv/bin/python
REF=$W/ref; mkdir -p $W/arms $W/out
P=$W/out/progress.log; log(){ echo "$(date +%T) $*" >> $P; }
prescale(){ local in=$1 out=$2
  [ -s $REF/$out.done ] && return 0
  log "prescale $out start"
  nice -n 10 $PY "$(dirname "$0")/prescale_exps.py" $REF/$in.gguf $REF/$out.gguf $L/gguf-py > $W/logs/prescale-$out.log 2>&1
  local rc=$?; log "prescale $out rc=$rc $(tail -n 1 $W/logs/prescale-$out.log)"; [ $rc = 0 ] && echo ok > $REF/$out.done; return $rc; }
X8='--tensor-type attn_=q8_0 --tensor-type ssm_=q8_0 --tensor-type indexer=q8_0 --tensor-type hc_=q8_0 --tensor-type shexp=q8_0 --tensor-type ple_=q8_0 --tensor-type nextn=q8_0'
quant(){ local name=$1 src=$2 ftype=$3; shift 3
  [ -s $W/arms/q4-$name.done ] && return 0
  log "quant $name start"
  NVFP4_SCALE_SEARCH=12 nice -n 10 $Q --token-embedding-type q8_0 --output-tensor-type q8_0 "$@" $REF/$src.gguf $W/arms/q4-$name.gguf $ftype 12 > $W/logs/quant-$name.log 2>&1
  local rc=$?; log "quant $name rc=$rc size=$(stat -c %s $W/arms/q4-$name.gguf 2>/dev/null)"; [ $rc = 0 ] && echo ok > $W/arms/q4-$name.done; return $rc; }
prescale trunk-BF16 trunk-BF16-gs || { log "FAIL2B prescale trunk"; exit 1; }
prescale mtp-BF16 mtp-BF16-gs || log "FAIL2B prescale mtp"
quant x8gs trunk-BF16-gs NVFP4 $X8 || { log "FAIL2B quant x8gs"; exit 1; }
quant mtp-x8gs mtp-BF16-gs NVFP4 $X8
quant mtp-q8 mtp-BF16 Q8_0
end=$(( $(date +%s) + 5400 ))
until [ -s $W/imatrix/calib.done ]; do
  [ $(date +%s) -gt $end ] && { log "FAIL2B imatrix not ready after 90 min"; exit 1; }
  sleep 30
done
# the imatrix entry of the 4-wide PLE convolution has the wrong shape for llama-quantize; that tensor stays F16 anyway
quant x8gsim trunk-BF16-gs NVFP4 --imatrix $W/imatrix/q4-calib.gguf --exclude-weights ple_conv1d $X8
quant q4km trunk-BF16 Q4_K_M --imatrix $W/imatrix/q4-calib.gguf --exclude-weights ple_conv1d
log "STAGE2B_DONE"
