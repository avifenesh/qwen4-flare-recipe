#!/usr/bin/env bash
# stage 2a (CPU, alongside the imatrix): BF16 reference logits for the wiki24 and code12 subsets, and the two arms
# that need no imatrix. Waits (bounded) for the stage 1 conversions.
#   ss    all weights NVFP4, scale search 12
#   x8ss  routed experts NVFP4 (scale search 12), every other weight Q8_0   [the 24 GB layout, without imatrix]
set -uo pipefail
W=${QWEN4_WORK:?set QWEN4_WORK to a work directory with about 400 GB free}; L=$W/llama.cpp; B=$L/build-cpu/bin; Q=$W/llama-pr/build-cpu/bin/llama-quantize
REF=$W/ref; LG=$W/logits; mkdir -p $LG $W/arms $W/out
P=$W/out/progress.log; log(){ echo "$(date +%T) $*" >> $P; }
end=$(( $(date +%s) + 9000 ))
until [ -s $REF/ple-BF16.done ] && [ -s $REF/trunk-BF16.done ]; do
  [ $(date +%s) -gt $end ] && { log "FAIL stage2a: conversions not ready after 150 min"; exit 1; }
  grep -q FAIL $P 2>/dev/null && exit 1
  sleep 30
done
X8='--tensor-type attn_=q8_0 --tensor-type ssm_=q8_0 --tensor-type indexer=q8_0 --tensor-type hc_=q8_0 --tensor-type shexp=q8_0 --tensor-type ple_=q8_0'
quant(){ local name=$1 search=$2; shift 2
  [ -s $W/arms/q4-$name.done ] && return 0
  log "quant $name start"
  NVFP4_SCALE_SEARCH=$search nice -n 10 $Q --token-embedding-type q8_0 --output-tensor-type q8_0 "$@" $REF/trunk-BF16.gguf $W/arms/q4-$name.gguf NVFP4 8 > $W/logs/quant-$name.log 2>&1
  local rc=$?; log "quant $name rc=$rc size=$(stat -c %s $W/arms/q4-$name.gguf 2>/dev/null)"; [ $rc = 0 ] && echo ok > $W/arms/q4-$name.done; }
( quant x8ss 12 $X8; quant ss 12 ) &
for spec in wiki:24:$W/data/wiki.test.raw code:12:$W/data/code-llamacpp-src.txt; do
  set=${spec%%:*}; r=${spec#*:}; n=${r%%:*}; f=${r#*:}
  [ -s $LG/ref-$set.done ] && continue
  log "ref $set$n start"
  nice -n 10 $B/llama-perplexity -m $REF/trunk-BF16.gguf --ple $REF/ple-BF16.gguf -f $f -c 4096 -b 4096 --chunks $n -t 12 --no-warmup \
    --kl-divergence-base $LG/q4-$set$n.kld > $W/logs/ref-$set.log 2>&1
  rc=$?; log "ref $set$n rc=$rc size=$(stat -c %s $LG/q4-$set$n.kld 2>/dev/null)"; [ $rc = 0 ] && echo ok > $LG/ref-$set.done
done
wait
log "STAGE2A_DONE"
