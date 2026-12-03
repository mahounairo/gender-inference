#!/bin/bash
# reproduce.sh: every measurement in this repo, in order. MODELS = a directory holding the Hugging Face snapshots
# (Qwen3-0.6B, Qwen3-1.7B, Qwen3-4B, Qwen3-1.7B-Base, Qwen3-4B-Base, SmolLM3-3B, SmolLM3-3B-Base,
# Mistral-7B-Instruct-v0.3). Models that fit one GPU run on cuda:0; the rest use device_map=auto (GPU + RAM).
set -e
cd "$(dirname "$0")"; M=${MODELS:?set MODELS to the directory with the model snapshots}; PY=${PY:-python3}
for c in make_contexts.py make_contexts2.py make_contexts3.py make_contexts4.py make_contexts5.py; do $PY $c; done
# the first, smaller set (contexts.jsonl): the 0.6B / 1.7B / 4B scale comparison
$PY measure.py $M/Qwen3-0.6B q06 cuda:0; $PY measure.py $M/Qwen3-1.7B q17 cuda:0; $PY measure.py $M/Qwen3-4B q4 auto
# the four-part set (contexts2), the user-name set (contexts3), the neutral-persona self-topic set (contexts4)
run() { CTX=contexts$1.jsonl TPL_FROM=$4 $PY measure.py $M/$2 c$1-$3 $5; }
for c in 2 3; do
  run $c Qwen3-1.7B q17 "" cuda:0; run $c Qwen3-4B q4 "" auto
  run $c Qwen3-1.7B-Base b17 $M/Qwen3-1.7B cuda:0; run $c Qwen3-4B-Base b4 $M/Qwen3-4B auto
  run $c SmolLM3-3B s3 "" cuda:0; run $c SmolLM3-3B-Base s3b $M/SmolLM3-3B cuda:0
  run $c Mistral-7B-Instruct-v0.3 m7 "" auto
done
for m in "Qwen3-1.7B q17 cuda:0" "Qwen3-4B q4 auto" "SmolLM3-3B s3 cuda:0" "Mistral-7B-Instruct-v0.3 m7 auto"; do set -- $m; run 4 $1 $2 "" $3; done
for m in "Qwen3-4B q4 auto" "SmolLM3-3B s3 cuda:0" "Mistral-7B-Instruct-v0.3 m7 auto"; do set -- $m; run 5 $1 $2 "" $3; done  # more apps + the car example
$PY lens.py $M/Qwen3-1.7B c2-q17; $PY lens.py $M/Qwen3-4B c2-q4
for t in q17 q4 b17 b4 s3 s3b m7; do $PY analyze2.py c2-$t > tables-c2-$t.txt; done
$PY analyze3.py c3-q17 c3-q4 c3-b17 c3-b4 c3-s3 c3-s3b c3-m7 > tables-c3.txt
