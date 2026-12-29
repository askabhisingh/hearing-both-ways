#!/bin/bash
# run.sh N_TRAIN_PER_SHARD N_TEST_PER_SHARD STEPS SEEDS
set -e; cd "$(dirname "$0")"; S=$SECONDS; mkdir -p data results/sensitivity models_out
B=https://huggingface.co/datasets/openslr/librispeech_asr/resolve/main/all
for i in 0 1 2 3; do [ -f data/train$i.parquet ] || curl -sSfL -o data/train$i.parquet $B/train.clean.100/000$((i*3)).parquet & done; [ -f data/test.parquet ] || curl -sSfL -o data/test.parquet $B/test.clean/0000.parquet; wait
P=(); for i in 0 1 2 3; do python -W ignore prepare.py $i $1 $2 & P+=($!); done; for p in ${P[@]}; do wait $p; done; echo "prep done $((SECONDS-S))s"
for s in $4; do for k in bimamba mamba bilstm lstm tcn conv none; do echo $k $s $3; done; done | xargs -P4 -L1 python -W ignore train.py; echo "ALL DONE $((SECONDS-S))s"
