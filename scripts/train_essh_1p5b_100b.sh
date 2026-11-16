#!/bin/bash
ROOT=$(cd "$(dirname "$0")/.." && pwd)
DATA=${ESSH_DATA_LLAMA:-$ROOT/data/fineweb_edu_llama31_100b}
SEED=${SEED:-197}
OUT=${OUT:-$ROOT/runs/train_essh_1p5b_100b_s$SEED}
NGPU=${NGPU:-8}
MICRO_BATCH=${MICRO_BATCH:-8}
SEQ_PER_STEP=256
GRAD_ACCUM=$((SEQ_PER_STEP / MICRO_BATCH)); PER_RANK=$((GRAD_ACCUM / NGPU))
if [ $((SEQ_PER_STEP % (MICRO_BATCH * NGPU))) -ne 0 ]; then echo "$SEQ_PER_STEP sequences per step do not split into MICRO_BATCH=$MICRO_BATCH x NGPU=$NGPU" >&2; exit 1; fi
if [ $((PER_RANK * 3 % 4)) -ne 0 ] || [ $((PER_RANK * 3 / 4)) -ge $PER_RANK ]; then echo "full share 3/4 needs PER_RANK (=$PER_RANK) divisible by 4; change NGPU or MICRO_BATCH" >&2; exit 1; fi
FULL=$((PER_RANK * 3 / 4))
cd $ROOT/train
FLAGS="--backend ms_ssd --bc-norm-blend --budget-full-every 2 --budget-per-microbatch --checkpoint-every-steps 200 --chunked-ce --compile-blocks --d-ff 5632 --d-model 2048 --data-dir $DATA --data-wrap --elastic-ffn --ffn-frac-exp 0.8 --ffn-sort-every 500 --fits $ROOT/essh/hankel_fits_permode_L2048_K32_r8.json --head-dim 64 --lr 0.001 --mixer-frac-exp 0.5 --n-layers 28 --no-conv --no-wd-kernel --no-zgate --per-mode-clock --per-mode-gates --schedule-steps 190734 --self-distill 0.5 --slice-grad-scale 0.5 --swa-layers 15,22,27 --swa-window 2048 --target-tokens 100000000000 --tie-emb --trap mode --val-batch-size 4 --val-ks 2,4,8,16,32 --validate-every-steps 1000 --seed $SEED --batch-size $MICRO_BATCH --grad-accum $GRAD_ACCUM --full-microbatches $FULL"
source $ROOT/essh/device_profile.sh --world $NGPU --seq-per-step $SEQ_PER_STEP --role train --tag train_essh_1p5b_100b -- $FLAGS
if [ "$NGPU" -gt 1 ]; then LAUNCH="torchrun --standalone --nproc_per_node=$NGPU"; else LAUNCH="${PYTHON:-python} -s"; fi
$LAUNCH train_lm.py --arm train_essh_1p5b_100b --out $OUT $FLAGS ${EXTRA_FLAGS:-} $DEVPROF_EXTRA_ARGS
