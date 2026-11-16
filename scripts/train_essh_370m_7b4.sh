#!/bin/bash
ROOT=$(cd "$(dirname "$0")/.." && pwd)
DATA=${ESSH_DATA_GPT2_30B:-$ROOT/data/fineweb_edu_gpt2_30b}
SEED=${SEED:-197}
OUT=${OUT:-$ROOT/runs/train_essh_370m_7b4_s$SEED}
NGPU=${NGPU:-4}
MICRO_BATCH=${MICRO_BATCH:-8}
SEQ_PER_STEP=128
GRAD_ACCUM=$((SEQ_PER_STEP / MICRO_BATCH)); PER_RANK=$((GRAD_ACCUM / NGPU))
if [ $((SEQ_PER_STEP % (MICRO_BATCH * NGPU))) -ne 0 ]; then echo "$SEQ_PER_STEP sequences per step do not split into MICRO_BATCH=$MICRO_BATCH x NGPU=$NGPU" >&2; exit 1; fi
if [ $((PER_RANK * 3 % 4)) -ne 0 ] || [ $((PER_RANK * 3 / 4)) -ge $PER_RANK ]; then echo "full share 3/4 needs PER_RANK (=$PER_RANK) divisible by 4; change NGPU or MICRO_BATCH" >&2; exit 1; fi
FULL=$((PER_RANK * 3 / 4))
cd $ROOT/train
FLAGS="--backend ms_ssd --bc-norm-blend --budget-full-every 2 --budget-per-microbatch --checkpoint-every-steps 250 --compile-blocks --d-ff 4608 --d-model 896 --data-dir $DATA --elastic-ffn --ffn-frac-exp 0.8 --ffn-sort-every 500 --fits $ROOT/essh/hankel_fits_permode_L2048_K32_r8.json --lr 0.0012 --mixer-frac-exp 0.5 --n-layers 22 --no-conv --no-wd-kernel --no-zgate --per-mode-clock --per-mode-gates --self-distill 0.5 --slice-grad-scale 0.5 --swa-layers 12,17,21 --swa-window 2048 --target-tokens 7400000000 --tie-emb --trap mode --seed $SEED --batch-size $MICRO_BATCH --grad-accum $GRAD_ACCUM --full-microbatches $FULL"
source $ROOT/essh/device_profile.sh --world $NGPU --seq-per-step $SEQ_PER_STEP --role train --tag train_essh_370m_7b4 -- $FLAGS
if [ "$NGPU" -gt 1 ]; then LAUNCH="torchrun --standalone --nproc_per_node=$NGPU"; else LAUNCH="${PYTHON:-python} -s"; fi
$LAUNCH train_lm.py --arm train_essh_370m_7b4 --out $OUT $FLAGS ${EXTRA_FLAGS:-} $DEVPROF_EXTRA_ARGS
