#!/usr/bin/env bash
set -uo pipefail
KIT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
CT=$(cd "$KIT/../.." && pwd)
PY=${KIT_PY:-python}
O=${1:?out_dir}; shift
POLICY=compiled; SHAPES=()
while [ $# -gt 0 ]; do case "$1" in --policy) POLICY=$2; shift 2;; *) SHAPES+=("$1"); shift;; esac; done
[ ${#SHAPES[@]} -gt 0 ] || SHAPES=(essh_370m mamba3_swa_370m essh_1p5b mamba3_swa_1p5b tfpp_1p5b)
mkdir -p "$O"
DATA=${KIT_TPUT_DATA:-$KIT/data/tput}
"$PY" "$KIT/runners/make_tput_data.py" "$DATA" || exit 1
export PYTHONPATH="$CT/essh:$CT/essh/ms_ssd" PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
unset $(env | grep -oE '^MS_SSD_[A-Z_]+') 2>/dev/null
FITS=$CT/essh/hankel_fits_permode_L2048_K32_r8.json
COMMON=(--checkpoint-every-steps 100000 --validate-every-steps 100000 --val-batches 1 --val-batch-size 1 --log-every 5 --seed 197 --chunked-ce)
[ "$POLICY" = compiled ] && COMMON+=(--compile-blocks)
G2=(--data-dir "$DATA/gpt2"); L3=(--data-dir "$DATA/llama31")
E370=("${G2[@]}" --fits "$FITS" --backend ms_ssd --tie-emb --elastic-ffn --n-layers 22 --d-model 896 --d-ff 4608 --swa-layers 12,17,21 --swa-window 2048 --per-mode-clock --no-wd-kernel --budget-full-every 2 --per-mode-gates --no-zgate --no-conv --lr 1.2e-3 --seq-len 2048 --bc-norm-blend --slice-grad-scale 0.5 --ffn-sort-every 500 --mixer-frac-exp 0.5 --ffn-frac-exp 0.8 --budget-per-microbatch --full-microbatches 12 --trap mode --self-distill 0.5 --target-tokens 10485760)
M3370=("${G2[@]}" --fits "$FITS" --tie-emb --n-layers 24 --d-model 1024 --d-ff 2304 --mamba-baseline --mamba-version 3 --swa-layers 10,22 --swa-window 2048 --no-budget --trap none --lr 1.2e-3 --seq-len 2048 --target-tokens 10485760)
E15=("${L3[@]}" --fits "$FITS" --backend ms_ssd --tie-emb --elastic-ffn --n-layers 28 --d-model 2048 --d-ff 5632 --head-dim 64 --swa-layers 15,22,27 --swa-window 2048 --per-mode-clock --no-wd-kernel --budget-full-every 2 --per-mode-gates --no-zgate --no-conv --lr 1e-3 --seq-len 2048 --bc-norm-blend --slice-grad-scale 0.5 --ffn-sort-every 500 --mixer-frac-exp 0.5 --ffn-frac-exp 0.8 --budget-per-microbatch --full-microbatches 6 --trap mode --self-distill 0.5 --target-tokens 2621440)
TF15=("${L3[@]}" --fits "$FITS" --backend ms_ssd --tie-emb --elastic-ffn --n-layers 28 --d-model 2048 --d-ff 4672 --head-dim 64 --swa-layers 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27 --swa-window 2048 --no-budget --lr 1e-3 --seq-len 2048 --target-tokens 2621440)
M315=("${L3[@]}" --fits "$FITS" --tie-emb --n-layers 28 --d-model 2048 --d-ff 3264 --head-dim 64 --mamba-baseline --mamba-version 3 --swa-layers 15,22,27 --swa-window 2048 --no-budget --lr 1e-3 --seq-len 2048 --target-tokens 2621440)
declare -A EXPECT=([essh_370m]=370866144 [mamba3_swa_370m]=377069440 [essh_1p5b]=1531089696 [tfpp_1p5b]=1536280576 [mamba3_swa_1p5b]=1528769920)
rc_all=0
for SHAPE in "${SHAPES[@]}"; do
  case $SHAPE in
    essh_370m) ARGS=("${E370[@]}"); BA=("${KIT_TPUT_BA_370M:-8 16}");;
    mamba3_swa_370m) ARGS=("${M3370[@]}"); BA=("${KIT_TPUT_BA_370M:-8 16}");;
    essh_1p5b) ARGS=("${E15[@]}"); BA=("4 8" "2 16");;
    tfpp_1p5b) ARGS=("${TF15[@]}"); BA=("4 8" "2 16");;
    mamba3_swa_1p5b) ARGS=("${M315[@]}"); BA=("4 8" "2 16");;
    *) echo "unknown shape $SHAPE"; rc_all=1; continue;;
  esac
  TAG=${SHAPE}_${POLICY}
  if [ -f "$O/$TAG.rate.json" ]; then echo "$TAG done, skipping"; continue; fi
  ok=0
  for ba in "${BA[@]}"; do
    read -r B A <<< "$ba"
    rm -rf -- "$O/$TAG"
    nvidia-smi ${CUDA_VISIBLE_DEVICES:+--id=${CUDA_VISIBLE_DEVICES%%,*}} --query-gpu=name,memory.total,driver_version --format=csv,noheader > "$O/$TAG.gpu.txt" 2>&1
    echo "[train_tput] $TAG B=$B A=$A start $(date '+%F %T')"
    if "$PY" -s "$KIT/runners/train_lm_sym.py" --out "$O/$TAG" --arm "tput-$TAG" "${ARGS[@]}" --batch-size "$B" --grad-accum "$A" "${COMMON[@]}" > "$O/$TAG.B$B.log" 2>&1; then
      ok=1; break
    fi
    if "$PY" -c "import json,sys; s={json.loads(l).get('step') for l in open(sys.argv[1]) if '\"tok_per_s\"' in l}; sys.exit(0 if {20,35} <= s else 1)" "$O/$TAG/log.jsonl" 2>/dev/null; then
      echo "[train_tput] $TAG exited after the probe window (see $O/$TAG.B$B.log); rate taken from steps 20-35"; ok=1; break; fi
    if grep -q -i "out of memory\|OutOfMemoryError" "$O/$TAG.B$B.log"; then echo "[train_tput] $TAG OOM at B=$B, next setting"; continue; fi
    echo "[train_tput] $TAG FAILED (see $O/$TAG.B$B.log)"; break
  done
  find "$O/$TAG" -name "*.pt" -delete 2>/dev/null
  if [ $ok != 1 ]; then rc_all=1; continue; fi
  "$PY" - "$O/$TAG" "$TAG" "$B" "$A" "$POLICY" "${EXPECT[$SHAPE]}" <<'PYCODE' || rc_all=1
import json, sys
out, tag, B, A, policy, expect = sys.argv[1:]
L = [json.loads(x) for x in open(out + '/log.jsonl') if '"tok_per_s"' in x]
a = [d for d in L if d['step'] == 20][0]
b = [d for d in L if d['step'] == 35][0]
r = (b['tokens'] - a['tokens']) / (b['t'] - a['t']) / 1000
params = None
for line in open(out + '.B%s.log' % B):
    if 'params=' in line:
        try: params = int(line.split('params=')[1].split()[0].replace(',', ''))
        except ValueError: pass
print('%s B=%s A=%s: %.1f ktok/s (steps 20->35); peak alloc %.1f GB; params %s (expected %s)' % (tag, B, A, r, b.get('mem_gb', 0), params, expect))
if params != int(expect):
    print('%s: PARAMETER COUNT %s differs from the expected %s; rate not recorded' % (tag, params, expect)); sys.exit(1)
json.dump({'tag': tag, 'policy': policy, 'batch_size': int(B), 'grad_accum': int(A), 'params': params, 'params_expected': int(expect),
           'ktok_s_20_35': r, 'peak_mem_gb': b.get('mem_gb'), 'gpu': open(out + '.gpu.txt').read().strip(),
           'note': 'every model with --compile-blocks --chunked-ce (symmetric); random token ids; steps 20-35 of 40'},
          open(out + '.rate.json', 'w'), indent=1)
PYCODE
done
exit $rc_all
