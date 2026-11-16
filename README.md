# ESSH

Elastic Selective Spectral Hybrids for Train-Once, Export-Many Budgeted Inference

Dachuan Song, Chuchu Chen, Xuan Wang

[Paper](https://arxiv.org/abs/2609.32486) · [Usage](#usage) · [Citation](#citation)

## Overview

Deploying a language model under different computing and latency budgets calls for compact models with different quality–cost trade-offs. Elastic spectral state space models provide ordered and temporally decomposed channels that can be truncated, but they are associated with linear time-invariant filters that cannot selectively preserve relevant past information or forget irrelevant information as the context evolves.

The Elastic Selective Spectral Hybrid (ESSH) realizes each Hankel spectral channel as an independent recurrent unit using fitted damped rotation modes. It also features an input-dependent decay and write/read gates that make temporal retention and state update input-dependent while preserving channel-wise truncation and a structured recurrence for efficient execution. ESSH combines these selective spectral mixers with sliding-window attention and jointly trains multiple capacities by reducing spectral-channel count and feed-forward width at different rates through a two-rate capacity map with full-model distillation. The resulting models support chunked parallel training and fused recurrent decoding while avoiding computation for discarded channels.

<p align="center">
  <img src="assets/overview.png" alt="Overview of ESSH" width="100%">
</p>

**Overview of ESSH and its elastic axes.** (A) The hybrid backbone combines spectral mixers with three sliding-window attention layers. (B) At tier T, the input produces channel values and token-dependent clock and write/read controls. Each retained spectral channel updates its m recurrent modes; channels k > K_T are removed before the outputs are aggregated. (C) MatFormer varies feed-forward width, MatMamba varies mixer inner width, while ESSH varies both spectral-channel count and feed-forward width.

## Results

- A single 1.53B training run yields ten deployable models from 0.47B to 1.53B parameters. The 1.53B ESSH model achieves a seven-task mean of 55.03%, within 0.4 points of the published Transformer++ reference and within 2.6 points of the strongest published model at this size.
- The 0.828B ESSH-T4 export retains a seven-task mean of 50.72% with 45.9% fewer parameters, while ESSH-T7 reaches 53.01% at 1.168B parameters.
- At the 370M scale, the 214.5M ESSH-T5 matches full MatMamba's PPL of 16.98 with 42.0% fewer parameters. Producing four ESSH sizes costs an estimated 53.9 A100-hours, 46.9% less than the 101.4 A100-hours of four independent Transformer++ runs.
- At matched parameter counts, full-capacity ESSH has the lowest measured decode latency on B300 at batch sizes 1, 16, 128 and 512. The speedups are 1.12–1.45× over Mamba-2, 1.2–1.6× over Mamba-3 SISO/MIMO and 1.2–6.6× over Transformer++.
- At a 2K context, the 1.53B model uses 53.61 MB of recurrent state plus KV cache per sequence, compared with 469.99 MB for Transformer++. At 128K tokens on B300, ESSH processes 113.6 ktok/s compared with 26.0 ktok/s for Transformer++.

<p align="center">
  <img src="assets/frontier_370m.png" alt="Quality and training cost at the 370M scale" width="100%">
</p>

**Quality and training cost at the 370M scale.** ESSH, MatFormer and MatMamba are train-once families; each Transformer++ model in (b) is trained independently. (a) PPL versus model size; (b) seven-task accuracy against independently trained Transformer++; (c) estimated A100-hours to obtain four sizes from four Transformer++ runs or one shared 371M ESSH run; (d) PPL at longer contexts.

<p align="center">
  <img src="assets/b300_deployment.png" alt="B300 deployment at matched parameter counts" width="100%">
</p>

**B300 deployment at matched full-model parameter counts (1.526B–1.536B)**, with torch.compile for every model and CUDA graphs for decoding. (a) Decode throughput; (b) batch-one latency; (c) state+KV per sequence; (d) batch-one prefill. Decode uses a 2K context, and compact ESSH tiers use their sizes.

## Usage

### Installation

```bash
pip install -r requirements.txt
export ESSH_DATA_GPT2_30B=/path/fineweb_edu_gpt2_30b   # 370M pretraining and validation
export ESSH_DATA_GPT2=/path/fineweb_edu_gpt2_5b        # 370M refinement
export ESSH_DATA_LLAMA=/path/fineweb_edu_llama31_100b  # 1.5B
```

Versions used: PyTorch 2.11, Triton 3.6.0, `mamba_ssm` commit e9594ce1, `flash-linear-attention` 0.5.2. On Blackwell GPUs, and on H100/H200 with torch 2.11, run `cp bench/sm100_sdpa_shim.py bench/sitecustomize.py` and put `bench/` first on `PYTHONPATH`.

### Data

```bash
# FineWeb-Edu parquet files (HuggingFaceFW/fineweb-edu), read in name order
python data/prepare_fineweb_gpt2.py --source <sample/100BT files 000_00000 to 003_00009> --out $ESSH_DATA_GPT2_30B --train-tokens 30000100000 --val-tokens 2000000 --heldout-docs 2048
python data/prepare_fineweb_gpt2.py --source <sample/10BT> --out $ESSH_DATA_GPT2 --train-tokens 5000100000 --val-tokens 2000000 --heldout-docs 2048
# Llama-3.1 stream: two halves tokenized separately, then concatenated (validation from half 0)
python data/prepare_fineweb_llama31.py --source <sample/100BT files 000_00000 to 006_00009> --out llama_half0 --train-tokens 100000000000 --val-tokens 4000000 --heldout-docs 4096
python data/prepare_fineweb_llama31.py --source <sample/100BT files 007_00000 to 013_00009> --out llama_half1 --train-tokens 100000000000 --val-tokens 200000 --heldout-docs 2048
python data/merge_llama31_halves.py llama_half0 llama_half1 $ESSH_DATA_LLAMA
```

### Training, refinement and export

```bash
bash scripts/train_essh_370m_7b4.sh     # 370M, 7.4B tokens, 4 GPUs
bash scripts/train_essh_1p5b_100b.sh    # 1.5B, 100B tokens, 8 GPUs
python refine/shared_refinement.py --ckpt runs/train_essh_370m_7b4_s197/final.pt --out runs/train_essh_370m_7b4_s197_sr --objective tv --lam 5 --lr 6e-5 --steps 2060 --data-dir $ESSH_DATA_GPT2
torchrun --standalone --nproc_per_node=8 refine/shared_refinement.py --ckpt runs/train_essh_1p5b_100b_s197/final.pt --out runs/train_essh_1p5b_100b_s197_sr --objective tv --lam 5 --lr 6e-5 --steps 4120 --batch-size 4 --grad-accum 16 --seq-len 2048 --seed 197 --data-dir $ESSH_DATA_LLAMA --ks 2 4 7 10
# ten standalone exports (T1 to T10 are capacities 2, 4, 7, 10, 13, 17, 20, 24, 28, 32)
python essh/export_tiers.py runs/train_essh_370m_7b4_s197_sr/final.pt --out results/export_370m.json --save-k 2,4,7,10,13,17,20,24,28,32 --save-dir exports/essh_370m
```

### Evaluation

```bash
# perplexity at every capacity (16 x 8 x 2048 validation tokens)
ESSH_ROOT=. python eval/eval_ppl_frontier.py --extra essh_370m=runs/train_essh_370m_7b4_s197_sr/final.pt --args-from train_essh_370m_7b4_s197 --out results/frontier
ESSH_ROOT=. python eval/eval_ppl_frontier.py --extra essh_1p5b=runs/train_essh_1p5b_100b_s197_sr/final.pt --args-from train_essh_1p5b_100b_s197 --out results/frontier
# seven zero-shot tasks
python eval/eval_downstream_tasks.py runs/train_essh_1p5b_100b_s197_sr/final.pt --capacity 20 --batch-size 8 --out results/lm7_1p5b_K20.json
# decoding latency of the five 1.53B models under one compile and CUDA-graph policy
for S in 1 2 3; do python bench/sym/runners/bench_sym.py --device B300 --session $S --out bench/sym/results/B300/decode/sym_session$S.json --batches 1,16,128,512 --policies compiled; done
python bench/sym/aggregate.py
```

### Files

| Path | Contents |
| --- | --- |
| `essh/selective_spectral_v2.py` | Selective spectral mixer |
| `essh/block_v2.py` | Hybrid stack and two-rate capacity map |
| `essh/ms_ssd/` | Chunked scan kernels and their tests |
| `essh/export_tiers.py` | Standalone export and equivalence check |
| `train/train_lm.py` | Capacity-mixed training with full-model distillation |
| `refine/shared_refinement.py` | Shared refinement |
| `bench/decode_fused.py` | Fused recurrent decoder |
| `bench/sym/` | Decode and prefill benchmarks |
| `eval/` | Perplexity and zero-shot evaluation |

## Citation

```bibtex
@misc{song2026elasticselectivespectral,
  title={Elastic Selective Spectral Hybrids for Train-Once, Export-Many Budgeted Inference},
  author={Dachuan Song and Chuchu Chen and Xuan Wang},
  year={2026},
  eprint={2609.32486},
  archivePrefix={arXiv},
  primaryClass={cs.LG},
  url={https://arxiv.org/abs/2609.32486},
}
```

## Disclaimer

This repository is a research implementation released under the [Apache License 2.0](LICENSE) and is provided "as is", without warranty of any kind. Model weights and datasets are not included.
