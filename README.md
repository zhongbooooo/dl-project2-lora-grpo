# Arithmetic Reasoning with LoRA + GRPO (Qwen2.5-0.5B-Instruct)

NYU CS-GY 6953 Deep Learning, Fall 2026, Project 2.

We adapt **Qwen2.5-0.5B-Instruct** (weights frozen) to integer arithmetic with
**LoRA (955,392 trainable parameters, < 1M)**, a short **SFT warm start** on the
provided training questions, and **GRPO** with verifiable rewards.

## Results (validation, 300 questions)

| Model | Optimizer | Greedy acc. | Easy | Medium | Hard | Sampled pass rate (T=1, k=16) | `a*b-c` sampled | Kaggle public |
|---|---|---|---|---|---|---|---|---|
| Frozen base, starter prompt, 64 tok | – (no training) | 46.7% | 95% | 42% | 3% | 0.261 | 0.000 | |
| Supplied GRPO baseline (starter) | AdamW | 46.7% | 96% | 42% | 2% | 0.381 | 0.001 | |
| Frozen base, `steps` prompt, 128 tok | – (no training) | 36.3% | 0% | 43% | 66% | 0.089 | 0.043 | |
| GRPO only (no SFT) | AdamW | 94.7% | 100% | 99% | 85% | 0.928 | 0.624 | |
| SFT only | AdamW | 99.3% | 100% | 100% | 98% | 0.979 | 0.909 | 97.8% |
| **SFT + GRPO (final, `adapters/main`)** | AdamW | **99.0%** | 100% | 100% | 97% | **0.985** | **0.936** | 98.3% |
| SFT + GRPO, seed 2 (`adapters/main_s2`) | AdamW | 99.3% | 100% | 99% | 99% | 0.985 | 0.950 | 97.8% |
| SFT + GRPO + hard-set refresh (`adapters/main3`) | AdamW | 99.3% | 100% | 100% | 98% | 0.986 | 0.941 | 97.8% |
| SFT + GRPO, lr 5e-5, 8 epochs (`adapters/main2`) | AdamW | 99.0% | 100% | 99% | 98% | 0.982 | 0.936 | 98.3% |
| SFT only, `steps_detail` prompt | AdamW | 97.7% | 98% | 100% | 95% | 0.943 | 0.752 | |
| SFT + GRPO, `steps_detail` prompt | AdamW | 98.3% | 98% | 100% | 97% | 0.977 | 0.924 | 97.7% |
| SFT + GRPO, groups of 16 (16 answers x 4 questions per step, 4 epochs) | AdamW | 99.0% | 100% | 100% | 97% | 0.985 | 0.935 | 97.7% |
| SFT only, SGD (lr 0.03) | SGD (momentum 0.9) | 98.7% | 100% | 99% | 97% | 0.975 | 0.906 | |
| SFT + GRPO, SGD (SFT lr 0.03, GRPO lr 0.003) | SGD (momentum 0.9) | 99.0% | 100% | 99% | 98% | 0.980 | 0.922 | 98.3% |

Sampled pass rates are stochastic estimates (no fixed sampling seed); differences below ~0.01 are within noise.
Greedy outputs can differ by about one question between an L4 (BF16) and a T4 (FP16). The `main_s2` validation predictions were regenerated on a T4 (99.3%; the original L4 run gave 99.0%).

**Kaggle public leaderboard** (180 questions; one question = 0.56%): main 0.98333, main2 0.98333,
main3 0.97778, main_s2 0.97778, SFT only (reference, not selected) 0.97778.
**Final selected submissions: `main` and `main2`** (both SFT + GRPO; GRPO is required).

## Compute (single GPU)

| Run | Stage | GPU | Time | Peak allocated memory |
|---|---|---|---|---|
| Supplied GRPO baseline (starter) | GRPO, 150 steps | NVIDIA L4 | 4.5 min | 1.2 GiB |
| SFT warm start (`sft`) | SFT, 2 epochs | NVIDIA L4 | 2.1 min | 13.0 GiB |
| SFT, finer traces (`sft_v2`, ablation) | SFT, 2 epochs | NVIDIA L4 | 2.4 min | 14.3 GiB |
| **SFT + GRPO (`main`)** | GRPO, 150 steps | NVIDIA L4 | **15.6 min** | **1.9 GiB** |
| SFT + GRPO, lr 5e-5, 8 epochs (`main2`) | GRPO, 300 steps | NVIDIA L4 | 30.7 min | 2.0 GiB |
| GRPO only (`grpo_only`) | GRPO, 450 steps | NVIDIA L4 | 34.2 min | 2.8 GiB |
| SFT + GRPO, seed 2 (`main_s2`) | GRPO, 150 steps | NVIDIA L4 | ≈16 min (same config as `main`)* | 2.0 GiB |
| Hard-set refresh (`main3`) | GRPO from `main` | NVIDIA L4 | not recorded* | 1.9 GiB |

\*The `stats.json` of these two runs was overwritten when the notebook cell was re-run later with
`--resume` on a T4 after training had already finished; the original L4 timing was not kept.
Times exclude the probe passes (≈2 min per 300 questions with k=8 on an L4).
Full per-difficulty / per-shape tables: `results/summary.json`; figures: `results/figs/`.

## Method summary

1. **Prompt** (`common.py`, `steps`): a fixed template with one worked example; it depends
   only on the expression (never on id or difficulty). Max 128 new tokens.
2. **SFT warm start** (`sft.py`, `traces.py`): LoRA on all attention projections (r=4) and
   MLP projections (r=1). Short step-by-step traces are built from `train.csv` only, and each
   is checked against the provided label with the official parser. Completion-only loss,
   2 epochs, lr 2e-4.
3. **Probe** (`probe.py`): 8 samples per training question; questions solved 8/8 give zero
   GRPO advantage and are dropped (~150 of 1,800 kept).
4. **GRPO** (`train.py`, TRL 0.18.1): continue the SFT adapter; group size 8, 4 prompts/step,
   beta=0, lr 2e-5, 4 epochs over the kept questions, starter reward (1 / 0.1 / 0).
5. **Inference** (`predict.py`): one greedy completion, ≤128 new tokens, starter parser
   `reward.parse_answer`. No tools, sampling, reranking, or ensembling.
6. **Hard-set refresh (`main3`, extension)**: probe the training set again
   with the `main` adapter, then continue GRPO from `main` for 2 epochs (lr 2e-5) on the
   questions it still misses at least once in 8 samples.

## Reproduce

```bash
pip install -r requirements.txt
# put train.csv, validation.csv, test.csv, sample_submission.csv from the course in data/

# exact submissions from the released adapters (selected: main and main2)
python predict.py --adapter adapters/main  --prompt steps --max-new 128 --data data/test.csv --output submission_main.csv
python predict.py --adapter adapters/main2 --prompt steps --max-new 128 --data data/test.csv --output submission_main2.csv

# full training pipeline
bash scripts/reproduce_final.sh
```

`notebooks/run_t4.ipynb` runs everything on Colab (tested on NVIDIA L4; T4 works with FP16).

## Repository layout

| Path | Content |
|---|---|
| `reward.py`, `baseline.py` | Unmodified starter kit (parser, reward, supplied baseline) |
| `common.py` | Prompts, model loading, LoRA config, 1M-parameter check |
| `traces.py`, `sft.py` | SFT data (training set only) and SFT training |
| `probe.py` | Per-question sampled pass rates |
| `train.py` | Configurable LoRA + GRPO with checkpoint/resume |
| `predict.py` | **Exact inference script** used for the submission |
| `analyze.py`, `count_params.py` | Error analysis, reward curves, parameter counts |
| `adapters/` | LoRA adapters: `main` and `main2` (selected submissions), `main3`, `main_s2`, `sft` |
| `submissions/` | Submitted CSV files |
| `results/` | Run statistics (time, peak memory, GPU), training logs, predictions, figures |
