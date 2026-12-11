#!/usr/bin/env bash
# Full pipeline for the final model (adapters/main). Data files go in data/.
set -e
# 1. SFT warm start (training data only)
python sft.py --prompt steps --source synthetic --style v1 --targets all --rank 4 --mlp-rank 1 \
    --epochs 2 --output runs/sft
# 2. Probe pass rates on the training set with the SFT adapter
python probe.py --adapter runs/sft/adapter --prompt steps --k 8 --output runs/probe_sft.jsonl
# 3. GRPO on questions not always solved
python train.py --init-adapter runs/sft/adapter --prompt steps --max-new 128 \
    --probe runs/probe_sft.jsonl --max-pass 0.875 --gens 8 --prompts-per-step 4 \
    --epochs 4 --lr 2e-5 --beta 0 --reward starter --save-every 25 --output runs/main
# 4. Validation and test predictions
python predict.py --adapter runs/main/adapter --prompt steps --data data/validation.csv --output preds/main.csv
python predict.py --adapter runs/main/adapter --prompt steps --data data/test.csv --output submission.csv
# 5. Second selected submission (main3): refresh the hard set with main, continue GRPO
python probe.py --adapter runs/main/adapter --prompt steps --k 8 --output runs/probe_main_train.jsonl
python train.py --init-adapter runs/main/adapter --prompt steps --max-new 128 \
    --probe runs/probe_main_train.jsonl --max-pass 0.875 --gens 8 --prompts-per-step 4 \
    --epochs 2 --lr 2e-5 --beta 0 --reward starter --save-every 25 --output runs/main3
python predict.py --adapter runs/main3/adapter --prompt steps --data data/test.csv --output submission_main3.csv
