"""Optional SFT warm start of a LoRA adapter (training data only).

Loss is computed only on the assistant completion (prompt tokens are masked with -100).
The resulting adapter is then passed to train.py --init-adapter for GRPO, and the report
must show SFT-only and SFT+GRPO results separately.

    python sft.py --prompt steps --source synthetic --targets all --rank 4 --mlp-rank 1 \
                  --epochs 2 --output runs/sft_synth
"""
import argparse, json, random, time
from pathlib import Path
from common import load_base, lora_config, check_cap, upcast_trainable, get_prompt, save_json
from traces import build_sft_examples


def main(a):
    import torch
    from transformers import Trainer, TrainingArguments, set_seed
    from peft import get_peft_model
    set_seed(a.seed); random.seed(a.seed)
    model, tok, bf16, device = load_base()
    model = get_peft_model(model, lora_config(a.targets, a.rank, a.alpha, a.mlp_rank))
    upcast_trainable(model); n = check_cap(model)
    msg = get_prompt(a.prompt)

    ex = build_sft_examples(a.data, a.source, a.probe, a.max_per_q, a.style)
    if a.limit: random.shuffle(ex); ex = ex[:a.limit]
    print(f'{len(ex)} SFT examples from source={a.source}')
    feats = []
    for e in ex:
        prompt = tok.apply_chat_template(msg(e['expression']), tokenize=False, add_generation_prompt=True)
        p_ids = tok(prompt, add_special_tokens=False)['input_ids']
        c_ids = tok(e['completion'] + tok.eos_token, add_special_tokens=False)['input_ids']
        feats.append({'input_ids': p_ids + c_ids, 'labels': [-100] * len(p_ids) + c_ids})

    def collate(batch):
        L = max(len(b['input_ids']) for b in batch)
        pad = tok.pad_token_id
        ids = torch.tensor([[pad] * (L - len(b['input_ids'])) + b['input_ids'] for b in batch])
        lab = torch.tensor([[-100] * (L - len(b['labels'])) + b['labels'] for b in batch])
        att = torch.tensor([[0] * (L - len(b['input_ids'])) + [1] * len(b['input_ids']) for b in batch])
        return {'input_ids': ids, 'labels': lab, 'attention_mask': att}

    out = Path(a.output)
    args = TrainingArguments(output_dir=str(out / 'trainer'), num_train_epochs=a.epochs,
                             per_device_train_batch_size=a.batch, gradient_accumulation_steps=1,
                             learning_rate=a.lr, lr_scheduler_type='cosine', warmup_ratio=0.05,
                             logging_steps=10, save_strategy='no', report_to='none', seed=a.seed,
                             fp16=(device == 'cuda' and not bf16), bf16=bf16, remove_unused_columns=False,
                             use_cpu=(device == 'cpu'))
    trainer = Trainer(model=model, args=args, train_dataset=feats, data_collator=collate)
    t0 = time.monotonic()
    if device == 'cuda': torch.cuda.reset_peak_memory_stats()
    trainer.train()
    model.save_pretrained(str(out / 'adapter')); tok.save_pretrained(str(out / 'adapter'))
    save_json(out / 'history.json', trainer.state.log_history)
    stats = {'stage': 'sft', 'trainable_parameters': n, 'seconds': time.monotonic() - t0, 'examples': len(ex),
             'peak_allocated_gib': torch.cuda.max_memory_allocated() / 2**30 if device == 'cuda' else None,
             'gpu': torch.cuda.get_device_name() if device == 'cuda' else 'cpu', 'args': vars(a)}
    save_json(out / 'stats.json', stats); print(stats)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data', default='data/train.csv'); p.add_argument('--output', default='runs/sft')
    p.add_argument('--prompt', default='steps'); p.add_argument('--source', default='synthetic', choices=['synthetic', 'selfgen'])
    p.add_argument('--probe', help='probe.jsonl for --source selfgen'); p.add_argument('--max-per-q', type=int, default=1)
    p.add_argument('--style', default='v1', choices=['v1', 'v2'])
    p.add_argument('--targets', default='qv'); p.add_argument('--rank', type=int, default=8)
    p.add_argument('--alpha', type=int); p.add_argument('--mlp-rank', type=int)
    p.add_argument('--epochs', type=float, default=2); p.add_argument('--batch', type=int, default=16)
    p.add_argument('--lr', type=float, default=2e-4); p.add_argument('--limit', type=int, default=0)
    p.add_argument('--seed', type=int, default=42)
    a = p.parse_args(); a.output = str(a.output); main(a)
