"""LoRA + GRPO training (TRL 0.18.1), configurable for controlled experiments.

Key ideas (see GUIDE.md):
  * one microbatch = one prompt group of --gens completions; --prompts-per-step groups per
    optimizer step (gradient accumulation) -> gens * prompts_per_step completions per step;
  * --max-new must match the inference budget (<=128 by the rules);
  * --probe lets you drop questions whose pass rate is 0 or 1 (zero-variance groups);
  * checkpoints every --save-every steps; rerun with --resume after a Colab disconnect.

Starter-equivalent run (for the "supplied GRPO baseline" row of the report):
    python baseline.py train --steps 150 --output runs/starter
Example improved run:
    python train.py --prompt steps --max-new 128 --targets attn --rank 7 --gens 8 \
        --prompts-per-step 4 --epochs 1 --lr 5e-5 --beta 0 --output runs/grpo_a
"""
import argparse, json, math, random, time
from pathlib import Path
from common import (load_base, lora_config, check_cap, upcast_trainable, get_prompt, read_rows,
                    parse_answer, INVALID, save_json)

LOG = {'path': None, 'calls': 0}


def make_reward(kind):
    def reward(completions, answer, shape=None, **kw):
        texts = [c[0]['content'] if isinstance(c, list) else c for c in completions]
        preds = [parse_answer(t) for t in texts]
        if kind == 'starter':      # 1.0 correct, 0.1 well-formatted but wrong, 0 invalid
            r = [1.0 if p == int(a) else 0.1 if p != INVALID else 0.0 for p, a in zip(preds, answer)]
        elif kind == 'binary':     # 1.0 correct, 0 otherwise (use after SFT fixed the format)
            r = [1.0 if p == int(a) else 0.0 for p, a in zip(preds, answer)]
        else:
            raise ValueError(kind)
        # per-shape logging for the report (training reward by question type)
        if LOG['path'] and shape is not None:
            LOG['calls'] += 1
            by = {}
            for s, p, a in zip(shape, preds, answer):
                d = by.setdefault(s, [0, 0, 0]); d[0] += 1; d[1] += (p == int(a)); d[2] += (p == INVALID)
            with open(LOG['path'], 'a') as f:
                f.write(json.dumps({'call': LOG['calls'], 'by_shape': by,
                                    'mean_chars': sum(map(len, texts)) / len(texts)}) + '\n')
        return r
    reward.__name__ = f'{kind}_reward'
    return reward


def build_dataset(a):
    from datasets import Dataset
    rows = read_rows(a.data)
    if a.probe:
        pr = {json.loads(l)['id']: json.loads(l)['pass_rate'] for l in open(a.probe)}
        before = len(rows)
        rows = [r for r in rows if a.min_pass <= pr.get(r['id'], 0.5) <= a.max_pass]
        print(f'probe filter [{a.min_pass}, {a.max_pass}]: kept {len(rows)}/{before} questions')
    if a.only_shapes:
        keep = set(a.only_shapes.split(',')); rows = [r for r in rows if r['shape'] in keep]
    msg = get_prompt(a.prompt)
    return Dataset.from_list([{'prompt': msg(r['expression']), 'answer': int(r['answer']),
                               'shape': r['shape'], 'difficulty': r['difficulty']} for r in rows])


def main(a):
    import torch
    from transformers import set_seed
    from peft import get_peft_model, PeftModel
    from trl import GRPOConfig, GRPOTrainer
    set_seed(a.seed); random.seed(a.seed)
    out = Path(a.output); out.mkdir(parents=True, exist_ok=True)
    model, tok, bf16, device = load_base()
    if a.init_adapter:   # continue training an SFT adapter (same LoRA shape as that adapter)
        model = PeftModel.from_pretrained(model, a.init_adapter, is_trainable=True)
        print(f'initialised from {a.init_adapter}; --targets/--rank are ignored')
    else:
        model = get_peft_model(model, lora_config(a.targets, a.rank, a.alpha, a.mlp_rank))
    upcast_trainable(model); n = check_cap(model)

    ds = build_dataset(a)
    steps = a.steps or math.ceil(len(ds) * a.epochs / a.prompts_per_step)
    print(f'{len(ds)} prompts, {a.prompts_per_step} prompts x {a.gens} completions per step, {steps} steps')
    LOG['path'] = str(out / 'reward_by_shape.jsonl')
    if not a.resume and Path(LOG['path']).exists(): Path(LOG['path']).unlink()

    cfg = GRPOConfig(
        output_dir=str(out / 'ckpt'), max_steps=steps,
        per_device_train_batch_size=a.gens, gradient_accumulation_steps=a.prompts_per_step,
        num_generations=a.gens, max_prompt_length=512, max_completion_length=a.max_new,
        learning_rate=a.lr, lr_scheduler_type='cosine' if a.cosine else 'linear', warmup_ratio=a.warmup,
        temperature=a.temperature, top_p=1.0, top_k=None, beta=a.beta, loss_type=a.loss_type,
        scale_rewards=not a.no_scale_rewards, mask_truncated_completions=a.mask_truncated,
        num_iterations=1, fp16=(device == 'cuda' and not bf16), bf16=bf16,
        gradient_checkpointing=(device == 'cuda'), gradient_checkpointing_kwargs={'use_reentrant': False},
        use_vllm=False, logging_steps=5, save_strategy='steps', save_steps=a.save_every, save_total_limit=2,
        report_to='none', remove_unused_columns=False, seed=a.seed, use_cpu=(device == 'cpu'))
    trainer = GRPOTrainer(model=model, args=cfg, processing_class=tok,
                          reward_funcs=make_reward(a.reward), train_dataset=ds)

    resume = a.resume and any((out / 'ckpt').glob('checkpoint-*'))
    t0 = time.monotonic()
    if device == 'cuda': torch.cuda.reset_peak_memory_stats()
    trainer.train(resume_from_checkpoint=True if resume else None)
    trainer.save_model(str(out / 'adapter')); tok.save_pretrained(str(out / 'adapter'))
    save_json(out / 'history.json', trainer.state.log_history)
    stats = {'stage': 'grpo', 'trainable_parameters': n, 'seconds_this_session': time.monotonic() - t0,
             'resumed': bool(resume), 'steps': steps, 'prompts': len(ds),
             'peak_allocated_gib': torch.cuda.max_memory_allocated() / 2**30 if device == 'cuda' else None,
             'gpu': torch.cuda.get_device_name() if device == 'cuda' else 'cpu', 'args': vars(a)}
    save_json(out / 'stats.json', stats); print(stats)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data', default='data/train.csv'); p.add_argument('--output', default='runs/grpo')
    p.add_argument('--prompt', default='steps'); p.add_argument('--max-new', type=int, default=128)
    p.add_argument('--targets', default='qv'); p.add_argument('--rank', type=int, default=8)
    p.add_argument('--alpha', type=int); p.add_argument('--mlp-rank', type=int)
    p.add_argument('--init-adapter', help='adapter dir from sft.py')
    p.add_argument('--gens', type=int, default=8, help='group size (completions per prompt)')
    p.add_argument('--prompts-per-step', type=int, default=4)
    p.add_argument('--steps', type=int, default=0, help='0 = derive from --epochs')
    p.add_argument('--epochs', type=float, default=1.0)
    p.add_argument('--lr', type=float, default=5e-5); p.add_argument('--warmup', type=float, default=0.03)
    p.add_argument('--cosine', action='store_true'); p.add_argument('--beta', type=float, default=0.0)
    p.add_argument('--temperature', type=float, default=1.0)
    p.add_argument('--loss-type', default='bnpo', choices=['grpo', 'bnpo', 'dr_grpo'])
    p.add_argument('--no-scale-rewards', action='store_true')
    p.add_argument('--mask-truncated', action='store_true')
    p.add_argument('--reward', default='starter', choices=['starter', 'binary'])
    p.add_argument('--probe', help='probe.jsonl to filter questions by pass rate')
    p.add_argument('--min-pass', type=float, default=0.0); p.add_argument('--max-pass', type=float, default=1.0)
    p.add_argument('--only-shapes', help='comma list, e.g. mul_sub,add_mul')
    p.add_argument('--save-every', type=int, default=50); p.add_argument('--resume', action='store_true')
    p.add_argument('--seed', type=int, default=42)
    main(p.parse_args())
