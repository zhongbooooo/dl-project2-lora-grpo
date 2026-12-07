"""Sample k completions per TRAINING question and record the pass rate.

Uses:
  1. Curriculum / filtering for GRPO: questions the model always solves (pass=1) or never
     solves (pass=0) give zero GRPO gradient, because every completion in the group has the
     same reward. train.py --probe can drop or down-weight them.
  2. Self-generated SFT data: the correct completions are saved (traces.py --source selfgen).

    python probe.py --prompt steps --k 8 --output runs/probe_base.jsonl
"""
import argparse, json, time
from pathlib import Path
from common import load_base, read_rows, get_prompt, parse_answer


def main(a):
    import torch
    from peft import PeftModel
    model, tok, _, device = load_base()
    if a.adapter:
        model = PeftModel.from_pretrained(model, a.adapter)
    model.eval()
    rows = read_rows(a.data)[: a.limit or None]
    msg = get_prompt(a.prompt)
    out = Path(a.output); out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic(); stats = {}
    with out.open('w') as f:
        for i in range(0, len(rows), a.batch):
            batch = rows[i:i + a.batch]
            prompts = [tok.apply_chat_template(msg(r['expression']), tokenize=False, add_generation_prompt=True) for r in batch]
            inp = tok(prompts, padding=True, add_special_tokens=False, return_tensors='pt', return_token_type_ids=False).to(device)
            with torch.inference_mode():
                ids = model.generate(**inp, max_new_tokens=a.max_new, do_sample=True, temperature=a.temperature,
                                     top_p=1.0, top_k=0, num_return_sequences=a.k, pad_token_id=tok.pad_token_id)
            texts = tok.batch_decode(ids[:, inp['input_ids'].shape[1]:], skip_special_tokens=True)
            for j, r in enumerate(batch):
                comps = texts[j * a.k:(j + 1) * a.k]
                ok = [c for c in comps if parse_answer(c) == int(r['answer'])]
                rec = {'id': r['id'], 'shape': r['shape'], 'difficulty': r['difficulty'],
                       'pass_rate': len(ok) / a.k, 'correct': ok}
                f.write(json.dumps(rec) + '\n')
                stats.setdefault(r['shape'], []).append(rec['pass_rate'])
            print(f'{min(i + a.batch, len(rows))}/{len(rows)} questions, {time.monotonic() - t0:.0f}s', flush=True)
    print('\nmean pass rate by shape (fraction always-solved / never-solved):')
    for s, v in sorted(stats.items()):
        print(f'  {s:10s} {sum(v) / len(v):.2f}   all-correct {sum(x == 1 for x in v) / len(v):.2f}   all-wrong {sum(x == 0 for x in v) / len(v):.2f}')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data', default='data/train.csv'); p.add_argument('--adapter')
    p.add_argument('--prompt', default='steps'); p.add_argument('--k', type=int, default=8)
    p.add_argument('--max-new', type=int, default=128); p.add_argument('--temperature', type=float, default=1.0)
    p.add_argument('--batch', type=int, default=16); p.add_argument('--limit', type=int, default=0)
    p.add_argument('--output', default='runs/probe.jsonl')
    main(p.parse_args())
