"""Deterministic inference = the exact script used for the Kaggle submission.

One greedy completion per question, at most --max-new (<=128) new tokens, fixed prompt
template, the starter parser (reward.parse_answer). No sampling, no reranking, no tools.

    python predict.py --adapter runs/final/adapter --prompt steps --data data/validation.csv --output preds/final_val.csv
    python predict.py --adapter runs/final/adapter --prompt steps --data data/test.csv --output submission.csv
"""
import argparse, csv, json
from pathlib import Path
from common import load_base, read_rows, get_prompt, parse_answer, INVALID


def main(a):
    import torch
    from peft import PeftModel
    assert a.max_new <= 128, 'competition rule: at most 128 new tokens'
    model, tok, _, device = load_base()
    if a.adapter:
        model = PeftModel.from_pretrained(model, str(a.adapter))
    model.eval(); model.config.use_cache = True
    rows = read_rows(a.data)[: a.limit or None]
    msg = get_prompt(a.prompt)
    preds, traces = [], []
    for i in range(0, len(rows), a.batch):
        batch = rows[i:i + a.batch]
        prompts = [tok.apply_chat_template(msg(r['expression']), tokenize=False, add_generation_prompt=True) for r in batch]
        inputs = tok(prompts, padding=True, add_special_tokens=False, return_tensors='pt', return_token_type_ids=False).to(device)
        with torch.inference_mode():
            ids = model.generate(**inputs, max_new_tokens=a.max_new, do_sample=False,
                                 pad_token_id=tok.pad_token_id, use_cache=True)
        gen = ids[:, inputs['input_ids'].shape[1]:]
        texts = tok.batch_decode(gen, skip_special_tokens=True)
        for r, t, g in zip(batch, texts, gen):
            n_tok = int((g != tok.pad_token_id).sum())
            pred = parse_answer(t)
            preds.append({'id': r['id'], 'answer': pred})
            traces.append({'id': r['id'], 'expression': r['expression'], 'shape': r['shape'],
                           'difficulty': r['difficulty'], 'completion': t, 'prediction': pred,
                           'gold': int(r['answer']) if 'answer' in r else None,
                           'new_tokens': n_tok, 'hit_limit': n_tok >= a.max_new})
    out = Path(a.output); out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['id', 'answer']); w.writeheader(); w.writerows(preds)
    out.with_suffix('.jsonl').write_text(''.join(json.dumps(t) + '\n' for t in traces))
    if rows and 'answer' in rows[0]:
        for key in ('difficulty', 'shape'):
            groups = sorted({t[key] for t in traces})
            print(' | '.join(f"{g}: {sum(t['prediction'] == t['gold'] for t in traces if t[key] == g) / sum(t[key] == g for t in traces):.1%}" for g in groups))
        acc = sum(t['prediction'] == t['gold'] for t in traces) / len(traces)
        print(f'OVERALL accuracy: {acc:.2%} (n={len(traces)})')
    print(f'invalid answers: {sum(p["answer"] == INVALID for p in preds)}; saved {len(preds)} predictions to {out}')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data', type=Path, default=Path('data/validation.csv')); p.add_argument('--adapter', type=Path)
    p.add_argument('--prompt', default='steps'); p.add_argument('--max-new', type=int, default=128)
    p.add_argument('--output', type=Path, default=Path('preds/predictions.csv'))
    p.add_argument('--batch', type=int, default=32); p.add_argument('--limit', type=int, default=0)
    main(p.parse_args())
