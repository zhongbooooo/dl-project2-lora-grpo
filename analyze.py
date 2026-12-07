"""Error analysis and report figures.

  python analyze.py preds/base_val.jsonl preds/starter_val.jsonl preds/final_val.jsonl
      -> accuracy table by difficulty and by shape, error categories, example failures
  python analyze.py --curves runs/starter runs/final --out figs/reward.png
      -> training reward curves (mean reward per logged step), one line per run

Error categories for a wrong answer:
  truncated : hit the token limit before a valid FINAL line (budget problem)
  format    : stopped by itself but FINAL line missing/duplicated/malformed
  arithmetic: valid FINAL line, wrong number
"""
import argparse, json
from collections import defaultdict
from pathlib import Path

INVALID = -999999
SHAPE_ORDER = ['add', 'sub', 'mul', 'add_mul', 'paren_mul', 'mul_sub']


def load(path):
    return [json.loads(l) for l in open(path)]


def category(t):
    if t['prediction'] == t['gold']: return 'correct'
    if t['prediction'] != INVALID: return 'arithmetic'
    return 'truncated' if t.get('hit_limit') else 'format'


def summarize(path, show=3):
    T = load(path); name = Path(path).stem
    acc = lambda xs: sum(category(t) == 'correct' for t in xs) / max(len(xs), 1)
    print(f'\n=== {name}  overall {acc(T):.1%}  (n={len(T)})')
    for key, order in (('difficulty', ['easy', 'medium', 'hard']), ('shape', SHAPE_ORDER)):
        print('  ' + '  '.join(f'{g}={acc([t for t in T if t[key] == g]):.1%}' for g in order if any(t[key] == g for t in T)))
    cats = defaultdict(int)
    for t in T: cats[category(t)] += 1
    print('  categories: ' + ', '.join(f'{k} {v}' for k, v in sorted(cats.items())))
    print(f"  mean new tokens: {sum(t.get('new_tokens', 0) for t in T) / len(T):.1f}")
    for c in ('arithmetic', 'truncated', 'format'):
        ex = [t for t in T if category(t) == c][:show]
        for t in ex:
            print(f"  -- {c}: {t['expression']} = {t['gold']}  (pred {t['prediction']})\n     " + t['completion'].strip().replace('\n', '\n     '))
    return {'name': name, 'overall': acc(T),
            **{d: acc([t for t in T if t['difficulty'] == d]) for d in ['easy', 'medium', 'hard']},
            **{s: acc([t for t in T if t['shape'] == s]) for s in SHAPE_ORDER}, **dict(cats)}


def curves(run_dirs, out):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 3.6))
    for d in run_dirs:
        h = json.loads((Path(d) / 'history.json').read_text())
        pts = [(r['step'], r['reward']) for r in h if 'reward' in r]
        if pts:
            x, y = zip(*pts); ax.plot(x, y, label=Path(d).name)
    ax.set_xlabel('optimizer step'); ax.set_ylabel('mean sampled reward'); ax.grid(alpha=.3); ax.legend()
    fig.tight_layout(); Path(out).parent.mkdir(parents=True, exist_ok=True); fig.savefig(out, dpi=200)
    print('saved', out)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('files', nargs='*'); p.add_argument('--curves', nargs='*')
    p.add_argument('--out', default='figs/reward.png'); p.add_argument('--show', type=int, default=3)
    p.add_argument('--table', default='preds/summary.json')
    a = p.parse_args()
    if a.curves: curves(a.curves, a.out)
    if a.files:
        rows = [summarize(f, a.show) for f in a.files]
        Path(a.table).parent.mkdir(parents=True, exist_ok=True); Path(a.table).write_text(json.dumps(rows, indent=2))
        print('\n' + 'run'.ljust(24) + ''.join(k.rjust(10) for k in ['overall', 'easy', 'medium', 'hard'] + SHAPE_ORDER))
        for r in rows:
            print(r['name'][:24].ljust(24) + ''.join(f"{r[k]:10.1%}" for k in ['overall', 'easy', 'medium', 'hard'] + SHAPE_ORDER))
