"""Reasoning traces for the optional SFT warm start (TRAINING DATA ONLY).

synthetic: short step-by-step traces built from train.csv expressions, each checked against the
official train.csv answer. selfgen: the model's own correct samples from probe.py.
Nothing here is used at inference time.
"""
import argparse, json
from common import read_rows, shape_of


def _tens_lines(a, t, style):
    """a * t where t is a multiple of 10. v2: first a * (t/10), then append the zero."""
    if style == 'v2':
        return [f'{a} * {t // 10} = {a * (t // 10)}', f'{a} * {t} = {a * t}']
    return [f'{a} * {t} = {a * t}']


def _mul_lines(a, b, style='v1'):
    """a * b where b may be two-digit: split b into tens and ones (matches STEPS prompt)."""
    if b < 10:
        return [f'{a} * {b} = {a * b}'], a * b
    if b % 10 == 0:
        return _tens_lines(a, b, style), a * b
    tens, ones = b - b % 10, b % 10
    lines = _tens_lines(a, tens, style) + [f'{a} * {ones} = {a * ones}',
                                           f'{a * tens} + {a * ones} = {a * b}']
    return lines, a * b


def _sub_lines(p, c, style='v1'):
    """p - c with a two-digit c. v2: subtract the tens, then the ones (one borrow at a time)."""
    if style == 'v2' and c >= 10 and c % 10:
        t = c - c % 10
        return [f'{p} - {t} = {p - t}', f'{p - t} - {c % 10} = {p - c}']
    return [f'{p} - {c} = {p - c}']


def synthetic_trace(expression, style='v1'):
    shape, n = shape_of(expression)
    if shape == 'add':
        lines, r = [f'{n[0]} + {n[1]} = {n[0] + n[1]}'], n[0] + n[1]
    elif shape == 'sub':
        lines, r = [f'{n[0]} - {n[1]} = {n[0] - n[1]}'], n[0] - n[1]
    elif shape == 'mul':
        lines, r = _mul_lines(n[0], n[1], style)
    elif shape == 'add_mul':
        p = n[1] * n[2]
        lines, r = [f'{n[1]} * {n[2]} = {p}', f'{n[0]} + {p} = {n[0] + p}'], n[0] + p
    elif shape == 'paren_mul':
        d = n[0] - n[1]
        lines, r = [f'{n[0]} - {n[1]} = {d}', f'{d} * {n[2]} = {d * n[2]}'], d * n[2]
    elif shape == 'mul_sub':
        lines, p = _mul_lines(n[0], n[1], style)
        lines += _sub_lines(p, n[2], style); r = p - n[2]
    else:
        raise ValueError(f'unknown expression shape: {expression}')
    return '\n'.join(lines + [f'FINAL: {r}']), r


def build_sft_examples(train_csv, source='synthetic', probe_file=None, max_per_q=1, style='v1'):
    rows = read_rows(train_csv)
    out = []
    if source == 'synthetic':
        for r in rows:
            text, val = synthetic_trace(r['expression'], style)
            assert val == int(r['answer']), (r, text)   # verified against the given label
            out.append({'expression': r['expression'], 'completion': text, 'shape': r['shape']})
    elif source == 'selfgen':
        by_id = {r['id']: r for r in rows}
        for line in open(probe_file):
            rec = json.loads(line)
            for c in sorted(set(rec['correct']), key=len)[:max_per_q]:
                out.append({'expression': by_id[rec['id']]['expression'], 'completion': c.strip(),
                            'shape': by_id[rec['id']]['shape']})
    else:
        raise ValueError(source)
    return out


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--data', default='data/train.csv')
    p.add_argument('--show', type=int, default=6); p.add_argument('--style', default='v1', choices=['v1', 'v2'])
    a = p.parse_args()
    ex = build_sft_examples(a.data, style=a.style)
    print(f'{len(ex)} synthetic traces, all verified against train.csv labels\n')
    seen = set()
    for e in ex:
        if e['shape'] in seen: continue
        seen.add(e['shape']); print(f"[{e['shape']}] {e['expression']}\n{e['completion']}\n")
