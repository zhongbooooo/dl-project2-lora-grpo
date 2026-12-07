"""Count LoRA parameters for Qwen2.5-0.5B without downloading the model.

LoRA on a Linear(in, out) adds A (r x in) and B (out x r): r * (in + out) parameters.
Qwen2.5-0.5B: 24 layers, hidden 896, MLP 4864, 14 query heads / 2 KV heads of size 64,
so k_proj and v_proj map 896 -> 128.

    python count_params.py --targets qv --rank 8          # starter: 540,672
    python count_params.py --targets attn --rank 7
    python count_params.py --targets all --rank 4 --mlp-rank 1
    python count_params.py --table
"""
import argparse

LAYERS, H, I, KV = 24, 896, 4864, 128
DIMS = {'q_proj': (H, H), 'k_proj': (H, KV), 'v_proj': (H, KV), 'o_proj': (H, H),
        'gate_proj': (H, I), 'up_proj': (H, I), 'down_proj': (I, H)}
PRESETS = {'qv': ['q_proj', 'v_proj'], 'attn': ['q_proj', 'k_proj', 'v_proj', 'o_proj'],
           'mlp': ['gate_proj', 'up_proj', 'down_proj']}
PRESETS['all'] = PRESETS['attn'] + PRESETS['mlp']


def count(targets, rank, mlp_rank=None):
    mods = PRESETS.get(targets, targets.split(','))
    total = 0
    for m in mods:
        r = mlp_rank if (mlp_rank is not None and m in PRESETS['mlp']) else rank
        total += r * sum(DIMS[m])
    return total * LAYERS


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--targets', default='qv'); p.add_argument('--rank', type=int, default=8)
    p.add_argument('--mlp-rank', type=int); p.add_argument('--table', action='store_true')
    a = p.parse_args()
    if a.table:
        for t in PRESETS:
            best = max(r for r in range(1, 65) if count(t, r) <= 1_000_000) if count(t, 1) <= 1_000_000 else None
            print(f'{t:5s}  per-rank {count(t, 1):>9,}   max rank under 1M: {best}  ({count(t, best):,})')
        for r, mr in [(4, 1), (2, 1), (6, 1)]:
            print(f'all   attn r={r}, mlp r={mr}: {count("all", r, mr):,}')
    else:
        n = count(a.targets, a.rank, a.mlp_rank)
        print(f'{n:,} trainable parameters ({"OK" if n <= 1_000_000 else "OVER the 1M cap"})')
