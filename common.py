"""Shared helpers: prompts, expression templates, model loading, LoRA construction.

The answer parser is NOT redefined here: everything uses reward.parse_answer from the
starter kit unchanged, so training and the leaderboard use the exact same parser.
"""
import csv, json, os, re
from pathlib import Path

from reward import messages as starter_messages, parse_answer, INVALID

MODEL = os.environ.get('MP2_MODEL', 'Qwen/Qwen2.5-0.5B-Instruct')
CAP = 1_000_000

# --------------------------------------------------------------------------------------
# Prompt templates. Each is FIXED: it depends only on the expression text, never on the
# row id or the difficulty label (competition rule). Use the same name for training and
# for prediction.
# --------------------------------------------------------------------------------------
STEPS_TEMPLATE = (
    "Calculate {expr}.\n"
    "Rules: do parentheses first, then multiplication, then addition and subtraction. "
    "Write each step on its own line as a short equation. "
    "For a two-digit times two-digit product, split the second number into tens and ones. "
    "End with a separate line FINAL: followed by the integer answer.\n\n"
    "Example for 47 * 36 - 25:\n"
    "47 * 30 = 1410\n"
    "47 * 6 = 282\n"
    "1410 + 282 = 1692\n"
    "1692 - 25 = 1667\n"
    "FINAL: 1667"
)


def steps_messages(expression):
    return [{'role': 'user', 'content': STEPS_TEMPLATE.format(expr=expression)}]


PROMPTS = {'starter': starter_messages, 'steps': steps_messages}


def get_prompt(name):
    if name not in PROMPTS:
        raise ValueError(f'unknown prompt {name!r}; choose from {list(PROMPTS)}')
    return PROMPTS[name]


# --------------------------------------------------------------------------------------
# Expression templates. The data has exactly six shapes; we tag each row with its shape
# so results can be analysed per shape (more informative than easy/medium/hard).
# --------------------------------------------------------------------------------------
SHAPES = [
    ('add',        r'(\d+) \+ (\d+)'),
    ('sub',        r'(\d+) - (\d+)'),
    ('mul',        r'(\d+) \* (\d+)'),
    ('add_mul',    r'(\d+) \+ (\d+) \* (\d+)'),
    ('paren_mul',  r'\((\d+) - (\d+)\) \* (\d+)'),
    ('mul_sub',    r'(\d+) \* (\d+) - (\d+)'),
]


def shape_of(expression):
    for name, pat in SHAPES:
        m = re.fullmatch(pat, expression.strip())
        if m:
            return name, tuple(int(g) for g in m.groups())
    return 'other', ()


def read_rows(path):
    with open(path, newline='') as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r['shape'] = shape_of(r['expression'])[0]
    return rows


# --------------------------------------------------------------------------------------
# Model loading
# --------------------------------------------------------------------------------------
def load_base():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    cpu_ok = os.environ.get('MP2_ALLOW_CPU') == '1'  # only for local smoke tests
    if torch.cuda.is_available():
        bf16 = torch.cuda.get_device_capability()[0] >= 8   # T4 = 7.5 -> FP16
        dtype = torch.bfloat16 if bf16 else torch.float16
        device = 'cuda'
    elif cpu_ok:
        bf16, dtype, device = False, torch.float32, 'cpu'
    else:
        raise RuntimeError('Select a GPU runtime.')
    tok = AutoTokenizer.from_pretrained(MODEL, padding_side='left')
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=dtype, attn_implementation='sdpa').to(device)
    return model, tok, bf16, device


ATTN = ['q_proj', 'k_proj', 'v_proj', 'o_proj']
MLP = ['gate_proj', 'up_proj', 'down_proj']
TARGET_PRESETS = {'qv': ['q_proj', 'v_proj'], 'attn': ATTN, 'mlp': MLP, 'all': ATTN + MLP}


def lora_config(targets='qv', rank=8, alpha=None, mlp_rank=None, dropout=0.0):
    """targets: a preset name (qv/attn/mlp/all) or a comma list of module names.
    mlp_rank: optional different rank for MLP modules (uses PEFT rank_pattern)."""
    from peft import LoraConfig
    mods = TARGET_PRESETS.get(targets, targets.split(',') if isinstance(targets, str) else targets)
    rank_pattern, alpha_pattern = {}, {}
    if mlp_rank is not None:
        for m in mods:
            if m in MLP:
                rank_pattern[m] = mlp_rank
                alpha_pattern[m] = 2 * mlp_rank if alpha is None else alpha
    return LoraConfig(task_type='CAUSAL_LM', r=rank, lora_alpha=2 * rank if alpha is None else alpha,
                      target_modules=mods, rank_pattern=rank_pattern, alpha_pattern=alpha_pattern,
                      lora_dropout=dropout, bias='none')


def trainable_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def upcast_trainable(model):
    # FP32 trainable adapters are important for FP16 gradient scaling (as in the starter).
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()


def check_cap(model):
    n = trainable_params(model)
    print(f'Trainable parameters: {n:,} (cap {CAP:,})')
    assert 0 < n <= CAP, f'{n} trainable parameters exceeds the 1M cap'
    return n


def save_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2))
