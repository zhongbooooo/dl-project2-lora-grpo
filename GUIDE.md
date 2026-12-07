# Project 2 实战教程（T4 版）

这份教程按顺序带你走完整个项目。每一步都包含四部分：**做什么、为什么、命令、跑完记下什么**。
每做完一步，把输出的数字发给我，我们一起看结果，再决定下一步怎么调。

所有命令都在 `run_t4.ipynb` 里，打开后按顺序运行即可。

---

## 0. 先理解整体思路（5 分钟）

**目标**：在 test 上答对尽可能多的题。评分是精确匹配：模型最后输出的 `FINAL:` 后面的整数和标准答案完全一样才算对。

**模型为什么会答错？** 分三种情况：

| 错误类型 | 含义 | 对应的解决办法 |
|---|---|---|
| 格式错（format） | 没写 `FINAL:`、写了两次、或者后面还有其他文字 | 改 prompt、SFT、GRPO 的格式奖励 |
| 截断（truncated） | 推理写得太长，还没写到答案就超出 token 上限 | 上限放宽到 128、教模型写得更简洁 |
| 算错（arithmetic） | 格式没问题，但数字算错了 | 分步计算的 prompt、SFT、GRPO |

**我们的方法**分三层，每一层都能单独做实验，也正好对应报告里的消融实验：

1. **Prompt + 128 token**：不训练，只把规则允许的东西用足。
2. **SFT 预热**（规则允许，可选）：先让模型学会简短、规范的分步算法和输出格式。
3. **GRPO**（必做）：模型对每道题采样一组回答，答对的回答被强化。这一步提升的是"算对"的能力。

**GRPO 的关键直觉**：一组回答的奖励减去组内平均分，就是每个回答的"优势"。如果一组回答全对或全错，组内没有差别，优势全是 0，这道题对训练就没有贡献。所以要把训练集中在模型**有时对、有时错**的题上（第 5 步的 probe 就是做这个的）。

## 1. 环境准备

- Colab：菜单 Runtime → Change runtime type → **T4 GPU**。
- 把整个 `mp2kit` 文件夹上传到 Google Drive。notebook 会把所有训练结果直接写到 Drive 上，Colab 断线也不会丢。
- T4 不支持 BF16，代码会自动用 FP16，同时把 LoRA 参数保持在 FP32，防止梯度下溢。

## 2. 参数预算（理解 LoRA）

```
python count_params.py --table
```
LoRA 在一个 Linear(in→out) 层上额外加 r×(in+out) 个参数。Qwen2.5-0.5B 共 24 层，k_proj 和 v_proj 的输出只有 128 维（GQA），所以比较"便宜"：

| 放置 | 最大 r | 参数量 |
|---|---|---|
| q,v（starter 用 r=8 → 540,672） | 14 | 946,176 |
| q,k,v,o | 7 | 946,176 |
| attn r=4 + MLP r=1 | — | 955,392 |

我们推荐的主配置是 **attn r=4 + MLP r=1**。原因是很多研究认为 MLP 层负责存储"事实性"的计算，算术就是一个例子。这个假设本身可以做成一个对照实验（第 8 步）。

## 3. 两个必须有的对照组：冻结的 base 模型 和 starter GRPO

报告要求和这两者对比，**而且必须用原始设置**（starter 的 prompt，64 token）：

```
python predict.py --prompt starter --max-new 64 --data data/validation.csv --output preds/base_starter64.csv
python baseline.py train --data data/train.csv --steps 150 --output runs/starter
python predict.py --adapter runs/starter/adapter --prompt starter --max-new 64 --data data/validation.csv --output preds/starter_grpo.csv
```
`predict.py` 在 starter prompt + 64 token 下的推理逻辑和 `baseline.py predict` 完全一样，但会多记录题型、token 数等信息，方便后面分析。

**记下**：两者的 overall 准确率和分难度准确率；`runs/starter/stats.json` 里的**训练秒数**（用来估算后面每个实验要跑多久）和**峰值显存**。

## 4. 不训练，只用足规则（第一个对照实验）

```
python predict.py --prompt steps --max-new 128 --data data/validation.csv --output preds/base_steps128.csv
python analyze.py preds/base_starter64.jsonl preds/base_steps128.jsonl preds/starter_grpo.jsonl
```
这一步只改了 prompt 和 token 上限，模型完全没训练。`analyze.py` 会打印三类错误各占多少，以及每种错误的例子。
**重点看**：错误主要集中在哪几种题型（`mul_sub` 两位数×两位数、`add_mul` 先乘后加）？是截断多还是算错多？这一步的分析结果会决定后面的方向。

## 5. SFT 预热

```
python sft.py --prompt steps --source synthetic --targets all --rank 4 --mlp-rank 1 --epochs 2 --output runs/sft
python predict.py --adapter runs/sft/adapter --prompt steps --data data/validation.csv --output preds/sft_only.csv
```
`traces.py` 会根据 train.csv 的每道题生成简短的分步推理过程，每条都用官方 parser 核对过，结果和 train.csv 的答案一致。可以运行 `python traces.py` 看几条例子。

⚠️ **合规说明**：规则允许"只用训练数据做 SFT"，但这些中间步骤是用代码生成的。我们认为这属于用训练数据构造训练样本，不属于推理时使用计算器。不过建议你在 Ed/Piazza 上问一句确认。
**如果助教不允许**，可以换成完全由模型自己生成的数据：先运行
`python probe.py --prompt steps --k 8 --output runs/probe_base.jsonl`，
然后用 `python sft.py --source selfgen --probe runs/probe_base.jsonl ...` 训练。这种方法叫拒绝采样或自蒸馏：只保留模型自己答对的回答来训练。这样做没有任何外部计算，完全合规。

**记下**：SFT-only 在 validation 上的准确率。报告要求把 SFT 和 GRPO 的贡献分开写，这就是"SFT 贡献了多少"的那一行。

## 6. Probe：找出"有时对、有时错"的题

```
python probe.py --adapter runs/sft/adapter --prompt steps --k 8 --output runs/probe_sft.jsonl
```
用 SFT 之后的模型对每道训练题采样 8 次，统计答对的比例（通过率）。输出会显示每种题型有多大比例的题"总是对"或"总是错"。通过率为 1 的题对 GRPO 没有梯度，直接去掉，可以省下大量 T4 时间。

## 7. GRPO（主方法）

```
python train.py --init-adapter runs/sft/adapter --prompt steps --max-new 128 \
  --probe runs/probe_sft.jsonl --max-pass 0.875 --gens 8 --prompts-per-step 4 \
  --epochs 1 --lr 2e-5 --beta 0 --reward starter --save-every 25 --output runs/main
python predict.py --adapter runs/main/adapter --prompt steps --data data/validation.csv --output preds/main.csv
```
参数说明：
- `--gens 8`：每道题采样 8 个回答。组越大，越不容易出现"整组奖励相同"，但每步更慢。
- `--prompts-per-step 4`：每个优化步用 4 道题，也就是 32 个回答。
- `--beta 0`：不加 KL 惩罚。PEFT 的参考模型是"关掉 adapter 的 base 模型"，如果 β>0，KL 会把模型往 SFT 之前的状态拉。很多近期工作（如 DAPO、Dr.GRPO）也把 β 设为 0。
- `--lr 2e-5`：SFT 之后模型已经不错了，GRPO 用较小的学习率微调，避免把模型训崩。
- Colab 断线后，用**完全相同的命令加上 `--resume`** 重新运行，就会从最近的 checkpoint 继续。

**观察训练是否正常**：`history.json` 里的 `reward` 应该上升，`frac_reward_zero_std`（奖励全相同的组所占比例）不应该接近 1；`runs/main/reward_by_shape.jsonl` 记录了每种题型的训练准确率。

## 8. 对照实验（报告至少要一个，建议做 2–3 个）

每次只改一个变量，其他参数和第 7 步完全一样：

| 实验 | 改动 | 回答的问题 |
|---|---|---|
| A. 有/无 SFT | 去掉 `--init-adapter`，加 `--targets all --rank 4 --mlp-rank 1 --lr 5e-5` | GRPO 单独能贡献多少？ |
| B. LoRA 放置 | SFT 和 GRPO 都用 `--targets qv --rank 14` | MLP 层对算术重要吗？ |
| C. 题目筛选 | 去掉 `--probe` | 只训练"有时对有时错"的题是否更高效？ |
| D. 组大小 | `--gens 4 --prompts-per-step 8` | 在相同计算量下，组大好还是题多好？ |

你和队友可以分头跑不同的实验，最后汇总。

## 9. 生成提交文件

```
python predict.py --adapter runs/main/adapter --prompt steps --data data/test.csv --output submission.csv
```
提交前检查：一共 600 行，列名是 `id,answer`，id 格式为 `test_0000`。**用 validation 选模型，不要对着公榜调参**：公榜只有 180 题，波动很大，最终排名看的是另外 70% 的私榜。

**复现要求**：保留 `runs/main/adapter/`、`predict.py`、`common.py`、`reward.py`，以及运行用的完整命令，助教会用这些重新跑出你的预测。

## 10. 报告结构（8 页以内，对照评分要求逐项覆盖）

1. Introduction：任务、约束、主要结果（一句话写清 base → starter → ours 的准确率）。
2. Method：prompt 设计、LoRA 配置和参数量、SFT 数据怎么来的、GRPO 目标函数和奖励设计、题目筛选。
3. Experimental setup：T4、FP16、每个阶段的训练时间和峰值显存、超参表。
4. Results：主表（base / starter GRPO / prompt only / SFT only / SFT+GRPO，含 overall 和 easy/medium/hard）、按题型的准确率。
5. Ablations：第 8 步的对照实验。
6. Analysis：训练奖励曲线（`analyze.py --curves`）、错误类型分布、成功和失败的典型例子。
7. Limitations。
8. References：LoRA (Hu et al. 2021)、GRPO/DeepSeekMath (Shao et al. 2024)、STaR (Zelikman et al. 2022)、TRL。
