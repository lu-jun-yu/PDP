# PDP-Bench

[English](README.md) | 中文

**论文：** 录用后补充链接。

![PDP 两阶段视图](assets/Two_Stage.png)

## 简介

传统的法律判决预测（Legal Judgment Prediction，LJP）根据进入审判程序的案件预测罪名、适用法条和刑期，未覆盖在审查起诉阶段以不起诉告终的案件。

**公诉决定预测（Prosecution Decision Prediction，PDP）** 要求模型根据犯罪嫌疑人信息、程序信息和事实信息，预测检察机关在审查起诉阶段实际作出的决定。这些决定涉及证据评价、法律涵摄和价值裁量。

四类标签：

- `P`：起诉
- `DNP`：相对不起诉
- `SNP`：法定不起诉
- `IENP`：存疑不起诉

PDP-Bench 当前包含 **3,950** 条经整理的中文检察文书样本，实际文书日期为 **2014-01-24 至 2026-02-28**，覆盖 **190 个规范罪名**、**802 个检察机关**及中国大陆全部 **31 个省级行政区**。每条样本包含结构化输入、适用法条、公诉决定和原始审查意见。

| Split | P 起诉 | DNP 相对不起诉 | SNP 法定不起诉 | IENP 存疑不起诉 | 合计 |
|---|---:|---:|---:|---:|---:|
| `test` | 3,160 | 569 | 100 | 121 | 3,950 |
| `test_rq2` | 25 | 25 | 25 | 25 | 100 |

`test_rq2` 是 `test` 的内容完全一致的子集，不是额外 100 条。P:NP = 4:1 描述整理后基准的比例，不意味着总体无偏代表性。模型只能读取 `person_info`、`procedure`、`fact`，不可将标签、参考法条或原始审查意见作为输入。

PDP-Bench 目前为私有数据集，将在论文录用后按 [Research-only License](LICENSE.pdp-bench.md) 公开。数据集仅供非商业研究和教学使用，禁止用于实际司法决策或重新识别当事人。

![PDP-Bench 概览](assets/pdp_bench_overview.png)

**详细分布统计**

- [罪名分布](assets/charge_distribution.csv)：190 个规范罪名的频次和占比。同一案件涉及的每个罪名各计一次，共计 4,104 次。
- [检察机关分布](assets/procuratorate_distribution.csv)：802 家检察机关的案件数及其占全部 3,950 条样本的比例。

## 数据集构建

我们收集公开检察文书并去重，比对规则与大模型两条路径的抽取结果，对不一致之处进行人工复核。GLM-5.1 按照证据清单规范、事实信息中立和无数据泄露三项准则进行筛查，法律专家复核并修正不符合准则的样本。脱敏后，每类随机抽取 100 条进行人工验证，400 条样本中均未发现违规。

![PDP-Bench 五阶段构建流程](assets/Dataset_Construction.png)

## 研究问题

本项目围绕三个问题展开实验：

1. PDP 是否对当前 SOTA LLM 构成系统性挑战？
2. test-time scaling、法律领域专门化和提示增强能否解决 PDP？
3. 在简单结果奖励下，使用 DAPO 或 GSPO 进行类别增强能否改善 PDP？

实验报告 `Macro-F1`、`Micro-F1` 和类别级 F1，并同时评估两种粒度：`PDP L1` 为起诉 / 不起诉二分类，`PDP L2` 为四分类。

## 实验结果

### RQ1：LJP 与 PDP 表现

![LJP-PDP 指标相关性](assets/ljp_pdp_l2_metric_correlation.png)

在七个模型中，按类别分别取最高 F1 后，法定不起诉（`SNP`）和相对不起诉（`DNP`）两类的得分最低。

### RQ2：PDP 增强方法

与基础提示词相比，加入一个 `DNP` 示例后，五个模型的 DNP F1 和 L2 Macro-F1 均有提升。调整推理预算、法律领域专门化和提示增强的收益因模型和类别而异。

### RQ3 类别占比干预

![RQ3 类别占比干预](assets/rq3_class_prior_intervention.png)

Qwen3-8B 未训练时的 L2 Macro-F1 为 0.3956。使用均衡训练集时，DAPO 和 GSPO 分别取得 0.4541 和 0.3358。将任一不起诉类别的训练占比从 40% 提高至 55% 后，两种算法的 L2 Macro-F1 均下降。

### DAPO 与 GSPO 训练奖励曲线

![RQ3 奖励曲线](assets/rq3_reward_curves.png)

训练奖励的提高并未稳定转化为测试表现的提升。提高目标类别的训练占比通常会提高该类的召回率，但降低精确率。

## 仓库结构

```text
.
|-- assets/           # 图片及分布统计表
|-- configs/          # DeepSpeed 配置
|-- data_process/     # 数据集构建与采样
|-- eval/             # vLLM / OpenRouter 评测与指标计算
|-- scripts/          # RQ1/RQ2/RQ3 批量脚本
|-- train/            # DAPO 和 GSPO 训练与奖励函数
|-- visual/           # 图表生成脚本
|-- prompt_template.py
|-- requirements.txt
|-- README.md
`-- README.zh-CN.md
```

本地数据、模型权重、实验输出和论文中间产物请放在本机约定目录中，不要提交到仓库。

## 环境准备

建议使用 Linux / WSL / CUDA 环境运行训练和 vLLM 评测。OpenRouter API 评测可在普通 Python 环境中运行。

```bash
conda create -n pdp python=3.11 -y
conda activate pdp
pip install -r requirements.txt
```

OpenRouter API key：

```bash
export OPENROUTER_API_KEY="sk-or-v1-..."
```

PowerShell：

```powershell
$env:OPENROUTER_API_KEY = "sk-or-v1-..."
```

## 数据约定

以下示例使用本地 Hugging Face `DatasetDict` 目录：

- `data/PDP-Bench`：评测数据，包含 `test` 和 `test_rq2`。
- `data/pdp2k_rq3`：来自授权数据库的 RQ3 训练数据，受许可限制，不提供原始训练样本。

论文使用七个训练组：

- `balanced`（每类占 25%）
- `DNP-40`, `DNP-55`
- `SNP-40`, `SNP-55`
- `IENP-40`, `IENP-55`

## 评测

### vLLM

```bash
python eval/evaluate_vllm.py \
  --model-path models/Qwen3-8B \
  --data-path data/PDP-Bench \
  --split test \
  --output-dir results/vllm/Qwen3-8B
```

常用参数：

- `--prompt-variant original|definitions|one_shot`
- `--num-repeats 8`
- `--max-model-len 16384`
- `--max-tokens 8192`
- `--tensor-parallel-size 1`
- `--batch-size 200`

### OpenRouter

以下示例会评测完整的 `test` 集并产生 API 费用。

```bash
python eval/evaluate_openrouter.py \
  --model openai/gpt-5.4 \
  --data-path data/PDP-Bench \
  --max-tokens 8192 \
  --output-dir results/RQ1 \
  --prompt-variant original \
  --reasoning-effort auto
```

运行批量脚本前，请核对模型 ID、数据集路径及重复次数。论文主实验中，RQ1 每条样本推理一次，RQ2 和 RQ3 每条样本独立推理八次。

```powershell
.\scripts\eval_RQ1.ps1
.\scripts\eval_RQ2_1.ps1 -Model openai/gpt-5.4
```

```bash
bash scripts/eval_openrouter.sh
bash scripts/eval_vllm.sh
```

### 重新计算指标

将 `<run-directory>` 替换为包含 `details_*.json` 的单次实验子目录名。

```bash
python eval/metrics.py "results/RQ1/<run-directory>"
```

评测输出通常包含 `details_*.json` 与 `metrics.md`。

## RQ3：DAPO 与 GSPO 训练

快速调试：

```bash
python train/dapo.py \
  --model-path models/Qwen3-8B \
  --data-path data/pdp2k_rq3 \
  --split balanced \
  --output-dir results/dapo_smoke \
  --max-samples 32
```

以下示例训练均衡组。两个训练脚本均可通过 `GPUS=2,3` 等指定设备，默认使用 `CUDA_VISIBLE_DEVICES`，未设置时使用 `0,1`。训练其他组时，可将 `balanced` 替换为一个或多个组名，如 `DNP-40 DNP-55`。

```bash
MODEL_PATH=models/Qwen3-8B DATA_PATH=data/pdp2k_rq3 BATCH_SIZE=8 GRAD_ACCUM=64 \
  NUM_ITERATIONS=1 bash scripts/train_RQ3_dapo.sh balanced
MODEL_PATH=models/Qwen3-8B DATA_PATH=data/pdp2k_rq3 BATCH_SIZE=8 GRAD_ACCUM=64 \
  NUM_ITERATIONS=2 bash scripts/train_RQ3_gspo.sh balanced
```

在 PDP-Bench 上评测对应的检查点：

```bash
DATA_PATH=data/PDP-Bench SPLIT=test NUM_REPEATS=8 ALGORITHM=DAPO bash scripts/eval_RQ3.sh balanced
DATA_PATH=data/PDP-Bench SPLIT=test NUM_REPEATS=8 ALGORITHM=GSPO bash scripts/eval_RQ3.sh balanced
```

## 提示词

`prompt_template.py` 提供三种提示词变体：

- `original`：基础任务指令
- `definitions`：加入四类决定的定义
- `one_shot`：加入一个相对不起诉（DNP）示例

评测和训练脚本通常支持 `--prompt-variant`。

## 图表

绘图脚本依赖本地数据和实验输出，已生成的图片见 `assets/`。

```bash
python visual/plot_pdp_bench_overview.py
python visual/plot_ljp_pdp_l2_class_correlation.py
python visual/plot_rq3_class_prior_intervention.py
python visual/plot_rq3_reward_curves.py
```
