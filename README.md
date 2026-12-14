# PDP-Bench

English | [中文](README.zh-CN.md)

**Paper:** Link to be added after acceptance.

![Two-stage view of PDP](assets/Two_Stage.png)

## Overview

Conventional Legal Judgment Prediction (LJP) predicts charges, applicable law articles, and sentences from cases that reach trial. It misses cases that end in non-prosecution.

**Prosecution Decision Prediction (PDP)** asks which decision the procuratorate recorded at the review stage, given information about the suspect, the procedure, and the facts. These decisions involve evidence evaluation, legal subsumption, and value-based discretion.

Four labels:

- `P`: Prosecution
- `DNP`: Discretionary Non-Prosecution
- `SNP`: Statutory Non-Prosecution
- `IENP`: Insufficient-Evidence Non-Prosecution

PDP-Bench contains **3,950** curated Chinese prosecutorial decisions dated **2014-01-24 to 2026-02-28**, spanning **190 normalized charges**, **802 procuratorates**, and all **31 provincial-level regions** of mainland China. Each sample provides structured input fields, cited law articles, a decision label, and original prosecutorial reasoning.

| Split | P | DNP | SNP | IENP | Total |
|---|---:|---:|---:|---:|---:|
| `test` | 3,160 | 569 | 100 | 121 | 3,950 |
| `test_rq2` | 25 | 25 | 25 | 25 | 100 |

`test_rq2` is an exact subset of `test`, not 100 additional cases. The 4:1 P:NP ratio describes the curated benchmark, not an unbiased population sample. Only `person_info`, `procedure`, and `fact` are model inputs; labels, cited articles, and original reasoning must not be supplied as input.

PDP-Bench is currently private. We will release the dataset upon paper acceptance under the [Research-only License](LICENSE.pdp-bench.md) for non-commercial research and education. Operational legal decision-making and attempts to identify individuals are prohibited.

![PDP-Bench overview](assets/pdp_bench_overview.png)

**Detailed dataset statistics**

- [Charge distribution](assets/charge_distribution.csv): Counts and percentages for all 190 normalized charges, based on 4,104 charge occurrences. A case counts once per applicable charge.
- [Procuratorate distribution](assets/procuratorate_distribution.csv): Counts and percentages for all 802 issuing procuratorates, based on 3,950 cases.

## Dataset Construction

We collect and deduplicate public prosecutorial documents, compare rule-based and LLM extractions, and send discrepancies for human review. Legal experts review cases flagged by GLM-5.1 for evidence-list formatting, factual neutrality, or decision leakage. After de-identification, we manually checked 100 cases per class and found no violations of these criteria in the 400 reviewed cases.

![Five stages of PDP-Bench construction](assets/Dataset_Construction.png)

## Research Questions

This project studies three empirical questions:

1. Does PDP challenge current SOTA LLMs?
2. Can test-time scaling, legal-domain specialization, or prompt-side knowledge augmentation solve PDP?
3. Can class augmentation under simple outcome rewards improve PDP with DAPO or GSPO?

Experiments report `Macro-F1`, `Micro-F1`, and class-level F1 at two granularities: `PDP L1` for binary NP/P classification and `PDP L2` for the four-way PDP setting.

## Experimental Results

### RQ1: LJP and PDP Performance

![LJP-PDP metric correlation](assets/ljp_pdp_l2_metric_correlation.png)

Across seven models, the best class-level F1 scores were lowest for statutory and discretionary non-prosecution (`SNP` and `DNP`).

### RQ2: Enhancing PDP

Adding one `DNP` example improved both DNP F1 and L2 Macro-F1 over the baseline for all five models. Gains from reasoning budgets, legal-domain specialization, and prompt augmentation varied across models and classes.

### RQ3 Class-Prior Intervention

![RQ3 class-prior intervention](assets/rq3_class_prior_intervention.png)

On Qwen3-8B, balanced training yielded L2 Macro-F1 of 0.4541 with DAPO and 0.3358 with GSPO, compared with 0.3956 without training. Raising the target class share from 40% to 55% reduced L2 Macro-F1 for all three non-prosecution classes under both algorithms.

### DAPO and GSPO Reward Curves

![RQ3 reward curves](assets/rq3_reward_curves.png)

Higher training rewards did not consistently translate into better test performance. Increasing the target class share generally raised recall at the expense of precision.

## Repository Layout

```text
.
|-- assets/           # Figures and aggregate distribution tables
|-- configs/          # DeepSpeed configs
|-- data_process/     # Dataset construction and sampling
|-- eval/             # vLLM / OpenRouter evaluation and metrics
|-- scripts/          # RQ1/RQ2/RQ3 batch scripts
|-- train/            # DAPO and GSPO training and rewards
|-- visual/           # Figure generation scripts
|-- prompt_template.py
|-- requirements.txt
|-- README.md
`-- README.zh-CN.md
```

Keep local datasets, model weights, experiment outputs, and paper build artifacts out of version control.

## Setup

Linux / WSL / CUDA is recommended for training and vLLM evaluation. OpenRouter-based evaluation can run in a standard Python environment.

```bash
conda create -n pdp python=3.11 -y
conda activate pdp
pip install -r requirements.txt
```

OpenRouter API key:

```bash
export OPENROUTER_API_KEY="sk-or-v1-..."
```

PowerShell:

```powershell
$env:OPENROUTER_API_KEY = "sk-or-v1-..."
```

## Data Layout

The examples below use local Hugging Face `DatasetDict` directories:

- `data/PDP-Bench`: evaluation splits `test` and `test_rq2`.
- `data/pdp2k_rq3`: a separate RQ3 training pool from a licensed database. The training records cannot be redistributed.

The paper uses seven training splits:

- `balanced` (25% per class)
- `DNP-40`, `DNP-55`
- `SNP-40`, `SNP-55`
- `IENP-40`, `IENP-55`

## Evaluation

### vLLM

```bash
python eval/evaluate_vllm.py \
  --model-path models/Qwen3-8B \
  --data-path data/PDP-Bench \
  --split test \
  --output-dir results/vllm/Qwen3-8B
```

Common options:

- `--prompt-variant original|definitions|one_shot`
- `--num-repeats 8`
- `--max-model-len 16384`
- `--max-tokens 8192`
- `--tensor-parallel-size 1`
- `--batch-size 200`

### OpenRouter

This example evaluates the full `test` split and incurs API charges.

```bash
python eval/evaluate_openrouter.py \
  --model openai/gpt-5.4 \
  --data-path data/PDP-Bench \
  --max-tokens 8192 \
  --output-dir results/RQ1 \
  --prompt-variant original \
  --reasoning-effort auto
```

Before running batch scripts, check their model IDs, dataset paths, and repeat counts. The main experiments use one inference per case for RQ1 and eight for RQ2 and RQ3.

```powershell
.\scripts\eval_RQ1.ps1
.\scripts\eval_RQ2_1.ps1
```

```bash
bash scripts/eval_openrouter.sh
bash scripts/eval_vllm.sh
```

### Recompute Metrics

Replace `<run-directory>` with the run subdirectory containing `details_*.json`.

```bash
python eval/metrics.py "results/RQ1/<run-directory>"
```

The evaluation output usually includes `details_*.json` and `metrics.md`.

## RQ3: DAPO and GSPO Training

Smoke test:

```bash
python train/dapo.py \
  --model-path models/Qwen3-8B \
  --data-path data/pdp2k_rq3 \
  --split balanced \
  --output-dir results/dapo_smoke \
  --max-samples 32
```

Both training scripts specify `--include localhost:0,1` for DeepSpeed. Use these examples only if GPUs 0 and 1 are allocated to you, or change that argument to match your allocation. Replace `balanced` with one or more split names, such as `DNP-40 DNP-55`, to train other groups.

```bash
MODEL_PATH=models/Qwen3-8B DATA_PATH=data/pdp2k_rq3 BATCH_SIZE=8 GRAD_ACCUM=64 \
  NUM_ITERATIONS=1 bash scripts/train_RQ3_dapo.sh balanced
MODEL_PATH=models/Qwen3-8B DATA_PATH=data/pdp2k_rq3 BATCH_SIZE=8 GRAD_ACCUM=64 \
  NUM_ITERATIONS=2 bash scripts/train_RQ3_gspo.sh balanced
```

Evaluate the corresponding checkpoints on PDP-Bench:

```bash
DATA_PATH=data/PDP-Bench SPLIT=test NUM_REPEATS=8 ALGORITHM=DAPO bash scripts/eval_RQ3.sh balanced
DATA_PATH=data/PDP-Bench SPLIT=test NUM_REPEATS=8 ALGORITHM=GSPO bash scripts/eval_RQ3.sh balanced
```

## Prompts

`prompt_template.py` provides three prompt variants:

- `original`: baseline instruction
- `definitions`: adds definitions of the four decisions
- `one_shot`: adds a single DNP demonstration

Most evaluation and training scripts support `--prompt-variant`.

## Figures

These scripts require local data and experiment outputs. The rendered figures are available in `assets/`.

```bash
python visual/plot_pdp_bench_overview.py
python visual/plot_ljp_pdp_l2_class_correlation.py
python visual/plot_rq3_class_prior_intervention.py
python visual/plot_rq3_reward_curves.py
```
