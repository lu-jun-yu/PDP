#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
train/dapo.py

使用 trl GRPOTrainer (DAPO loss) + vLLM 对 PDP 数据集进行强化学习训练。
关键设置：
  - loss_type="dapo"：消除长度偏差，使用非对称裁剪
  - temperature=1.0, top_p=1.0, top_k=0：采样策略与策略模型一致，避免分布偏移
  - beta=0.0：不使用 KL 惩罚
  - mask_truncated_completions=True：排除被截断的生成

Usage:
    python train/dapo.py --model-path models/Qwen3-8B --data-path data/pdp2k_rq3 --split balanced
"""

import argparse
import os
import re
import sys
from pathlib import Path

# 项目根目录加入 sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from datasets import load_from_disk
from peft import LoraConfig, TaskType

# PyTorch < 2.6 加载自身 checkpoint 时会被 CVE-2025-32434 检查拦截，
# 训练脚本只加载自己保存的文件，跳过该检查。
import transformers.utils.import_utils
import transformers.trainer
from transformers import AutoTokenizer
_noop = lambda: None
transformers.utils.import_utils.check_torch_load_is_safe = _noop
transformers.trainer.check_torch_load_is_safe = _noop

from trl import GRPOConfig, GRPOTrainer

from prompt_template import (
    PROMPT_VARIANT_ORIGINAL,
    PROMPT_VARIANTS,
    build_messages,
)
from reward_function import decision_format_reward_func


def add_prompt(example, prompt_variant: str):
    """将输入字段组装为 chat messages 格式的 prompt 列。"""
    example["prompt"] = build_messages(
        person_info=example["person_info"],
        procedure=example["procedure"],
        fact=example["fact"],
        prompt_variant=prompt_variant,
    )
    return example


def filter_overlong_prompts(dataset, tokenizer, max_prompt_length: int):
    """过滤超过 token 长度上限的 prompt，并保留原始样本顺序。"""
    if max_prompt_length <= 0:
        raise ValueError("--max-prompt-length 必须为正整数")
    if len(dataset) == 0:
        raise ValueError("训练数据集为空")

    kept_indices = []
    longest_kept = 0
    filtered_count = 0
    filtered_examples = []
    for index, example in enumerate(dataset):
        prompt_text = tokenizer.apply_chat_template(
            example["prompt"],
            tokenize=False,
            add_generation_prompt=True,
        )
        prompt_length = len(
            tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
        )
        if prompt_length > max_prompt_length:
            filtered_count += 1
            if len(filtered_examples) < 5:
                filtered_examples.append((example.get("id", index), prompt_length))
            continue
        kept_indices.append(index)
        longest_kept = max(longest_kept, prompt_length)

    if not kept_indices:
        raise ValueError(
            f"所有 prompt 均超过 --max-prompt-length={max_prompt_length}，"
            "过滤后没有可训练样本"
        )
    if filtered_count:
        dataset = dataset.select(kept_indices)
    return dataset, longest_kept, filtered_count, filtered_examples


def resolve_split_name(dataset_dict, requested: str) -> str:
    """
    解析数据集 split 名称。
    RQ3 文档中使用 `P-40` / `DNP-55` 这类训练组名称；当前本地
    HuggingFace 数据集 split 使用 `P_40` / `DNP_55`。这里做一层兼容，
    让脚本参数可以直接沿用论文中的组名。
    """
    available = set(dataset_dict.keys())
    candidates = [
        requested,
        requested.replace("-", "_"),
        requested.lower(),
        requested.lower().replace("-", "_"),
        requested.upper(),
        requested.upper().replace("-", "_"),
    ]
    for candidate in candidates:
        if candidate in available:
            return candidate
    choices = ", ".join(sorted(available))
    raise ValueError(f"未找到 split: {requested!r}；可用 split: {choices}")


def get_last_checkpoint(output_dir: str):
    """在 output_dir 中寻找最新的 checkpoint-N 目录，返回路径或 None。"""
    output_path = Path(output_dir)
    if not output_path.is_dir():
        return None
    checkpoints = [
        d for d in output_path.iterdir()
        if d.is_dir() and re.match(r"^checkpoint-\d+$", d.name)
    ]
    if not checkpoints:
        return None
    last = max(checkpoints, key=lambda d: int(d.name.split("-")[1]))
    return str(last)


def main():
    parser = argparse.ArgumentParser(description="PDP DAPO 训练脚本")
    parser.add_argument("--model-path", default="models/Qwen3-8B")
    parser.add_argument("--data-path", default="data/pdp2k_rq3")
    parser.add_argument(
        "--split",
        default="balanced",
        help="训练 split / RQ3 训练组，例如 natural、balanced、P-40、DNP-55",
    )
    parser.add_argument(
        "--prompt-variant",
        default=PROMPT_VARIANT_ORIGINAL,
        choices=PROMPT_VARIANTS,
        help="提示词版本，RQ3 默认 original",
    )
    parser.add_argument("--output-dir", default="results/dapo")
    # 生成
    parser.add_argument("--max-completion-length", type=int, default=2048)
    parser.add_argument("--max-prompt-length", type=int, default=3072)
    parser.add_argument("--num-generations", type=int, default=8)
    # vLLM
    parser.add_argument("--vllm-gpu-memory-utilization", type=float, default=0.5)
    parser.add_argument("--vllm-tensor-parallel-size", type=int, default=1)
    # 训练
    parser.add_argument("--num-train-epochs", type=int, default=1)
    parser.add_argument("--per-device-train-batch-size", type=int, default=4)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=5e-6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="仅取前 N 条样本训练，用于快速 smoke test；默认使用完整 split",
    )
    # LoRA
    parser.add_argument("--use-lora", action="store_true", default=False)
    parser.add_argument("--no-use-lora", dest="use_lora", action="store_false")
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--lora-bias", default="none", choices=["none", "all", "lora_only"])
    parser.add_argument(
        "--lora-target-modules",
        nargs="+",
        default=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )
    # DAPO 超参
    parser.add_argument("--epsilon", type=float, default=0.2,
                        help="裁剪下界 (trust region)")
    parser.add_argument("--epsilon-high", type=float, default=0.28,
                        help="裁剪上界 (DAPO 非对称裁剪)")
    parser.add_argument(
        "--num-iterations",
        type=int,
        default=1,
        help="每批 rollout 对应的优化迭代次数",
    )
    parser.add_argument(
        "--steps-per-generation",
        type=int,
        default=None,
        help="每次生成的 rollout 供多少个优化 step 使用；默认留空，由 TRL 处理",
    )
    # 日志与保存
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--save-steps", type=int, default=100)
    # wandb
    parser.add_argument("--wandb-project", default="pdp-dapo",
                        help="wandb 项目名称")
    parser.add_argument("--run-name", default=None,
                        help="wandb run 名称（默认自动生成）")
    # DeepSpeed
    parser.add_argument("--deepspeed", default=None,
                        help="DeepSpeed 配置文件路径（多卡训练时使用）")
    # DeepSpeed 启动器会注入 --local_rank 参数
    parser.add_argument("--local_rank", type=int, default=-1,
                        help="DeepSpeed 注入的 local rank（勿手动设置）")
    args = parser.parse_args()

    # 设置 wandb 项目名称（通过环境变量传递给 wandb）
    if args.wandb_project:
        os.environ["WANDB_PROJECT"] = args.wandb_project

    # ---- 数据集 ----
    dataset_dict = load_from_disk(args.data_path)
    split_name = resolve_split_name(dataset_dict, args.split)
    dataset = dataset_dict[split_name]
    if args.max_samples is not None:
        dataset = dataset.select(range(min(args.max_samples, len(dataset))))
    dataset = dataset.map(
        add_prompt,
        fn_kwargs={"prompt_variant": args.prompt_variant},
        desc=f"Build prompts ({args.prompt_variant})",
    )

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path,
        trust_remote_code=True,
        use_fast=True,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    dataset, longest_prompt_length, filtered_count, filtered_examples = (
        filter_overlong_prompts(
            dataset,
            tokenizer,
            args.max_prompt_length,
        )
    )
    if filtered_count:
        examples = ", ".join(
            f"id={sample_id!r}: {length}"
            for sample_id, length in filtered_examples
        )
        print(
            f"[DAPO] filtered_overlong_prompts={filtered_count} "
            f"max_prompt_length={args.max_prompt_length} examples=[{examples}]"
        )

    print(
        f"[DAPO] data_path={args.data_path} split={split_name} "
        f"samples={len(dataset)} prompt_variant={args.prompt_variant} "
        f"max_prompt_tokens={longest_prompt_length}/{args.max_prompt_length} "
        f"num_iterations={args.num_iterations} "
        f"steps_per_generation={args.steps_per_generation} "
        f"use_lora={args.use_lora}"
    )

    # ---- 训练配置 (DAPO) ----
    config_kwargs = dict(
        output_dir=args.output_dir,
        # 生成采样：温度 1.0，不使用 top_p/top_k；vLLM 用 0 表示禁用 top-k
        temperature=1.0,
        top_p=1.0,
        top_k=0,
        # 生成长度
        max_completion_length=args.max_completion_length,
        num_generations=args.num_generations,
        # DAPO 核心参数
        loss_type="dapo",
        beta=0.0,
        epsilon=args.epsilon,
        num_iterations=args.num_iterations,
        epsilon_high=args.epsilon_high,
        mask_truncated_completions=True,
        # vLLM
        use_vllm=True,
        vllm_mode="colocate",
        vllm_gpu_memory_utilization=args.vllm_gpu_memory_utilization,
        vllm_tensor_parallel_size=args.vllm_tensor_parallel_size,
        # 训练
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        seed=args.seed,
        bf16=True,
        # 梯度检查点：8B 模型 + GRPO/DAPO + colocate vLLM 在 A100 80GB 上
        # 必须开 grad ckpt 才放得下激活；use_reentrant=False 适配 trl/DeepSpeed
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        # 日志与保存
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        # wandb 监控
        report_to="wandb",
        run_name=args.run_name,
        # DeepSpeed
        deepspeed=args.deepspeed,
    )

    config_fields = set(GRPOConfig.__dataclass_fields__)
    print(
        "[DAPO] prompt limit enforced by dataset filtering; "
        "max_prompt_length is not passed to GRPOConfig"
    )

    vllm_context_length = args.max_prompt_length + args.max_completion_length
    if "vllm_max_model_length" in config_fields:
        config_kwargs["vllm_max_model_length"] = vllm_context_length
    elif "vllm_max_model_len" in config_fields:
        config_kwargs["vllm_max_model_len"] = vllm_context_length
    else:
        print(
            "[DAPO] TRL compatibility: vLLM context length inferred from model config"
        )

    if args.steps_per_generation is not None:
        config_kwargs["steps_per_generation"] = args.steps_per_generation

    config = GRPOConfig(**config_kwargs)

    peft_config = None
    if args.use_lora:
        peft_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            bias=args.lora_bias,
            target_modules=args.lora_target_modules,
        )

    # ---- 训练 ----
    trainer = GRPOTrainer(
        model=args.model_path,
        reward_funcs=[decision_format_reward_func],
        args=config,
        train_dataset=dataset,
        peft_config=peft_config,
        processing_class=tokenizer,
    )

    trainer.train(resume_from_checkpoint=get_last_checkpoint(args.output_dir))
    trainer.save_model(args.output_dir)


if __name__ == "__main__":
    main()
