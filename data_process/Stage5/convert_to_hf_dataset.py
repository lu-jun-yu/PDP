#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
convert_to_hf_dataset.py

将 data/public_sources/Expand/06_release/dataset_final.json 转换为 HuggingFace datasets
Arrow 格式，保存为本地 PDP-Bench 数据集。test split 包含全部新版数据；test_rq2
沿用旧版 PDP-Bench 的 test_rq2 ID 集合与顺序，但记录内容取自新版 test。

Usage:
    python data_process/Stage5/convert_to_hf_dataset.py
    python data_process/Stage5/convert_to_hf_dataset.py \
        --input-file data/public_sources/Expand/06_release/dataset_final.json \
        --output-dir data/PDP-Bench \
        --old-dataset-dir data/PDP-Bench_v1
"""

import argparse
import json
import logging
from collections import Counter
from pathlib import Path

try:
    from datasets import Dataset, DatasetDict, Features, Sequence, Value
except ImportError as exc:
    raise SystemExit("请先安装依赖: pip install datasets") from exc

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

FEATURES = Features(
    {
        "id": Value("string"),
        "meta": {
            "date": Value("string"),
            "province": Value("string"),
        },
        "person_info": Value("string"),
        "procedure": Value("string"),
        "fact": Value("string"),
        "relevant_articles": Sequence(Value("string")),
        "decision": Value("string"),
        "raw_reasoning_and_decision": Value("string"),
    }
)


def _normalize_item(item: dict) -> dict:
    """将原始 JSON 记录规范化为固定 schema。"""
    meta = item.get("meta") or {}
    return {
        "id": item.get("id", ""),
        "meta": {
            "date": meta.get("date", ""),
            "province": meta.get("province", ""),
        },
        "person_info": item.get("person_info", ""),
        "procedure": item.get("procedure", ""),
        "fact": item.get("fact", ""),
        "relevant_articles": item.get("relevant_articles") or [],
        "decision": item.get("decision", ""),
        "raw_reasoning_and_decision": item.get("raw_reasoning_and_decision", ""),
    }


def load_json(input_file: Path) -> list[dict]:
    """读取 dataset_final.json 并处理缺失值。"""
    with input_file.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError(f"输入文件应为 JSON list: {input_file}")

    return [_normalize_item(item) for item in data]


def normalize_case_id(value: object) -> str:
    """统一案号括号表示，供新旧数据匹配。"""
    return str(value or "").replace("〔", "[").replace("〕", "]").strip()


def restore_test_rq2(
    records: list[dict],
    old_dataset_dir: Path,
) -> list[dict]:
    """按旧 test_rq2 的 ID 与顺序，从新版 test 记录中重建该 split。"""
    if not old_dataset_dir.is_dir():
        raise FileNotFoundError(f"旧版 HuggingFace 数据集不存在: {old_dataset_dir}")

    old_dataset = DatasetDict.load_from_disk(str(old_dataset_dir))
    if "test_rq2" not in old_dataset:
        raise ValueError(f"旧版数据集不包含 test_rq2 split: {old_dataset_dir}")

    records_by_id: dict[str, dict] = {}
    for index, record in enumerate(records):
        case_id = normalize_case_id(record.get("id"))
        if not case_id:
            raise ValueError(f"新版 test 第 {index + 1} 条记录缺少 id")
        if case_id in records_by_id:
            raise ValueError(f"新版 test 存在重复 id: {record.get('id')}")
        records_by_id[case_id] = record

    old_ids: list[str] = []
    seen_old_ids: set[str] = set()
    for index, old_id in enumerate(old_dataset["test_rq2"]["id"]):
        case_id = normalize_case_id(old_id)
        if not case_id:
            raise ValueError(f"旧版 test_rq2 第 {index + 1} 条记录缺少 id")
        if case_id in seen_old_ids:
            raise ValueError(f"旧版 test_rq2 存在重复 id: {old_id}")
        seen_old_ids.add(case_id)
        old_ids.append(case_id)

    missing_ids = [case_id for case_id in old_ids if case_id not in records_by_id]
    if missing_ids:
        preview = ", ".join(missing_ids[:10])
        raise ValueError(
            f"旧版 test_rq2 有 {len(missing_ids)} 个 id 无法在新版 test 中找到: {preview}"
        )

    restored = [records_by_id[case_id] for case_id in old_ids]
    logger.info(
        "按旧版 test_rq2 ID 从新版 test 重建完成: %s (%d 条)",
        old_dataset_dir,
        len(restored),
    )
    return restored


def print_summary(dataset_dict: DatasetDict, output_dir: Path) -> None:
    """打印转换后的数据集摘要。"""
    print("\n" + "=" * 60)
    print("  PDP-Bench 数据集转换完成")
    print("=" * 60)
    for split_name, dataset in dataset_dict.items():
        decisions = Counter(dataset["decision"])
        print(f"  {split_name}: {len(dataset)} 条")
        for decision, count in sorted(decisions.items(), key=lambda x: -x[1]):
            print(f"    {decision}: {count}")
    print(f"\n  保存路径: {output_dir}")
    print("=" * 60)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="将 dataset_final.json 转换为 PDP-Bench HuggingFace datasets 格式"
    )
    parser.add_argument(
        "--input-file",
        default="data/public_sources/Expand/06_release/dataset_final.json",
        help=(
            "输入 JSON 文件 "
            "(default: data/public_sources/Expand/06_release/dataset_final.json)"
        ),
    )
    parser.add_argument(
        "--output-dir",
        default="data/PDP-Bench",
        help="输出目录 (default: data/PDP-Bench)",
    )
    parser.add_argument(
        "--old-dataset-dir",
        default="data/PDP-Bench_v1",
        help=(
            "提供 test_rq2 ID 和顺序的旧版本地 HuggingFace 数据集 "
            "(default: data/PDP-Bench_v1)"
        ),
    )
    args = parser.parse_args()

    input_file = Path(args.input_file)
    output_dir = Path(args.output_dir)

    if not input_file.is_file():
        raise FileNotFoundError(f"输入文件不存在: {input_file}")

    logger.info(f"读取数据: {input_file}")
    records = load_json(input_file)
    logger.info(f"读取完成: {len(records)} 条")

    splits: dict[str, Dataset] = {
        "test": Dataset.from_list(records, features=FEATURES),
    }

    rq2_records = restore_test_rq2(records, Path(args.old_dataset_dir))
    splits["test_rq2"] = Dataset.from_list(rq2_records, features=FEATURES)

    dataset_dict = DatasetDict(splits)

    dataset_dict.save_to_disk(str(output_dir))
    logger.info(f"数据集已保存至: {output_dir}")
    print_summary(dataset_dict, output_dir)


if __name__ == "__main__":
    main()
