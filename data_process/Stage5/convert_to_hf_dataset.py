#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
convert_to_hf_dataset.py

将筛选后的发布数据转换为 HuggingFace datasets
Arrow 格式，保存为本地 PDP-Bench 数据集。test split 包含全部新版数据；test_rq2
按同目录 test_rq2_ids.json 的案号顺序从 test 中选取。

已完成筛选且符合发布版类别配额时使用它。其他输入请显式指定 --input-file。

Usage:
    python data_process/Stage5/convert_to_hf_dataset.py
    python data_process/Stage5/convert_to_hf_dataset.py \
        --input-file data/public_sources/Expand/06_release/dataset_final.json \
        --output-dir data/PDP-Bench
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

SOURCE_DIR = Path("data/public_sources")
RELEASE_FILE = SOURCE_DIR / "Expand/06_release/dataset_final.json"
STAGE4_FILE = SOURCE_DIR / "Stage4/dataset_final.json"
RELEASE_COUNTS = {"起诉": 3160, "相对不起诉": 569, "存疑不起诉": 121, "法定不起诉": 100}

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
    """统一案号括号表示，用于匹配固定案号。"""
    return str(value or "").replace("〔", "[").replace("〕", "]").strip()


def restore_test_rq2(records: list[dict]) -> list[dict]:
    """按固定案号顺序从 test 中选取四类各 25 条记录。"""
    ids_file = Path(__file__).with_name("test_rq2_ids.json")
    ids = json.loads(ids_file.read_text(encoding="utf-8"))
    if not isinstance(ids, list) or len(ids) != 100 or not all(isinstance(i, str) for i in ids):
        raise ValueError(f"{ids_file} 应包含 100 个案号字符串")
    ids = [normalize_case_id(i) for i in ids]
    if not all(ids) or len(set(ids)) != len(ids):
        raise ValueError(f"{ids_file} 存在空案号或重复案号")

    records_by_id: dict[str, dict] = {}
    for index, record in enumerate(records):
        case_id = normalize_case_id(record.get("id"))
        if not case_id:
            raise ValueError(f"新版 test 第 {index + 1} 条记录缺少 id")
        if case_id in records_by_id:
            raise ValueError(f"新版 test 存在重复 id: {record.get('id')}")
        records_by_id[case_id] = record

    missing_ids = [case_id for case_id in ids if case_id not in records_by_id]
    if missing_ids:
        raise ValueError(f"test 缺少 {len(missing_ids)} 个 test_rq2 案号: {missing_ids[:10]}")

    restored = [records_by_id[case_id] for case_id in ids]
    counts = Counter(row["decision"] for row in restored)
    if sorted(counts.values()) != [25, 25, 25, 25]:
        raise ValueError(f"test_rq2 应为四类各 25 条，实际为 {counts}")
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
        type=Path,
        help=f"输入 JSON（默认优先 {RELEASE_FILE}，其次为已筛选的 {STAGE4_FILE}）",
    )
    parser.add_argument(
        "--output-dir",
        default="data/PDP-Bench",
        help="输出目录 (default: data/PDP-Bench)",
    )
    args = parser.parse_args()

    input_file = args.input_file or (RELEASE_FILE if RELEASE_FILE.is_file() else STAGE4_FILE)
    output_dir = Path(args.output_dir)

    if not input_file.is_file():
        raise FileNotFoundError(f"输入文件不存在: {input_file}")

    logger.info(f"读取数据: {input_file}")
    records = load_json(input_file)
    if args.input_file is None:
        counts = Counter(row["decision"] for row in records)
        if counts != RELEASE_COUNTS:
            raise ValueError(
                f"{input_file} 类别分布 {dict(counts)} 与发布版 {RELEASE_COUNTS} 不符。"
                "请先完成筛选，或用 --input-file 指定已核实的输入文件。"
            )
    logger.info(f"读取完成: {len(records)} 条")

    splits: dict[str, Dataset] = {
        "test": Dataset.from_list(records, features=FEATURES),
    }

    rq2_records = restore_test_rq2(records)
    splits["test_rq2"] = Dataset.from_list(rq2_records, features=FEATURES)

    dataset_dict = DatasetDict(splits)

    dataset_dict.save_to_disk(str(output_dir))
    logger.info(f"数据集已保存至: {output_dir}")
    print_summary(dataset_dict, output_dir)


if __name__ == "__main__":
    main()
