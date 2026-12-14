#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
将 Stage3 人工审核用的证据补充结果覆盖回两个 Stage2 基底，并合并输出。

默认输入：
- data/public_sources/Stage2/dataset_reviewed_merged.json
- data/public_sources/Stage2/dataset_reviewed_merged_supplement.json
- data/public_sources/Stage3/dataset_refinement_evidence_reviewed.json
- data/public_sources/Stage3/dataset_reviewed.json

处理规则：
1. 依次合并两个 Stage2 基底，保持原始记录顺序。
2. 按 id 匹配证据补充结果。
3. 将补充结果中的 fact 与 evidence 用一个换行符拼接为新的 fact。
4. 删除独立的 evidence 和“是否已经review”字段，再用补充结果的其余字段覆盖对应基底记录。
5. 筛选 dataset_reviewed.json 中的存疑不起诉案件，将其所有字段最后覆盖到对应记录。

默认输出：
- data/public_sources/Stage3/dataset_refinement.json
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
STAGE2_DIR = PROJECT_ROOT / "data" / "public_sources" / "Stage2"
STAGE3_DIR = PROJECT_ROOT / "data" / "public_sources" / "Stage3"

DEFAULT_BASES = (
    STAGE2_DIR / "dataset_reviewed_merged.json",
    STAGE2_DIR / "dataset_reviewed_merged_supplement.json",
)
DEFAULT_REFINEMENT = STAGE3_DIR / "dataset_refinement_evidence_reviewed.json"
DEFAULT_REVIEWED = STAGE3_DIR / "dataset_reviewed.json"
DEFAULT_OUTPUT = STAGE3_DIR / "dataset_refinement.json"

OUTPUT_WRITE_RETRIES = 8
OUTPUT_WRITE_RETRY_SLEEP = 0.25


def normalize_case_id(value: Any) -> str:
    return str(value or "").replace("〔", "[").replace("〕", "]").strip()


def load_json_list(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"文件不存在: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"文件内容应为 JSON list: {path}")
    for index, item in enumerate(data):
        if not isinstance(item, dict):
            raise ValueError(f"{path} 第 {index + 1} 条记录不是 JSON object")
    return data


def merge_base_records(
    paths: list[Path],
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    records_by_id: dict[str, dict[str, Any]] = {}
    ordered_ids: list[str] = []

    for path in paths:
        records = load_json_list(path)
        logger.info("读取基底: %s (%s 条)", path, len(records))
        for index, record in enumerate(records):
            case_id = normalize_case_id(record.get("id"))
            if not case_id:
                raise ValueError(f"{path} 第 {index + 1} 条记录缺少 id")
            if case_id in records_by_id:
                raise ValueError(f"两个基底中存在重复 id: {record.get('id')}")
            records_by_id[case_id] = dict(record)
            ordered_ids.append(case_id)

    return records_by_id, ordered_ids


def prepare_refinement_record(item: dict[str, Any], index: int) -> dict[str, Any]:
    case_id = normalize_case_id(item.get("id"))
    if not case_id:
        raise ValueError(f"证据补充文件第 {index + 1} 条记录缺少 id")

    fact = item.get("fact")
    evidence = item.get("evidence")
    if not isinstance(fact, str) or not fact.strip():
        raise ValueError(f"证据补充记录 fact 为空或不是字符串: {item.get('id')}")
    if not isinstance(evidence, str) or not evidence.strip():
        raise ValueError(f"证据补充记录 evidence 为空或不是字符串: {item.get('id')}")

    prepared = dict(item)
    prepared["fact"] = f"{fact.rstrip()}\n{evidence.lstrip()}"
    prepared.pop("evidence")
    prepared.pop("是否已经review", None)
    return prepared


def apply_refinement(
    records_by_id: dict[str, dict[str, Any]],
    refinement_rows: list[dict[str, Any]],
) -> int:
    seen_ids: set[str] = set()

    for index, item in enumerate(refinement_rows):
        prepared = prepare_refinement_record(item, index)
        case_id = normalize_case_id(prepared.get("id"))
        if case_id in seen_ids:
            raise ValueError(f"证据补充文件中存在重复 id: {prepared.get('id')}")
        seen_ids.add(case_id)

        base_record = records_by_id.get(case_id)
        if base_record is None:
            raise ValueError(f"证据补充记录在两个基底中均未找到: {prepared.get('id')}")
        base_record.update(prepared)

    return len(seen_ids)


def apply_reviewed_suspicious_nonprosecution(
    records_by_id: dict[str, dict[str, Any]],
    reviewed_rows: list[dict[str, Any]],
) -> int:
    seen_ids: set[str] = set()

    for index, item in enumerate(reviewed_rows):
        if str(item.get("decision") or "").strip() != "存疑不起诉":
            continue
        case_id = normalize_case_id(item.get("id"))
        if not case_id:
            raise ValueError(f"dataset_reviewed 第 {index + 1} 条存疑不起诉记录缺少 id")
        if case_id in seen_ids:
            raise ValueError(f"dataset_reviewed 中存疑不起诉记录存在重复 id: {item.get('id')}")
        seen_ids.add(case_id)

        base_record = records_by_id.get(case_id)
        if base_record is None:
            raise ValueError(
                f"dataset_reviewed 中的存疑不起诉记录在两个基底中均未找到: {item.get('id')}"
            )
        base_record.update(dict(item))

    return len(seen_ids)


def atomic_write_json(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(
        f"{path.name}.{os.getpid()}.{int(time.time() * 1000)}.tmp"
    )
    temporary_path.write_text(
        json.dumps(records, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    last_error: PermissionError | None = None
    for attempt in range(OUTPUT_WRITE_RETRIES):
        try:
            temporary_path.replace(path)
            return
        except PermissionError as exc:
            last_error = exc
            if attempt < OUTPUT_WRITE_RETRIES - 1:
                time.sleep(OUTPUT_WRITE_RETRY_SLEEP * (attempt + 1))
    if last_error is not None:
        raise last_error


def main() -> None:
    parser = argparse.ArgumentParser(
        description="把 Stage3 证据补充结果覆盖回两个 Stage2 基底并合并输出"
    )
    parser.add_argument(
        "--bases",
        nargs="+",
        default=[str(path) for path in DEFAULT_BASES],
        help="按顺序合并的一个或多个基底 JSON",
    )
    parser.add_argument(
        "--refinement",
        default=str(DEFAULT_REFINEMENT),
        help="llm_supplement_evidence.py 生成并经人工审核的 JSON",
    )
    parser.add_argument(
        "--reviewed",
        default=str(DEFAULT_REVIEWED),
        help="从中读取并最后覆盖全部存疑不起诉记录",
    )
    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT),
        help="合并后的 Stage3 JSON",
    )
    parser.add_argument("--dry-run", action="store_true", help="校验并统计，但不写文件")
    args = parser.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    records_by_id, ordered_ids = merge_base_records([Path(path) for path in args.bases])
    refinement_path = Path(args.refinement)
    refinement_rows = load_json_list(refinement_path)
    logger.info("读取证据补充结果: %s (%s 条)", refinement_path, len(refinement_rows))

    updated_count = apply_refinement(records_by_id, refinement_rows)

    reviewed_path = Path(args.reviewed)
    reviewed_rows = load_json_list(reviewed_path)
    logger.info("读取既有审核数据: %s (%s 条)", reviewed_path, len(reviewed_rows))
    reviewed_snp_count = apply_reviewed_suspicious_nonprosecution(
        records_by_id,
        reviewed_rows,
    )
    final_records = [records_by_id[case_id] for case_id in ordered_ids]

    logger.info("基底合并记录数: %s", len(final_records))
    logger.info("证据补充覆盖数: %s", updated_count)
    logger.info("既有存疑不起诉覆盖数: %s", reviewed_snp_count)
    if args.dry_run:
        logger.info("dry-run 校验完成；未写入输出文件")
        return

    output_path = Path(args.output)
    atomic_write_json(output_path, final_records)
    logger.info("写入输出: %s (%s 条)", output_path, len(final_records))


if __name__ == "__main__":
    main()
