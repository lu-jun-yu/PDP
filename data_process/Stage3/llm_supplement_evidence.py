#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
为 Stage3 待精炼案件补充事实部分的证据清单。

输入：
  - data/public_sources/Stage3/dataset_refinement_flagged.json
  - data/public_sources/Stage3/dataset_refinement_flagged_supplement.json
  - data/public_sources/Stage3/dataset_reviewed.json
    其中已经处理过的存疑不起诉案件用于跳过 LLM 补充。

few-shot 来源：
  - data/public_sources/Stage2/dataset_reviewed_merged.json

输出：
  - data/public_sources/Stage3/dataset_refinement_evidence.json
    JSON list，每条仅包含：id、fact、evidence、decision、
    raw_reasoning_and_decision、是否已经review。

脚本默认启用 checkpoint 续跑。运行未完成时保留 checkpoint；全部输入均成功处理且
最终 JSON 完整落盘后自动删除 checkpoint。LLM 生成结果仅是待人工审核的候选证据
清单；"是否已经review" 固定写为 0。
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from openai import AsyncOpenAI


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
STAGE2_DIR = PROJECT_ROOT / "data" / "public_sources" / "Stage2"
STAGE3_DIR = PROJECT_ROOT / "data" / "public_sources" / "Stage3"

DEFAULT_INPUTS = (
    STAGE3_DIR / "dataset_refinement_flagged.json",
    STAGE3_DIR / "dataset_refinement_flagged_supplement.json",
)
DEFAULT_SKIP_REVIEWED = STAGE3_DIR / "dataset_reviewed.json"
DEFAULT_EXAMPLE_SOURCE = STAGE2_DIR / "dataset_reviewed_merged.json"
DEFAULT_OUTPUT = STAGE3_DIR / "dataset_refinement_evidence.json"

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_MODEL = "z-ai/glm-5.1"
DEFAULT_CONCURRENCY = 20
DEFAULT_MAX_OUTPUT_TOKENS = 8192
DEFAULT_REASONING_MAX_TOKENS = 6144
DEFAULT_MAX_RETRIES = 4
DEFAULT_RETRY_ROUNDS = 2
DEFAULT_API_TIMEOUT = 180.0
DEFAULT_SAVE_EVERY = 20
DEFAULT_FEW_SHOT_COUNT = 3
DEFAULT_ATOMIC_WRITE_RETRIES = 8
DEFAULT_ATOMIC_WRITE_RETRY_SLEEP = 0.25

OUTPUT_FIELDS = (
    "id",
    "fact",
    "evidence",
    "decision",
    "raw_reasoning_and_decision",
    "是否已经review",
)

EVIDENCE_HEADING = "认定上述事实的证据如下："
FORBIDDEN_VAGUE_EVIDENCE_PHRASES = (
    "相关证明材料",
    "有关证明材料",
    "其他相关材料",
    "其他有关材料",
)

EVIDENCE_MARKER_PATTERN = re.compile(
    r"(?:认定|证明)上述事实的证据(?:如下|有|包括)?\s*[：:]\s*"
)
EVIDENCE_ITEM_PATTERN = re.compile(
    r"(?:^|[\n；;])\s*(?:\d+[.、]|[（(]\d+[）)])\s*",
    re.MULTILINE,
)

SYSTEM_PROMPT = """
你是中文刑事检察文书的数据标注助手。你的任务是依据一条案件记录中的 `fact` 和
`raw_reasoning_and_decision`，为事实部分生成一份简洁、规范、可供人工复核的证据清单。

要求：
1. 只生成证据清单，不改写事实，不复述处理结论。
2. 只列出输入中明确提及或由原文表达直接指向的证据材料。例如“某机构出具鉴定结果”
   可整理为相应鉴定意见，“某法院判决认定”可整理为该判决书；不能仅因某项事实通常
   需要某类证据证明，就推测案卷中存在该证据。
   特别注意：原文写明被害人人数、人员死亡、发生赔偿、取得谅解或某事实已被查证，
   只是在陈述事实，不等于原文提及了被害人陈述、尸检意见、赔偿凭证或谅解书。只有
   出现“供述、陈述、证言、记录、明细、判决书、鉴定、笔录、照片、电子数据”等材料
   形态，或“某机构出具/认定”等明确指向材料的表述时，才能列为证据。
3. 禁止使用常见办案模板补齐证据。户籍证明、到案经过、受案登记表、立案决定书、驾驶
   证、行驶证、犯罪嫌疑人供述、证人证言、被害人陈述、鉴定意见、勘验笔录等，只有在
   当前输入明确提及或直接指向时才能列出。
   原文仅描述“查获、扣押、退赔、报案、登记、备案、归档”等行为时，不得擅自改写成
   “扣押清单、退赔凭证、报案记录、登记表”等具体文书。确需列出相关实物或信息时，
   应忠实沿用原文表述，例如写“公安机关扣押的涉案物品”，不得补造文书名称。
   事实叙述中仅仅出现、使用或经过的物品、车辆、地点，不等于这些对象已经成为物证；
   只有原文明示该对象被查获、扣押、提取、送检、辨认等，才能将其列为证据。
4. 不得虚构输入中没有依据的证人、文书、鉴定、侦查行为或其他材料，也不得把事实陈述
   本身转换成并未出现的证据名称。输入依据不足时，宁可只列一两项，不得为增加数量而
   补造材料。
   但清单不得为空，必须至少列出一项有原文依据的证据。原文出现下列明确表达时，应作
   最小限度的证据归纳：
   - “如实供述、供述称、坦白、自愿认罪认罚”等，归纳为犯罪嫌疑人供述与辩解；
   - “某人陈述、证实、指认”等，按原文身份归纳为相应陈述、证言或辨认笔录；
   - “经某机构鉴定/检验”等，归纳为该机构的鉴定意见或检验材料；
   - “通过微信、银行转账”等，归纳为相应转账信息或交易记录；
   - “公安机关查获/扣押某物”等，只列被查获/扣押的实物，不补写扣押清单。
   - 原文表明某人已经到案、投案、归案、被抓获、被传唤到案或接受调查时，可以归纳为
     该人员的供述与辩解，并应沿用原文姓名，例如“犯罪嫌疑人张某某的供述与辩解”。
   严禁使用“相关证明材料、有关证明材料、其他相关材料、其他有关材料”等无法核验的
   模糊兜底条目；必须尽量写明证据类别、证据名称或供述人员。
5. 同一材料只列一次，不得同时归入书证和电子数据等多个类别。
6. 证据只证明案件事实，不得写入“证据确实、充分”“足以认定”“应当起诉/不起诉”等
   结论性评价，也不得直接泄露案件决定。
7. `evidence` 必须以“认定上述事实的证据如下：”开头。只有一项证据时直接写证据内容，
   不加数字编号；有两项及以上时使用 `1. ...；\n2. ...；` 的编号清单格式。项目数量以
   输入依据为准。
8. few-shot 范例的输入保留了其原文证据段落，仅用于示范如何忠实抽取和整理已有证据，
   不表示可以从事实叙述中推测同类材料。不得把范例中的材料照搬到当前案件。

你可以在内部进行推理。最终答复的最后一段必须是可由 json.loads 解析的 JSON 对象，
JSON 后不得再输出文字，也不要使用 Markdown 代码块。JSON 结构只能是：
{"evidence": "认定上述事实的证据如下：\n1. ...；\n2. ...。"}
""".strip()

USER_TEMPLATE = """
请为以下案件记录补充证据清单。证据清单中不得出现案件决定或针对案件决定的结论性
评价。

{record_json}
""".strip()


@dataclass(frozen=True)
class LLMOptions:
    max_output_tokens: int
    reasoning_max_tokens: int
    max_retries: int
    enable_thinking: bool


@dataclass
class IncrementalWriter:
    output_path: Path
    checkpoint_path: Path
    records_by_id: dict[str, dict[str, Any]]
    input_order: list[str]
    annotations_by_id: dict[str, dict[str, Any]]
    save_every: int = DEFAULT_SAVE_EVERY
    dirty_count: int = 0
    success_count: int = 0
    fail_count: int = 0

    def on_result(self, result: dict[str, Any]) -> None:
        if not result.get("ok"):
            self.fail_count += 1
            return

        case_id = normalize_case_id(result.get("id"))
        row = result.get("row")
        if not case_id or not isinstance(row, dict):
            self.fail_count += 1
            return

        self.success_count += 1
        self.annotations_by_id[case_id] = row
        append_checkpoint_line(
            self.checkpoint_path,
            {
                **row,
                "_input_digest": result.get("input_digest", ""),
            },
        )
        self.dirty_count += 1
        if self.save_every <= 1 or self.dirty_count >= self.save_every:
            self.flush()

    def build_output_rows(self) -> list[dict[str, Any]]:
        return [
            self.annotations_by_id[case_id]
            for case_id in self.input_order
            if case_id in self.annotations_by_id
        ]

    def flush(self, force: bool = False) -> None:
        if self.dirty_count <= 0 and not force:
            return
        write_json(self.output_path, self.build_output_rows())
        self.dirty_count = 0


def normalize_case_id(value: Any) -> str:
    return str(value or "").replace("〔", "[").replace("〕", "]").strip()


def normalize_text_block(value: Any) -> str:
    text = str(value or "")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\ufeff", "").replace("\xa0", " ").replace("\u3000", " ")
    text = re.sub(r"[\u2000-\u200f\u2028\u2029\u202f\u205f]", " ", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def normalize_input_record(record: dict[str, Any]) -> dict[str, str]:
    return {
        "id": str(record.get("id") or "").strip(),
        "fact": normalize_text_block(record.get("fact")),
        "decision": str(record.get("decision") or "").strip(),
        "raw_reasoning_and_decision": normalize_text_block(
            record.get("raw_reasoning_and_decision")
        ),
    }


def input_digest(record: dict[str, Any]) -> str:
    payload = json.dumps(
        {
            "id": record.get("id", ""),
            "fact": record.get("fact", ""),
            "decision": record.get("decision", ""),
            "raw_reasoning_and_decision": record.get(
                "raw_reasoning_and_decision", ""
            ),
        },
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_json_list(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"输入文件不存在: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"文件应为 JSON list: {path}")
    if any(not isinstance(item, dict) for item in data):
        raise ValueError(f"文件包含非 JSON object 记录: {path}")
    return data


def load_and_merge_inputs(paths: list[Path]) -> tuple[list[dict[str, str]], int]:
    records: list[dict[str, str]] = []
    seen: dict[str, dict[str, str]] = {}
    duplicate_count = 0

    for path in paths:
        for raw_record in load_json_list(path):
            record = normalize_input_record(raw_record)
            case_id = normalize_case_id(record["id"])
            if not case_id:
                raise ValueError(f"发现缺少 id 的记录: {path}")
            if not record["fact"]:
                raise ValueError(f"案件 {record['id']} 的 fact 为空: {path}")
            if not record["raw_reasoning_and_decision"]:
                raise ValueError(
                    f"案件 {record['id']} 的 raw_reasoning_and_decision 为空: {path}"
                )

            previous = seen.get(case_id)
            if previous is not None:
                duplicate_count += 1
                changed = [
                    field
                    for field in ("fact", "decision", "raw_reasoning_and_decision")
                    if previous[field] != record[field]
                ]
                if changed:
                    logger.warning(
                        "重复案号 %s 在后续输入中的字段不同（%s）；保留前一个输入版本",
                        record["id"],
                        ", ".join(changed),
                    )
                continue

            seen[case_id] = record
            records.append(record)

    return records, duplicate_count


def load_reviewed_suspicious_nonprosecution_ids(path: Path) -> set[str]:
    skip_ids: set[str] = set()
    for index, record in enumerate(load_json_list(path)):
        if str(record.get("decision") or "").strip() != "存疑不起诉":
            continue
        case_id = normalize_case_id(record.get("id"))
        if not case_id:
            raise ValueError(f"{path} 第 {index + 1} 条存疑不起诉记录缺少 id")
        if case_id in skip_ids:
            raise ValueError(f"{path} 中存疑不起诉记录存在重复 id: {record.get('id')}")
        skip_ids.add(case_id)
    return skip_ids


def split_fact_and_evidence(fact: str) -> tuple[str, str] | None:
    match = EVIDENCE_MARKER_PATTERN.search(fact)
    if match is None:
        return None
    narrative = normalize_text_block(fact[: match.start()])
    evidence = normalize_text_block(fact[match.end() :])
    if not narrative or not evidence:
        return None
    return narrative, evidence


def evidence_example_score(evidence: str) -> tuple[int, int, int]:
    item_count = len(EVIDENCE_ITEM_PATTERN.findall(evidence))
    has_multiple_lines = int(evidence.count("\n") >= 2)
    preferred_length = -abs(len(evidence) - 260)
    return -abs(item_count - 6), has_multiple_lines, preferred_length


def select_few_shot_examples(
    source_path: Path,
    count: int,
) -> list[dict[str, str]]:
    candidates_by_decision: dict[str, list[dict[str, str]]] = {}
    for raw_record in load_json_list(source_path):
        record = normalize_input_record(raw_record)
        split = split_fact_and_evidence(record["fact"])
        if split is None:
            continue
        narrative, evidence = split
        item_count = len(EVIDENCE_ITEM_PATTERN.findall(evidence))
        if item_count < 3 or not (60 <= len(evidence) <= 1000):
            continue
        if len(narrative) > 2200:
            continue
        candidate = {
            **record,
            "fact": narrative,
            "full_fact": normalize_text_block(raw_record.get("fact")),
            "evidence": evidence,
        }
        candidates_by_decision.setdefault(record["decision"], []).append(candidate)

    preferred_decisions = ("起诉", "相对不起诉", "法定不起诉", "存疑不起诉")
    selected: list[dict[str, str]] = []
    for decision in preferred_decisions:
        candidates = candidates_by_decision.get(decision, [])
        if not candidates:
            continue
        selected.append(
            max(candidates, key=lambda item: evidence_example_score(item["evidence"]))
        )
        if len(selected) >= count:
            break

    if len(selected) < count:
        raise ValueError(
            f"few-shot 来源仅找到 {len(selected)} 条合格且决定类型不同的范例，"
            f"少于要求的 {count} 条: {source_path}"
        )
    return selected


def build_example_messages(example: dict[str, str]) -> list[dict[str, str]]:
    example_input = {
        "fact": example["full_fact"],
        "raw_reasoning_and_decision": example["raw_reasoning_and_decision"],
    }
    return [
        {
            "role": "user",
            "content": USER_TEMPLATE.format(
                record_json=json.dumps(example_input, ensure_ascii=False, indent=2)
            ),
        },
        {
            "role": "assistant",
            "content": json.dumps(
                {"evidence": f"{EVIDENCE_HEADING}\n{example['evidence']}"},
                ensure_ascii=False,
            ),
        },
    ]


def build_messages(
    record: dict[str, str],
    examples: list[dict[str, str]],
) -> list[dict[str, str]]:
    messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
    for example in examples:
        messages.extend(build_example_messages(example))

    prompt_record = {
        "fact": record["fact"],
        "raw_reasoning_and_decision": record["raw_reasoning_and_decision"],
    }
    messages.append(
        {
            "role": "user",
            "content": USER_TEMPLATE.format(
                record_json=json.dumps(prompt_record, ensure_ascii=False, indent=2)
            ),
        }
    )
    return messages


def _strip_think_block(text: str) -> str:
    think_end = text.find("</think>")
    if think_end != -1:
        return text[think_end + len("</think>") :].strip()
    return text.strip()


def _extract_last_balanced_json_object(text: str) -> str | None:
    candidates: list[str] = []
    for start, ch in enumerate(text):
        if ch != "{":
            continue
        depth = 0
        in_string = False
        escaped = False
        for index in range(start, len(text)):
            current = text[index]
            if in_string:
                if escaped:
                    escaped = False
                elif current == "\\":
                    escaped = True
                elif current == '"':
                    in_string = False
                continue
            if current == '"':
                in_string = True
            elif current == "{":
                depth += 1
            elif current == "}":
                depth -= 1
                if depth == 0:
                    candidates.append(text[start : index + 1])
                    break
    return candidates[-1] if candidates else None


def parse_json_object(text: str) -> dict[str, Any] | None:
    cleaned = _strip_think_block(text).replace("\ufeff", "").strip()
    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        pass

    balanced = _extract_last_balanced_json_object(cleaned)
    if balanced is not None:
        try:
            parsed = json.loads(balanced)
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            pass

    without_fences = re.sub(r"```(?:json)?\s*", "", cleaned).replace("```", "")
    try:
        parsed = json.loads(without_fences)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None


def normalize_evidence(value: Any) -> str:
    if isinstance(value, list):
        items = [normalize_text_block(item) for item in value]
        items = [item for item in items if item]
        if len(items) == 1:
            return f"{EVIDENCE_HEADING}\n{items[0].rstrip('；;。')}。"
        evidence_list = "\n".join(
            f"{index}. {item.rstrip('；;。')}；"
            for index, item in enumerate(items, 1)
        )
        return f"{EVIDENCE_HEADING}\n{evidence_list}"
    return normalize_text_block(value)


def build_output_row(record: dict[str, str], llm_obj: dict[str, Any]) -> dict[str, Any]:
    evidence = normalize_evidence(llm_obj.get("evidence"))
    if not evidence:
        raise ValueError("LLM 返回的 evidence 为空")
    if len(evidence) > 5000:
        raise ValueError(f"LLM 返回的 evidence 异常过长: {len(evidence)} 字符")
    if not evidence.startswith(EVIDENCE_HEADING):
        raise ValueError(f"LLM 返回的 evidence 缺少固定引导句：{EVIDENCE_HEADING}")
    evidence_body = evidence[len(EVIDENCE_HEADING) :].strip()
    if not evidence_body:
        raise ValueError("LLM 返回的 evidence 清单为空")
    vague_phrase = next(
        (
            phrase
            for phrase in FORBIDDEN_VAGUE_EVIDENCE_PHRASES
            if phrase in evidence_body
        ),
        None,
    )
    if vague_phrase is not None:
        raise ValueError(f"LLM 返回了模糊证据条目: {vague_phrase}")
    numbered_items = EVIDENCE_ITEM_PATTERN.findall(evidence_body)
    if len(numbered_items) == 1:
        evidence_body = re.sub(
            r"^\s*(?:1[.、]|[（(]1[）)])\s*",
            "",
            evidence_body,
            count=1,
        ).strip()
    if not numbered_items and ("\n" in evidence_body or evidence_body.count("；") > 1):
        raise ValueError("多项证据必须使用数字编号")
    evidence = f"{EVIDENCE_HEADING}\n{evidence_body}"
    return {
        "id": record["id"],
        "fact": record["fact"],
        "evidence": evidence,
        "decision": record["decision"],
        "raw_reasoning_and_decision": record["raw_reasoning_and_decision"],
        "是否已经review": 0,
    }


async def call_llm_json(
    client: AsyncOpenAI,
    messages: list[dict[str, str]],
    model: str,
    semaphore: asyncio.Semaphore,
    llm_options: LLMOptions,
    tag: str,
) -> tuple[dict[str, Any] | None, str, str]:
    last_raw = ""
    last_error = ""
    for attempt in range(llm_options.max_retries):
        async with semaphore:
            try:
                kwargs: dict[str, Any] = {
                    "model": model,
                    "messages": messages,
                    "max_tokens": llm_options.max_output_tokens,
                }
                if llm_options.enable_thinking and llm_options.reasoning_max_tokens > 0:
                    kwargs["extra_body"] = {
                        "reasoning": {"max_tokens": llm_options.reasoning_max_tokens}
                    }
                response = await client.chat.completions.create(**kwargs)
                if not response.choices:
                    raise RuntimeError("OpenRouter returned empty choices")
                last_raw = response.choices[0].message.content or ""
                parsed = parse_json_object(last_raw)
                if parsed is not None:
                    return parsed, last_raw, ""
                logger.warning(
                    "[%s] 第%s次 JSON 解析失败: %s...",
                    tag,
                    attempt + 1,
                    last_raw[:180],
                )
            except Exception as exc:
                last_error = str(exc)
                logger.warning("[%s] API 错误（第%s次）: %s", tag, attempt + 1, exc)
        if attempt < llm_options.max_retries - 1:
            await asyncio.sleep(2**attempt)
    return None, last_raw, last_error


async def process_one_record(
    index: int,
    record: dict[str, str],
    examples: list[dict[str, str]],
    client: AsyncOpenAI,
    model: str,
    semaphore: asyncio.Semaphore,
    llm_options: LLMOptions,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "index": index,
        "id": record["id"],
        "input_digest": input_digest(record),
        "ok": False,
        "error": "",
    }
    llm_obj, raw_response, api_error = await call_llm_json(
        client=client,
        messages=build_messages(record, examples),
        model=model,
        semaphore=semaphore,
        llm_options=llm_options,
        tag=f"{index + 1}/{record['id']}",
    )
    if llm_obj is None:
        result["error"] = (
            f"LLM 调用失败: {api_error}"
            if api_error and not raw_response
            else "LLM 返回 JSON 解析失败"
        )
        return result

    try:
        result["row"] = build_output_row(record, llm_obj)
    except ValueError as exc:
        result["error"] = str(exc)
        logger.warning(
            "[%s/%s] 输出校验失败: %s；原始响应: %s",
            index + 1,
            record["id"],
            exc,
            raw_response[:500].replace("\n", " "),
        )
        return result
    result["ok"] = True
    return result


def format_duration(seconds: float) -> str:
    total_seconds = max(0, round(seconds))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        return f"{hours}小时{minutes:02d}分{seconds:02d}秒"
    if minutes:
        return f"{minutes}分{seconds:02d}秒"
    return f"{seconds}秒"


async def run_all(
    pending: list[tuple[int, dict[str, str]]],
    examples: list[dict[str, str]],
    client: AsyncOpenAI,
    model: str,
    concurrency: int,
    llm_options: LLMOptions,
    on_result: Callable[[dict[str, Any]], None],
) -> list[dict[str, Any]]:
    semaphore = asyncio.Semaphore(concurrency)

    async def run_one(item: tuple[int, dict[str, str]]) -> dict[str, Any]:
        index, record = item
        return await process_one_record(
            index=index,
            record=record,
            examples=examples,
            client=client,
            model=model,
            semaphore=semaphore,
            llm_options=llm_options,
        )

    tasks = [asyncio.create_task(run_one(item)) for item in pending]
    results: list[dict[str, Any]] = []
    started_at = time.time()
    succeeded = 0
    try:
        for completed, task in enumerate(asyncio.as_completed(tasks), 1):
            result = await task
            results.append(result)
            on_result(result)
            if result.get("ok"):
                succeeded += 1
            if completed % max(1, min(20, len(tasks))) == 0 or completed == len(tasks):
                elapsed = time.time() - started_at
                remaining_count = len(tasks) - completed
                eta_seconds = elapsed / completed * remaining_count
                throughput_per_minute = completed / elapsed * 60 if elapsed > 0 else 0.0
                logger.info(
                    "运行进度: %s/%s（成功 %s，失败 %s） 速度: %.2f 条/分钟 预计剩余: %s",
                    completed,
                    len(tasks),
                    succeeded,
                    completed - succeeded,
                    throughput_per_minute,
                    format_duration(eta_seconds),
                )
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
    logger.info("本批完成: %s 条，用时 %.1fs", len(results), time.time() - started_at)
    return results


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(
        f"{path.name}.{os.getpid()}.{int(time.time() * 1000)}.tmp"
    )
    temporary_path.write_text(text, encoding="utf-8")
    last_error: PermissionError | None = None
    for attempt in range(DEFAULT_ATOMIC_WRITE_RETRIES):
        try:
            temporary_path.replace(path)
            return
        except PermissionError as exc:
            last_error = exc
            if attempt < DEFAULT_ATOMIC_WRITE_RETRIES - 1:
                time.sleep(DEFAULT_ATOMIC_WRITE_RETRY_SLEEP * (attempt + 1))
    if last_error is not None:
        raise last_error


def write_json(path: Path, rows: list[dict[str, Any]]) -> None:
    atomic_write_text(path, json.dumps(rows, ensure_ascii=False, indent=2))


def append_checkpoint_line(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_checkpoint(
    path: Path,
    records_by_id: dict[str, dict[str, str]],
) -> dict[str, dict[str, Any]]:
    annotations: dict[str, dict[str, Any]] = {}
    if not path.is_file():
        return annotations

    stale_count = 0
    malformed_count = 0
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            checkpoint_row = json.loads(line)
        except json.JSONDecodeError:
            malformed_count += 1
            logger.warning("忽略 checkpoint 第 %s 行的无效 JSON", line_number)
            continue
        if not isinstance(checkpoint_row, dict):
            malformed_count += 1
            continue
        case_id = normalize_case_id(checkpoint_row.get("id"))
        record = records_by_id.get(case_id)
        if record is None:
            stale_count += 1
            continue
        if checkpoint_row.get("_input_digest") != input_digest(record):
            stale_count += 1
            logger.warning("忽略输入内容已变化的 checkpoint: %s", record["id"])
            continue
        if not checkpoint_row.get("evidence"):
            malformed_count += 1
            continue
        if any(field not in checkpoint_row for field in OUTPUT_FIELDS):
            malformed_count += 1
            continue
        annotations[case_id] = {
            field: checkpoint_row[field]
            for field in OUTPUT_FIELDS
            if field in checkpoint_row
        }

    if stale_count or malformed_count:
        logger.warning(
            "checkpoint 中忽略 %s 条过期记录、%s 条无效记录",
            stale_count,
            malformed_count,
        )
    return annotations


def cleanup_checkpoint_if_complete(
    checkpoint_path: Path,
    output_path: Path,
    completed_count: int,
    total_count: int,
) -> bool:
    """仅在最终输出完整时删除 checkpoint。"""
    if completed_count != total_count:
        return False

    output_rows = load_json_list(output_path)
    if len(output_rows) != total_count:
        raise RuntimeError(
            f"最终输出记录数异常，不清理 checkpoint: "
            f"output={len(output_rows)}, expected={total_count}"
        )

    if checkpoint_path.is_file():
        checkpoint_path.unlink()
        logger.info("全部记录处理完成，已自动删除 checkpoint: %s", checkpoint_path)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stage3：使用 LLM 为待精炼案件补充证据清单，供人工审核"
    )
    parser.add_argument(
        "--inputs",
        nargs="+",
        default=[str(path) for path in DEFAULT_INPUTS],
        help="一个或多个输入 JSON；重复案号按参数顺序保留第一个版本",
    )
    parser.add_argument(
        "--example-source",
        default=str(DEFAULT_EXAMPLE_SOURCE),
        help="规范证据清单 few-shot 来源",
    )
    parser.add_argument(
        "--skip-reviewed",
        default=str(DEFAULT_SKIP_REVIEWED),
        help="从中读取已处理的存疑不起诉案号，并跳过这些案件",
    )
    parser.add_argument("--few-shot-count", type=int, default=DEFAULT_FEW_SHOT_COUNT)
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT), help="输出 JSON 文件")
    parser.add_argument(
        "--checkpoint",
        default="",
        help="checkpoint JSONL；为空时由 --output 推导为 *_checkpoint.jsonl",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL, help="OpenRouter 模型 id")
    parser.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY)
    parser.add_argument("--max-output-tokens", type=int, default=DEFAULT_MAX_OUTPUT_TOKENS)
    parser.add_argument(
        "--reasoning-max-tokens",
        type=int,
        default=DEFAULT_REASONING_MAX_TOKENS,
    )
    parser.add_argument(
        "--disable-thinking",
        action="store_true",
        help="关闭推理；默认开启，reasoning token budget 为 6144",
    )
    parser.add_argument("--max-retries", type=int, default=DEFAULT_MAX_RETRIES)
    parser.add_argument("--retry-rounds", type=int, default=DEFAULT_RETRY_ROUNDS)
    parser.add_argument("--api-timeout", type=float, default=DEFAULT_API_TIMEOUT)
    parser.add_argument("--save-every", type=int, default=DEFAULT_SAVE_EVERY)
    parser.add_argument("--max-samples", type=int, default=0, help="0 表示处理全部")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="只校验输入、重复案号和 few-shot，不调用 API、不写文件",
    )
    resume_group = parser.add_mutually_exclusive_group()
    resume_group.add_argument("--resume", dest="resume", action="store_true")
    resume_group.add_argument(
        "--fresh",
        dest="resume",
        action="store_false",
        help="不读取已有 checkpoint；若文件已存在则拒绝运行，不会自动删除",
    )
    parser.set_defaults(resume=True)
    args = parser.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    input_paths = [Path(path) for path in args.inputs]
    output_path = Path(args.output)
    checkpoint_path = (
        Path(args.checkpoint)
        if args.checkpoint
        else output_path.with_name(f"{output_path.stem}_checkpoint.jsonl")
    )
    all_records, duplicate_count = load_and_merge_inputs(input_paths)
    skip_reviewed_path = Path(args.skip_reviewed)
    skip_ids = load_reviewed_suspicious_nonprosecution_ids(skip_reviewed_path)
    records = [
        record
        for record in all_records
        if normalize_case_id(record["id"]) not in skip_ids
    ]
    skipped_count = len(all_records) - len(records)
    few_shot_count = max(1, args.few_shot_count)
    examples = select_few_shot_examples(Path(args.example_source), few_shot_count)

    logger.info("输入文件: %s", ", ".join(str(path) for path in input_paths))
    logger.info(
        "输入记录: %s 条唯一案件（忽略后续重复案号 %s 条）",
        len(all_records),
        duplicate_count,
    )
    logger.info(
        "已审核存疑不起诉跳过来源: %s（共 %s 个案号，本次跳过 %s 条）",
        skip_reviewed_path,
        len(skip_ids),
        skipped_count,
    )
    logger.info("实际待补充证据: %s 条", len(records))
    logger.info(
        "few-shot: %s",
        ", ".join(f"{item['id']}（{item['decision']}）" for item in examples),
    )
    logger.info("输出: %s", output_path)
    logger.info("checkpoint: %s", checkpoint_path)
    if args.dry_run:
        logger.info("dry-run 校验完成；未调用 API，未写入文件")
        return

    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise SystemExit("请设置环境变量 OPENROUTER_API_KEY")

    input_order = [normalize_case_id(record["id"]) for record in records]
    records_by_id = {
        normalize_case_id(record["id"]): record
        for record in records
    }
    if args.resume:
        annotations_by_id = load_checkpoint(checkpoint_path, records_by_id)
    else:
        if checkpoint_path.exists():
            raise SystemExit(
                f"--fresh 不会自动删除已有 checkpoint: {checkpoint_path}\n"
                "请手动移动/删除该文件，或通过 --checkpoint 指定新路径。"
            )
        annotations_by_id = {}

    done_ids = set(annotations_by_id)
    pending = [
        (index, record)
        for index, record in enumerate(records)
        if normalize_case_id(record["id"]) not in done_ids
    ]
    pre_skipped = len(records) - len(pending)
    if args.max_samples > 0:
        pending = pending[: args.max_samples]

    writer = IncrementalWriter(
        output_path=output_path,
        checkpoint_path=checkpoint_path,
        records_by_id=records_by_id,
        input_order=input_order,
        annotations_by_id=annotations_by_id,
        save_every=max(1, args.save_every),
    )
    logger.info(
        "模型: %s  并发: %s  temperature: API default  thinking: %s  reasoning_tokens: %s",
        args.model,
        max(1, args.concurrency),
        "on" if not args.disable_thinking else "off",
        max(0, args.reasoning_max_tokens),
    )
    if args.resume:
        logger.info("默认续跑已启用，跳过 %s 条已完成记录", pre_skipped)
    else:
        logger.info("fresh 模式：不读取旧 checkpoint")

    if not pending:
        writer.flush(force=True)
        logger.info("没有待处理记录；输出共 %s 条", len(writer.build_output_rows()))
        cleanup_checkpoint_if_complete(
            checkpoint_path=checkpoint_path,
            output_path=output_path,
            completed_count=len(writer.annotations_by_id),
            total_count=len(records),
        )
        return

    client = AsyncOpenAI(
        base_url=OPENROUTER_BASE_URL,
        api_key=api_key,
        timeout=args.api_timeout,
        max_retries=0,
    )
    llm_options = LLMOptions(
        max_output_tokens=max(1, args.max_output_tokens),
        reasoning_max_tokens=max(0, args.reasoning_max_tokens),
        max_retries=max(1, args.max_retries),
        enable_thinking=not args.disable_thinking,
    )

    remaining = pending
    retry_rounds = max(0, args.retry_rounds)
    interrupted = False
    try:
        for retry_round in range(retry_rounds + 1):
            if not remaining:
                break
            if retry_round > 0:
                backoff = min(30, 5 * retry_round)
                logger.info(
                    "失败样本整体重试第 %s/%s 轮：%s 条（等待 %ss）",
                    retry_round,
                    retry_rounds,
                    len(remaining),
                    backoff,
                )
                time.sleep(backoff)
            results = asyncio.run(
                run_all(
                    pending=remaining,
                    examples=examples,
                    client=client,
                    model=args.model,
                    concurrency=max(1, args.concurrency),
                    llm_options=llm_options,
                    on_result=writer.on_result,
                )
            )
            failed_indices = [result["index"] for result in results if not result["ok"]]
            remaining = [(index, records[index]) for index in failed_indices]
    except KeyboardInterrupt:
        interrupted = True
        logger.warning("检测到中断；已完成结果将落盘，可直接重新运行续跑")
    finally:
        writer.flush(force=True)

    if remaining:
        logger.warning("仍有 %s 条失败，未写入 checkpoint，可在下次运行时续跑", len(remaining))
        for index, record in remaining[:20]:
            logger.warning("  未完成: %s（index=%s）", record["id"], index)
    logger.info("当前输出: %s/%s 条", len(writer.build_output_rows()), len(records))
    if interrupted:
        sys.exit(130)
    cleanup_checkpoint_if_complete(
        checkpoint_path=checkpoint_path,
        output_path=output_path,
        completed_count=len(writer.annotations_by_id),
        total_count=len(records),
    )


if __name__ == "__main__":
    main()
