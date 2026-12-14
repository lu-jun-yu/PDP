"""Match RQ3 documents against the held-out PDP-Bench split."""

import re
import unicodedata
from collections import defaultdict
from functools import lru_cache


DOCUMENT_TITLE = re.compile(r"^.*?(?:\u4e0d\u8d77\u8bc9\u51b3\u5b9a\u4e66|\u8d77\u8bc9\u4e66)[\s:\uff1a]*")


@lru_cache(maxsize=32768)
def normalize(text):
    return "".join(
        ch for ch in unicodedata.normalize("NFKC", text or "") if ch.isalnum()
    ).casefold()


def fact_key(row):
    return normalize(row["fact"])


def case_key(row):
    case_id = normalize(DOCUMENT_TITLE.sub("", row["id"] or ""))
    meta = row["meta"] or {}
    province = normalize(meta.get("province"))
    date = normalize(meta.get("date"))
    if case_id and province and date:
        return case_id, province, date


class TestOverlapIndex:
    def __init__(self, rows):
        self.facts = defaultdict(list)
        self.cases = defaultdict(list)
        self.ids = []
        for index, row in enumerate(rows):
            self.ids.append(row["id"])
            if key := fact_key(row):
                self.facts[key].append(index)
            if key := case_key(row):
                self.cases[key].append(index)

    def matches(self, row):
        return {
            rule: list(indices)
            for rule, indices in (
                ("fact", self.facts.get(fact_key(row))),
                ("case_id_province_date", self.cases.get(case_key(row))),
            )
            if indices
        }
