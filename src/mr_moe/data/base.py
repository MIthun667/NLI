from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset


TASK_NAME_TO_ID = {
    "xnli": 0,
    "anli": 1,
    "commonsenseqa": 2,
}


def load_records(path: str | Path) -> list[dict[str, Any]]:
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(
            f"Missing dataset file: {file_path}. Please update the YAML config with a valid path."
        )

    if file_path.suffix == ".jsonl":
        with file_path.open("r", encoding="utf-8") as handle:
            return [json.loads(line) for line in handle if line.strip()]
    if file_path.suffix == ".json":
        with file_path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        if not isinstance(data, list):
            raise ValueError(f"Expected a list of records in {file_path}.")
        return data
    if file_path.suffix == ".csv":
        with file_path.open("r", encoding="utf-8") as handle:
            return list(csv.DictReader(handle))
    raise ValueError(f"Unsupported dataset format for {file_path}. Use jsonl, json, or csv.")


def hf_split_aliases(task_mode: str, split: str) -> list[str]:
    if task_mode == "xnli":
        return {"train": ["train"], "validation": ["validation"], "test": ["test"]}[split]
    if task_mode == "anli":
        prefix = {"train": "train", "validation": "dev", "test": "test"}[split]
        return [f"{prefix}_r1", f"{prefix}_r2", f"{prefix}_r3"]
    if task_mode == "commonsenseqa":
        return {"train": ["train"], "validation": ["validation"], "test": ["validation"]}[split]
    raise ValueError(f"Unsupported task mode for Hugging Face split aliases: {task_mode}")


def infer_language(text: str, fallback: str = "unknown") -> str:
    return fallback if not text else fallback


def build_reasoning_features(text_a: str, text_b: str) -> list[float]:
    tokens_a = set(text_a.lower().split())
    tokens_b = set(text_b.lower().split())
    overlap = len(tokens_a & tokens_b) / max(1, len(tokens_a | tokens_b))
    return [
        min(len(text_a.split()), 128) / 128.0,
        min(len(text_b.split()), 128) / 128.0,
        overlap,
        1.0 if "?" in text_a or "?" in text_b else 0.0,
    ]


class BaseReasoningDataset(Dataset):
    def __init__(self, records: list[dict[str, Any]], task_mode: str, split: str) -> None:
        self.records = records
        self.task_mode = task_mode
        self.split = split

    def __len__(self) -> int:
        return len(self.records)

    @property
    def task_id(self) -> int:
        return TASK_NAME_TO_ID[self.task_mode]

    def make_common_fields(
        self,
        sample_id: str,
        label: int,
        language: str,
        reasoning_features: list[float],
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        item = {
            "id": sample_id,
            "label": label,
            "language": language,
            "task_mode": self.task_mode,
            "task_id": self.task_id,
            "split": self.split,
            "reasoning_features": torch.tensor(reasoning_features, dtype=torch.float),
        }
        if extra:
            item.update(extra)
        return item
