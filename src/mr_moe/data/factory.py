from __future__ import annotations

from typing import Any

import torch
from torch.utils.data import DataLoader
from datasets import Dataset as HFDataset
from datasets import concatenate_datasets, load_dataset
from transformers import AutoTokenizer

from .anli import ANLIDataset, synthetic_anli_records
from .base import hf_split_aliases, load_records
from .commonsenseqa import CommonsenseQADataset, synthetic_csqa_records
from .xnli import XNLIDataset, synthetic_xnli_records


def _normalize_hf_records(
    task_mode: str,
    split: str,
    records: list[dict[str, Any]],
    requested_languages: list[str] | None = None,
) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for index, record in enumerate(records):
        if task_mode == "xnli":
            label = record.get("label")
            if label is None or int(label) < 0:
                continue
            hypothesis = record["hypothesis"]
            if isinstance(hypothesis, dict) and "language" in hypothesis and "translation" in hypothesis:
                translations = dict(zip(hypothesis["language"], hypothesis["translation"]))
            else:
                translations = {record.get("language", "en"): hypothesis}
            premise = record["premise"]
            if isinstance(premise, dict):
                premise_map = premise
            else:
                premise_map = {record.get("language", "en"): premise}
            active_languages = requested_languages or ["all"]
            languages = premise_map.keys() if "all" in active_languages else active_languages
            for language in languages:
                if language not in premise_map or language not in translations:
                    continue
                normalized.append(
                    {
                        "id": f"{record.get('id', f'xnli-{split}-{index}')}-{language}",
                        "premise": premise_map[language],
                        "hypothesis": translations[language],
                        "label": ["entailment", "neutral", "contradiction"][int(label)],
                        "language": language,
                    }
                )
        elif task_mode == "anli":
            label = record.get("label")
            if label is None or str(label) == "-1":
                continue
            round_name = str(record.get("round", split.split("_")[-1].upper()))
            label_map = {"e": "entailment", "n": "neutral", "c": "contradiction", "0": "entailment", "1": "neutral", "2": "contradiction"}
            normalized.append(
                {
                    "id": record.get("uid", record.get("id", f"anli-{split}-{index}")),
                    "premise": record["premise"],
                    "hypothesis": record["hypothesis"],
                    "label": label_map[str(label).lower()],
                    "language": record.get("language", "en"),
                    "round": round_name,
                }
            )
        elif task_mode == "commonsenseqa":
            answer = record.get("answerKey")
            if answer is None:
                continue
            choices = record["choices"]
            if isinstance(choices, dict):
                if "label" in choices and "text" in choices:
                    mapping = dict(zip(choices["label"], choices["text"]))
                    ordered = [mapping[label] for label in ["A", "B", "C", "D", "E"]]
                elif "text" in choices:
                    ordered = list(choices["text"])
                else:
                    raise ValueError("Unsupported CommonsenseQA choices format from Hugging Face dataset.")
            else:
                ordered = [choice["text"] if isinstance(choice, dict) else str(choice) for choice in choices]
            normalized.append(
                {
                    "id": record.get("id", f"csqa-{split}-{index}"),
                    "question": record["question"],
                    "choices": ordered,
                    "answer": answer,
                    "language": record.get("language", "en"),
                }
            )
        else:
            raise ValueError(f"Unsupported task mode: {task_mode}")
    return normalized


def _load_hf_records(task_mode: str, split: str, config: dict[str, Any]) -> list[dict[str, Any]]:
    data_config = config["data"]
    dataset_name = data_config["hf_dataset_name"]
    dataset_config = data_config.get("hf_dataset_config")
    split_names = data_config.get("hf_splits", {}).get(split) or hf_split_aliases(task_mode, split)
    sample_limit = config.get("training", {}).get("sample_limits", {}).get(split)
    requested_languages = data_config.get("languages", ["all"]) if task_mode == "xnli" else None

    datasets_to_merge: list[HFDataset] = []
    for split_name in split_names:
        hf_ds = load_dataset(dataset_name, dataset_config, split=split_name)
        if sample_limit and sample_limit > 0:
            hf_ds = hf_ds.select(range(min(sample_limit, len(hf_ds))))
        records = []
        for row in hf_ds:
            item = dict(row)
            if task_mode == "anli":
                item["round"] = split_name.split("_")[-1].upper()
            records.append(item)
        datasets_to_merge.append(HFDataset.from_list(records))

    merged = datasets_to_merge[0] if len(datasets_to_merge) == 1 else concatenate_datasets(datasets_to_merge)
    return _normalize_hf_records(task_mode, split, [dict(row) for row in merged], requested_languages=requested_languages)


def build_dataset(task_mode: str, split: str, config: dict[str, Any]) -> torch.utils.data.Dataset:
    data_config = config["data"]
    synthetic = data_config.get("synthetic_data", False)
    source = data_config.get("source", "huggingface")
    path_key = {"train": "train_path", "validation": "validation_path", "test": "test_path"}[split]

    if source == "huggingface" and not synthetic:
        records = _load_hf_records(task_mode, split, config)
    else:
        records = load_records(data_config[path_key]) if not synthetic else None

    if task_mode == "xnli":
        records = synthetic_xnli_records() if synthetic else records
        return XNLIDataset(records, task_mode=task_mode, split=split)
    if task_mode == "anli":
        records = synthetic_anli_records() if synthetic else records
        return ANLIDataset(records, task_mode=task_mode, split=split)
    if task_mode == "commonsenseqa":
        records = synthetic_csqa_records() if synthetic else records
        return CommonsenseQADataset(records, task_mode=task_mode, split=split)
    raise ValueError(f"Unsupported task mode: {task_mode}")


def _truncate(dataset: torch.utils.data.Dataset, limit: int | None) -> torch.utils.data.Dataset:
    if limit is None or limit <= 0 or limit >= len(dataset):
        return dataset
    return torch.utils.data.Subset(dataset, range(limit))


def build_collate_fn(tokenizer: AutoTokenizer, task_mode: str, max_length: int):
    def collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
        labels = torch.tensor([item["label"] for item in batch], dtype=torch.long)
        reasoning = torch.stack([item["reasoning_features"] for item in batch])
        task_ids = torch.tensor([item["task_id"] for item in batch], dtype=torch.long)

        common = {
            "labels": labels,
            "task_ids": task_ids,
            "reasoning_features": reasoning,
            "languages": [item["language"] for item in batch],
            "sample_ids": [item["id"] for item in batch],
            "splits": [item["split"] for item in batch],
            "rounds": [item.get("round", "") for item in batch],
        }

        if task_mode in {"xnli", "anli"}:
            encoded = tokenizer(
                [item["text_a"] for item in batch],
                [item["text_b"] for item in batch],
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            common.update(encoded)
            return common

        num_choices = len(batch[0]["choices"])
        first_sentences: list[str] = []
        second_sentences: list[str] = []
        for item in batch:
            for choice in item["choices"]:
                first_sentences.append(item["question"])
                second_sentences.append(choice)
        encoded = tokenizer(
            first_sentences,
            second_sentences,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        reshaped = {
            key: value.view(len(batch), num_choices, -1)
            for key, value in encoded.items()
        }
        common.update(reshaped)
        common["num_choices"] = num_choices
        return common

    return collate


def build_dataloaders(config: dict[str, Any]):
    task_mode = config["task"]["mode"]
    tokenizer = AutoTokenizer.from_pretrained(config["model"]["encoder_name"])
    max_length = config["training"]["max_length"]
    collate_fn = build_collate_fn(tokenizer, task_mode=task_mode, max_length=max_length)
    limits = config["training"].get("sample_limits", {})

    train_dataset = _truncate(build_dataset(task_mode, "train", config), limits.get("train"))
    validation_dataset = _truncate(build_dataset(task_mode, "validation", config), limits.get("validation"))
    test_dataset = _truncate(build_dataset(task_mode, "test", config), limits.get("test"))

    loader_kwargs = {
        "batch_size": config["training"]["batch_size"],
        "num_workers": 0,
        "collate_fn": collate_fn,
    }
    train_loader = DataLoader(train_dataset, shuffle=True, **loader_kwargs)
    eval_loader = DataLoader(validation_dataset, shuffle=False, **loader_kwargs)
    test_loader = DataLoader(test_dataset, shuffle=False, **loader_kwargs)
    return tokenizer, train_loader, eval_loader, test_loader
