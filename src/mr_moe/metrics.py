from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any


def confusion_matrix(labels: list[int], predictions: list[int], num_labels: int) -> list[list[int]]:
    matrix = [[0 for _ in range(num_labels)] for _ in range(num_labels)]
    for gold, pred in zip(labels, predictions):
        matrix[gold][pred] += 1
    return matrix


def per_class_f1(labels: list[int], predictions: list[int], label_names: dict[int, str]) -> dict[str, float]:
    scores: dict[str, float] = {}
    for label_id, label_name in label_names.items():
        tp = sum(1 for gold, pred in zip(labels, predictions) if gold == label_id and pred == label_id)
        fp = sum(1 for gold, pred in zip(labels, predictions) if gold != label_id and pred == label_id)
        fn = sum(1 for gold, pred in zip(labels, predictions) if gold == label_id and pred != label_id)
        precision = tp / max(1, tp + fp)
        recall = tp / max(1, tp + fn)
        if precision + recall == 0:
            scores[label_name] = 0.0
        else:
            scores[label_name] = 2 * precision * recall / (precision + recall)
    return scores


def base_classification_metrics(
    labels: list[int],
    predictions: list[int],
    label_names: dict[int, str],
) -> dict[str, Any]:
    accuracy = sum(int(gold == pred) for gold, pred in zip(labels, predictions)) / max(1, len(labels))
    class_f1 = per_class_f1(labels, predictions, label_names)
    macro = sum(class_f1.values()) / max(1, len(class_f1))
    return {
        "accuracy": accuracy,
        "macro_f1": macro,
        "per_class_f1": class_f1,
        "confusion_matrix": confusion_matrix(labels, predictions, num_labels=len(label_names)),
    }


def xnli_metrics(labels: list[int], predictions: list[int], label_names: dict[int, str]) -> dict[str, Any]:
    return base_classification_metrics(labels, predictions, label_names)


def anli_metrics(
    labels: list[int],
    predictions: list[int],
    label_names: dict[int, str],
    rounds: list[str],
) -> dict[str, Any]:
    metrics = base_classification_metrics(labels, predictions, label_names)
    round_map: dict[str, list[int]] = defaultdict(list)
    for idx, round_name in enumerate(rounds):
        if round_name:
            round_map[round_name].append(idx)
    metrics["round_wise_accuracy"] = {
        round_name: sum(int(labels[i] == predictions[i]) for i in indices) / max(1, len(indices))
        for round_name, indices in sorted(round_map.items())
    }
    contradiction_name = "contradiction"
    metrics["contradiction_class_f1"] = metrics["per_class_f1"].get(contradiction_name, 0.0)
    return metrics


def csqa_metrics(labels: list[int], predictions: list[int], label_names: dict[int, str]) -> dict[str, Any]:
    metrics = base_classification_metrics(labels, predictions, label_names)
    choice_wise: dict[str, float] = {}
    counts = Counter(labels)
    for label_id, label_name in label_names.items():
        indices = [i for i, gold in enumerate(labels) if gold == label_id]
        choice_wise[label_name] = (
            sum(int(labels[i] == predictions[i]) for i in indices) / max(1, len(indices))
            if indices
            else 0.0
        )
    metrics["choice_wise_accuracy"] = choice_wise
    metrics["answer_distribution"] = {label_names[key]: value for key, value in sorted(counts.items())}
    return metrics
