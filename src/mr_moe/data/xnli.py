from __future__ import annotations

from typing import Any

from .base import BaseReasoningDataset, build_reasoning_features


XNLI_LABEL_MAP = {"entailment": 0, "neutral": 1, "contradiction": 2}
XNLI_ID_TO_LABEL = {value: key for key, value in XNLI_LABEL_MAP.items()}


class XNLIDataset(BaseReasoningDataset):
    def __getitem__(self, index: int) -> dict[str, Any]:
        record = self.records[index]
        premise = str(record["premise"])
        hypothesis = str(record["hypothesis"])
        label_name = str(record["label"]).lower()
        label = XNLI_LABEL_MAP[label_name]
        language = str(record.get("language", "unknown"))
        features = build_reasoning_features(premise, hypothesis)
        return self.make_common_fields(
            sample_id=str(record.get("id", index)),
            label=label,
            language=language,
            reasoning_features=features,
            extra={
                "text_a": premise,
                "text_b": hypothesis,
                "round": str(record.get("round", "")),
            },
        )


def synthetic_xnli_records() -> list[dict[str, Any]]:
    return [
        {
            "id": "xnli-1",
            "premise": "A child is playing outside.",
            "hypothesis": "A kid is outdoors.",
            "label": "entailment",
            "language": "en",
        },
        {
            "id": "xnli-2",
            "premise": "The cat is sleeping on the mat.",
            "hypothesis": "The cat is running fast.",
            "label": "contradiction",
            "language": "en",
        },
        {
            "id": "xnli-3",
            "premise": "Dos personas hablan en el parque.",
            "hypothesis": "Hay personas al aire libre.",
            "label": "entailment",
            "language": "es",
        },
        {
            "id": "xnli-4",
            "premise": "Un homme lit un journal.",
            "hypothesis": "L'homme est dans une voiture.",
            "label": "neutral",
            "language": "fr",
        },
    ]
