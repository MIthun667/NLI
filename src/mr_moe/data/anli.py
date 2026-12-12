from __future__ import annotations

from typing import Any

from .base import BaseReasoningDataset, build_reasoning_features


ANLI_LABEL_MAP = {"entailment": 0, "neutral": 1, "contradiction": 2}
ANLI_ID_TO_LABEL = {value: key for key, value in ANLI_LABEL_MAP.items()}


class ANLIDataset(BaseReasoningDataset):
    def __getitem__(self, index: int) -> dict[str, Any]:
        record = self.records[index]
        premise = str(record["premise"])
        hypothesis = str(record["hypothesis"])
        label_name = str(record["label"]).lower()
        label = ANLI_LABEL_MAP[label_name]
        features = build_reasoning_features(premise, hypothesis)
        return self.make_common_fields(
            sample_id=str(record.get("id", index)),
            label=label,
            language=str(record.get("language", "en")),
            reasoning_features=features,
            extra={
                "text_a": premise,
                "text_b": hypothesis,
                "round": str(record.get("round", "R1")),
            },
        )


def synthetic_anli_records() -> list[dict[str, Any]]:
    return [
        {
            "id": "anli-1",
            "premise": "The lights are on in the house.",
            "hypothesis": "Someone may be home.",
            "label": "neutral",
            "round": "R1",
        },
        {
            "id": "anli-2",
            "premise": "The cup fell off the table and shattered.",
            "hypothesis": "The cup remained intact.",
            "label": "contradiction",
            "round": "R2",
        },
        {
            "id": "anli-3",
            "premise": "A cyclist crossed the finish line first.",
            "hypothesis": "The cyclist won the race.",
            "label": "entailment",
            "round": "R3",
        },
        {
            "id": "anli-4",
            "premise": "The dog barked at the mail carrier.",
            "hypothesis": "An animal made noise.",
            "label": "entailment",
            "round": "R1",
        },
    ]
