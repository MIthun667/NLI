from __future__ import annotations

from typing import Any

from .base import BaseReasoningDataset, build_reasoning_features


CSQA_LABELS = ["A", "B", "C", "D", "E"]
CSQA_LABEL_MAP = {label: index for index, label in enumerate(CSQA_LABELS)}
CSQA_ID_TO_LABEL = {value: key for key, value in CSQA_LABEL_MAP.items()}


class CommonsenseQADataset(BaseReasoningDataset):
    def __getitem__(self, index: int) -> dict[str, Any]:
        record = self.records[index]
        question = str(record["question"])
        if "choices" in record:
            choices = [str(choice) for choice in record["choices"]]
        else:
            choices = [str(record[key]) for key in ["choice_a", "choice_b", "choice_c", "choice_d", "choice_e"]]
        answer = str(record["answer"]).upper()
        label = CSQA_LABEL_MAP[answer]
        features = build_reasoning_features(question, " ".join(choices))
        return self.make_common_fields(
            sample_id=str(record.get("id", index)),
            label=label,
            language=str(record.get("language", "en")),
            reasoning_features=features,
            extra={
                "question": question,
                "choices": choices,
                "round": "",
            },
        )


def synthetic_csqa_records() -> list[dict[str, Any]]:
    return [
        {
            "id": "csqa-1",
            "question": "Where would you store milk to keep it cold?",
            "choices": ["desk", "refrigerator", "backpack", "bookshelf", "garage"],
            "answer": "B",
        },
        {
            "id": "csqa-2",
            "question": "What do people wear on their feet when running?",
            "choices": ["gloves", "socks", "shoes", "helmet", "watch"],
            "answer": "C",
        },
        {
            "id": "csqa-3",
            "question": "What might you use to write a note?",
            "choices": ["pencil", "plate", "blanket", "spoon", "curtain"],
            "answer": "A",
        },
        {
            "id": "csqa-4",
            "question": "Where do fish usually live?",
            "choices": ["desert", "forest", "water", "attic", "garage"],
            "answer": "C",
        },
    ]
