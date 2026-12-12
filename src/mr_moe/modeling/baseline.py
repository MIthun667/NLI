from __future__ import annotations

from typing import Any

import torch
from torch import nn
from transformers import AutoModel


class BaselineReasoningModel(nn.Module):
    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__()
        self.config = config
        self.task_mode = config["task"]["mode"]
        self.encoder = AutoModel.from_pretrained(config["model"]["encoder_name"])
        hidden_size = self.encoder.config.hidden_size
        dropout = config["model"].get("hidden_dropout", 0.1)
        self.dropout = nn.Dropout(dropout)
        if self.task_mode == "commonsenseqa":
            self.classifier = nn.Linear(hidden_size, 1)
        else:
            self.classifier = nn.Linear(hidden_size, config["task"]["num_labels"])

    def _encode(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, token_type_ids: torch.Tensor | None = None) -> torch.Tensor:
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
        return outputs.last_hidden_state[:, 0]

    def forward(self, **batch: Any) -> dict[str, Any]:
        if self.task_mode == "commonsenseqa":
            batch_size, num_choices, seq_len = batch["input_ids"].shape
            input_ids = batch["input_ids"].view(batch_size * num_choices, seq_len)
            attention_mask = batch["attention_mask"].view(batch_size * num_choices, seq_len)
            token_type_ids = batch.get("token_type_ids")
            if token_type_ids is not None:
                token_type_ids = token_type_ids.view(batch_size * num_choices, seq_len)
            pooled = self._encode(input_ids, attention_mask, token_type_ids)
            logits = self.classifier(self.dropout(pooled)).view(batch_size, num_choices, -1).squeeze(-1)
        else:
            pooled = self._encode(batch["input_ids"], batch["attention_mask"], batch.get("token_type_ids"))
            logits = self.classifier(self.dropout(pooled))

        return {
            "logits": logits,
            "router_probs": torch.ones(logits.size(0), 1, device=logits.device),
            "expert_outputs": pooled.unsqueeze(1) if "pooled" in locals() else logits.unsqueeze(1).float(),
            "contrastive_features": pooled if "pooled" in locals() else logits.float(),
            "router_info": {
                "entropy": 0.0,
                "topk_frequency": {"baseline": int(logits.size(0))},
                "collapse_warning": False,
            },
            "perturbed_logits": None,
        }
