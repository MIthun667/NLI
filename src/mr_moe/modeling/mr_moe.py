from __future__ import annotations

from collections import Counter
from typing import Any

import torch
from torch import nn
from transformers import AutoModel


class ExpertMLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(hidden_size, intermediate_size)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(intermediate_size, hidden_size)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(hidden)))


class MRMoEModel(nn.Module):
    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__()
        self.config = config
        self.task_mode = config["task"]["mode"]
        self.model_cfg = config["model"]
        self.router_cfg = self.model_cfg["router"]
        self.encoder = AutoModel.from_pretrained(self.model_cfg["encoder_name"])
        self.hidden_size = self.encoder.config.hidden_size
        self.expert_names = [expert["name"] for expert in self.model_cfg["experts"]]
        self.task_embeddings = nn.Embedding(3, self.router_cfg.get("task_embedding_dim", 16))
        self.language_embedding = nn.Embedding(self.router_cfg.get("max_languages", 32), self.router_cfg.get("language_embedding_dim", 32))
        self.language_to_id: dict[str, int] = {}
        reasoning_dim = self.model_cfg.get("reasoning_features_dim", 4)
        router_input_dim = self.hidden_size
        if self.router_cfg.get("use_language_embedding", True):
            router_input_dim += self.router_cfg.get("language_embedding_dim", 32)
        if self.router_cfg.get("use_task_embedding", True):
            router_input_dim += self.router_cfg.get("task_embedding_dim", 16)
        if self.router_cfg.get("use_reasoning_features", True):
            router_input_dim += reasoning_dim

        self.experts = nn.ModuleList(
            [ExpertMLP(self.hidden_size, self.model_cfg.get("expert_hidden_size", self.hidden_size)) for _ in self.expert_names]
        )
        self.router = nn.Linear(router_input_dim, len(self.expert_names))
        self.fusion_gate = nn.Linear(self.hidden_size * 2, self.hidden_size)
        self.dropout = nn.Dropout(self.model_cfg.get("hidden_dropout", 0.1))
        if self.task_mode == "commonsenseqa":
            self.head = nn.Linear(self.hidden_size, 1)
        else:
            self.head = nn.Linear(self.hidden_size, self.config["task"]["num_labels"])

    def _language_ids(self, languages: list[str], device: torch.device) -> torch.Tensor:
        ids = []
        for language in languages:
            if language not in self.language_to_id:
                self.language_to_id[language] = min(len(self.language_to_id), self.language_embedding.num_embeddings - 1)
            ids.append(self.language_to_id[language])
        return torch.tensor(ids, dtype=torch.long, device=device)

    def _encode(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, token_type_ids: torch.Tensor | None = None) -> torch.Tensor:
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
        return outputs.last_hidden_state[:, 0]

    def _build_router_input(
        self,
        hidden: torch.Tensor,
        task_ids: torch.Tensor,
        languages: list[str],
        reasoning_features: torch.Tensor,
    ) -> torch.Tensor:
        parts = [hidden]
        if self.router_cfg.get("use_language_embedding", True):
            parts.append(self.language_embedding(self._language_ids(languages, hidden.device)))
        if self.router_cfg.get("use_task_embedding", True):
            parts.append(self.task_embeddings(task_ids))
        if self.router_cfg.get("use_reasoning_features", True):
            parts.append(reasoning_features)
        return torch.cat(parts, dim=-1)

    def _route(
        self,
        hidden: torch.Tensor,
        task_ids: torch.Tensor,
        languages: list[str],
        reasoning_features: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.model_cfg.get("use_moe", True):
            expert_outputs = hidden.unsqueeze(1)
            router_probs = hidden.new_ones(hidden.size(0), 1)
            return router_probs, expert_outputs

        expert_outputs = torch.stack([expert(hidden) for expert in self.experts], dim=1)
        if not self.router_cfg.get("enabled", True):
            router_probs = torch.full(
                (hidden.size(0), len(self.expert_names)),
                1.0 / len(self.expert_names),
                device=hidden.device,
            )
            return router_probs, expert_outputs

        router_input = self._build_router_input(hidden, task_ids, languages, reasoning_features)
        router_logits = self.router(router_input)
        router_probs = torch.softmax(router_logits, dim=-1)
        top_k = min(self.router_cfg.get("top_k", 2), router_probs.size(-1))
        top_values, top_indices = torch.topk(router_probs, k=top_k, dim=-1)
        sparse = torch.zeros_like(router_probs).scatter(1, top_indices, top_values)
        sparse = sparse / sparse.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        return sparse, expert_outputs

    def _fuse(self, hidden: torch.Tensor, router_probs: torch.Tensor, expert_outputs: torch.Tensor) -> torch.Tensor:
        if not self.model_cfg.get("use_moe", True):
            return hidden
        if self.model_cfg.get("uniform_expert_average", False):
            fused = expert_outputs.mean(dim=1)
        else:
            fused = (router_probs.unsqueeze(-1) * expert_outputs).sum(dim=1)
        gate = torch.sigmoid(self.fusion_gate(torch.cat([hidden, fused], dim=-1)))
        return gate * hidden + (1.0 - gate) * fused

    def _router_info(self, router_probs: torch.Tensor) -> dict[str, Any]:
        entropy = float((-(router_probs.clamp_min(1e-8) * router_probs.clamp_min(1e-8).log()).sum(dim=-1)).mean().detach().cpu())
        top_indices = router_probs.argmax(dim=-1).tolist()
        counter = Counter(top_indices)
        frequency = {self.expert_names[index]: count for index, count in counter.items()}
        avg_mass = router_probs.mean(dim=0)
        collapse_warning = bool((avg_mass > 0.60).any().item())
        return {
            "entropy": entropy,
            "topk_frequency": frequency,
            "collapse_warning": collapse_warning,
        }

    def _forward_single(self, hidden: torch.Tensor, task_ids: torch.Tensor, languages: list[str], reasoning_features: torch.Tensor) -> dict[str, Any]:
        router_probs, expert_outputs = self._route(hidden, task_ids, languages, reasoning_features)
        fused = self._fuse(hidden, router_probs, expert_outputs)
        logits = self.head(self.dropout(fused))
        return {
            "logits": logits,
            "router_probs": router_probs,
            "expert_outputs": expert_outputs,
            "contrastive_features": fused,
            "router_info": self._router_info(router_probs),
        }

    def forward(self, **batch: Any) -> dict[str, Any]:
        if self.task_mode == "commonsenseqa":
            batch_size, num_choices, seq_len = batch["input_ids"].shape
            input_ids = batch["input_ids"].view(batch_size * num_choices, seq_len)
            attention_mask = batch["attention_mask"].view(batch_size * num_choices, seq_len)
            token_type_ids = batch.get("token_type_ids")
            if token_type_ids is not None:
                token_type_ids = token_type_ids.view(batch_size * num_choices, seq_len)
            hidden = self._encode(input_ids, attention_mask, token_type_ids)
            task_ids = batch["task_ids"].unsqueeze(1).repeat(1, num_choices).view(-1)
            languages = [language for language in batch["languages"] for _ in range(num_choices)]
            reasoning = batch["reasoning_features"].unsqueeze(1).repeat(1, num_choices, 1).view(-1, batch["reasoning_features"].size(-1))
            outputs = self._forward_single(hidden, task_ids, languages, reasoning)
            outputs["logits"] = outputs["logits"].view(batch_size, num_choices)
            outputs["router_probs"] = outputs["router_probs"].view(batch_size, num_choices, -1).mean(dim=1)
            outputs["expert_outputs"] = outputs["expert_outputs"].view(batch_size, num_choices, len(self.expert_names), -1).mean(dim=1)
            outputs["contrastive_features"] = outputs["contrastive_features"].view(batch_size, num_choices, -1).mean(dim=1)
        else:
            hidden = self._encode(batch["input_ids"], batch["attention_mask"], batch.get("token_type_ids"))
            outputs = self._forward_single(hidden, batch["task_ids"], batch["languages"], batch["reasoning_features"])

        if self.task_mode == "anli" and self.config["losses"].get("lambda_adv_consistency", 0.0) > 0:
            noise = torch.randn_like(outputs["contrastive_features"]) * self.model_cfg.get("adversarial_noise_std", 0.02)
            perturbed_logits = self.head(self.dropout(outputs["contrastive_features"] + noise))
            outputs["perturbed_logits"] = perturbed_logits
        else:
            outputs["perturbed_logits"] = None
        return outputs
