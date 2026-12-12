from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F


def task_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(logits, labels)


def expert_diversity_loss(expert_outputs: torch.Tensor) -> torch.Tensor:
    if expert_outputs.size(1) <= 1:
        return expert_outputs.new_tensor(0.0)
    normalized = F.normalize(expert_outputs, p=2, dim=-1)
    cosine = torch.matmul(normalized, normalized.transpose(1, 2))
    identity = torch.eye(cosine.size(-1), device=cosine.device).unsqueeze(0)
    off_diag = cosine * (1.0 - identity)
    return off_diag.pow(2).mean()


def load_balance_loss(router_probs: torch.Tensor) -> torch.Tensor:
    importance = router_probs.mean(dim=0)
    target = torch.full_like(importance, 1.0 / router_probs.size(-1))
    return F.mse_loss(importance, target)


def router_entropy_loss(router_probs: torch.Tensor) -> torch.Tensor:
    entropy = -(router_probs.clamp_min(1e-8) * router_probs.clamp_min(1e-8).log()).sum(dim=-1)
    return -entropy.mean()


def routing_sparsity_loss(router_probs: torch.Tensor) -> torch.Tensor:
    return router_probs.abs().mean()


def reasoning_contrastive_loss(features: torch.Tensor, labels: torch.Tensor, temperature: float = 0.1) -> torch.Tensor:
    if features.size(0) <= 1:
        return features.new_tensor(0.0)
    features = F.normalize(features, p=2, dim=-1)
    similarity = torch.matmul(features, features.t()) / temperature
    label_mask = labels.unsqueeze(0) == labels.unsqueeze(1)
    logits_mask = ~torch.eye(features.size(0), dtype=torch.bool, device=features.device)
    positives = label_mask & logits_mask
    exp_logits = torch.exp(similarity) * logits_mask
    log_prob = similarity - torch.log(exp_logits.sum(dim=1, keepdim=True).clamp_min(1e-8))
    positive_counts = positives.sum(dim=1).clamp_min(1)
    loss = -(log_prob * positives).sum(dim=1) / positive_counts
    return loss.mean()


def adversarial_consistency_loss(logits: torch.Tensor, perturbed_logits: torch.Tensor) -> torch.Tensor:
    target = F.softmax(logits.detach(), dim=-1)
    perturbed_log_probs = F.log_softmax(perturbed_logits, dim=-1)
    return F.kl_div(perturbed_log_probs, target, reduction="batchmean")


def compute_auxiliary_losses(
    outputs: dict[str, Any],
    labels: torch.Tensor,
    config: dict[str, Any],
) -> tuple[torch.Tensor, dict[str, float]]:
    losses = config["losses"]
    total = outputs["task_loss"].new_tensor(0.0)
    tracked: dict[str, float] = {}

    def add(name: str, weight: float, value: torch.Tensor) -> None:
        nonlocal total
        if weight <= 0:
            return
        total = total + weight * value
        tracked[name] = float(value.detach().cpu())

    add("expert_diversity", losses.get("lambda_div", 0.0), expert_diversity_loss(outputs["expert_outputs"]))
    add("load_balance", losses.get("lambda_bal", 0.0), load_balance_loss(outputs["router_probs"]))
    add("router_entropy", losses.get("lambda_ent", 0.0), router_entropy_loss(outputs["router_probs"]))
    add("routing_sparsity", losses.get("lambda_sparse", 0.0), routing_sparsity_loss(outputs["router_probs"]))
    add(
        "reasoning_contrastive",
        losses.get("lambda_contrast", 0.0),
        reasoning_contrastive_loss(outputs["contrastive_features"], labels),
    )
    if outputs.get("perturbed_logits") is not None:
        add(
            "adversarial_consistency",
            losses.get("lambda_adv_consistency", 0.0),
            adversarial_consistency_loss(outputs["logits"], outputs["perturbed_logits"]),
        )
    return total, tracked
