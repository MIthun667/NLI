from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.optim import AdamW

from .config import save_config
from .data.anli import ANLI_ID_TO_LABEL
from .data.commonsenseqa import CSQA_ID_TO_LABEL
from .data.xnli import XNLI_ID_TO_LABEL
from .losses import compute_auxiliary_losses, task_loss
from .metrics import anli_metrics, csqa_metrics, xnli_metrics
from .utils import ensure_dir, move_to_device, setup_logger, write_json, write_predictions


LABEL_NAME_MAPS = {
    "xnli": XNLI_ID_TO_LABEL,
    "anli": ANLI_ID_TO_LABEL,
    "commonsenseqa": CSQA_ID_TO_LABEL,
}


def build_model(config: dict[str, Any]) -> nn.Module:
    from .modeling import BaselineReasoningModel, MRMoEModel

    if config["model"]["architecture"] == "mr_moe":
        return MRMoEModel(config)
    return BaselineReasoningModel(config)


class Trainer:
    def __init__(
        self,
        config: dict[str, Any],
        train_loader,
        validation_loader,
        test_loader,
    ) -> None:
        self.config = config
        self.train_loader = train_loader
        self.validation_loader = validation_loader
        self.test_loader = test_loader
        self.output_dir = ensure_dir(config["experiment"]["output_dir"])
        self.best_model_dir = ensure_dir(self.output_dir / "best_model")
        self.logger = setup_logger(self.output_dir)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = build_model(config).to(self.device)
        self.optimizer = AdamW(self.model.parameters(), lr=config["training"]["learning_rate"])
        self.grad_accum = config["training"].get("gradient_accumulation_steps", 1)
        self.use_amp = bool(config["training"].get("fp16", False) and self.device.type == "cuda")
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

    def train(self) -> dict[str, Any]:
        best_score = float("-inf")
        patience = self.config["training"].get("patience", 2)
        epochs_without_improvement = 0
        save_config(self.config, self.output_dir / "config_used.yaml")

        for epoch in range(1, self.config["training"]["epochs"] + 1):
            train_loss = self._train_one_epoch(epoch)
            metrics, _, _ = self.evaluate(self.validation_loader, split_name="validation")
            score = metrics["accuracy"]
            self.logger.info("Epoch %s | train_loss=%.4f | validation_accuracy=%.4f", epoch, train_loss, score)
            if score > best_score:
                best_score = score
                epochs_without_improvement = 0
                torch.save(self.model.state_dict(), self.best_model_dir / "model_state.pt")
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= patience:
                    self.logger.info("Early stopping triggered at epoch %s.", epoch)
                    break

        self.model.load_state_dict(torch.load(self.best_model_dir / "model_state.pt", map_location=self.device))
        metrics, predictions, analysis = self.evaluate(self.test_loader, split_name="test")
        write_json(metrics, self.output_dir / "metrics.json")
        write_json(analysis["router_statistics"], self.output_dir / "router_statistics.json")
        write_json(analysis["expert_usage"], self.output_dir / "expert_usage.json")
        write_predictions(predictions, self.output_dir / "predictions.csv")
        return metrics

    def _train_one_epoch(self, epoch: int) -> float:
        self.model.train()
        total_loss = 0.0
        self.optimizer.zero_grad(set_to_none=True)
        for step, batch in enumerate(self.train_loader, start=1):
            batch = move_to_device(batch, self.device)
            with torch.amp.autocast("cuda", enabled=self.use_amp):
                outputs = self.model(**batch)
                primary = task_loss(outputs["logits"], batch["labels"])
                outputs["task_loss"] = primary
                aux_loss, tracked = compute_auxiliary_losses(outputs, batch["labels"], self.config)
                loss = primary + aux_loss
                loss = loss / self.grad_accum
            self.scaler.scale(loss).backward()
            if step % self.grad_accum == 0:
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad(set_to_none=True)
            total_loss += float(loss.detach().cpu()) * self.grad_accum
            self.logger.info(
                "epoch=%s step=%s loss=%.4f aux=%s",
                epoch,
                step,
                float(loss.detach().cpu()) * self.grad_accum,
                tracked,
            )
        if len(self.train_loader) % self.grad_accum != 0:
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.optimizer.zero_grad(set_to_none=True)
        return total_loss / max(1, len(self.train_loader))

    def evaluate(self, loader, split_name: str) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
        self.model.eval()
        labels: list[int] = []
        predictions: list[int] = []
        rounds: list[str] = []
        rows: list[dict[str, Any]] = []
        label_names = LABEL_NAME_MAPS[self.config["task"]["mode"]]
        usage_by_label: dict[str, Counter] = defaultdict(Counter)
        usage_by_language: dict[str, Counter] = defaultdict(Counter)
        usage_by_split: dict[str, Counter] = defaultdict(Counter)
        aggregate_mass: Counter = Counter()
        topk_counter: Counter = Counter()
        entropy_values: list[float] = []

        with torch.no_grad():
            for batch in loader:
                cpu_batch = batch
                batch = move_to_device(batch, self.device)
                outputs = self.model(**batch)
                logits = outputs["logits"]
                preds = logits.argmax(dim=-1).detach().cpu().tolist()
                gold = batch["labels"].detach().cpu().tolist()
                router_probs = outputs["router_probs"].detach().cpu()
                labels.extend(gold)
                predictions.extend(preds)
                rounds.extend(cpu_batch["rounds"])
                entropy_values.append(outputs["router_info"]["entropy"])

                expert_names = getattr(self.model, "expert_names", ["baseline"])
                for sample_idx, (gold_label, pred_label) in enumerate(zip(gold, preds)):
                    sample_router = router_probs[sample_idx]
                    non_zero = (sample_router > 0).nonzero(as_tuple=False).view(-1).tolist()
                    for expert_idx, expert_name in enumerate(expert_names):
                        mass = float(sample_router[expert_idx].item()) if expert_idx < sample_router.numel() else 0.0
                        if mass <= 0:
                            continue
                        aggregate_mass[expert_name] += mass
                        usage_by_label[label_names[gold_label]][expert_name] += mass
                        usage_by_language[cpu_batch["languages"][sample_idx]][expert_name] += mass
                        usage_by_split[split_name][expert_name] += mass
                    for expert_idx in non_zero:
                        topk_counter[expert_names[expert_idx]] += 1
                    rows.append(
                        {
                            "id": cpu_batch["sample_ids"][sample_idx],
                            "split": split_name,
                            "label": label_names[gold_label],
                            "prediction": label_names[pred_label],
                            "language": cpu_batch["languages"][sample_idx],
                            "round": cpu_batch["rounds"][sample_idx],
                        }
                    )

        if self.config["task"]["mode"] == "xnli":
            metrics = xnli_metrics(labels, predictions, label_names)
        elif self.config["task"]["mode"] == "anli":
            metrics = anli_metrics(labels, predictions, label_names, rounds)
        else:
            metrics = csqa_metrics(labels, predictions, label_names)

        average_usage = {name: mass / max(1, len(predictions)) for name, mass in aggregate_mass.items()}
        collapse_warning = any(value > 0.60 for value in average_usage.values())
        router_stats = {
            "router_entropy": sum(entropy_values) / max(1, len(entropy_values)),
            "top_k_expert_frequency": dict(topk_counter),
            "expert_collapse_warning": collapse_warning,
        }
        expert_usage = {
            "average_expert_usage": average_usage,
            "expert_usage_by_label": {key: dict(value) for key, value in usage_by_label.items()},
            "expert_usage_by_language": {key: dict(value) for key, value in usage_by_language.items()},
            "expert_usage_by_dataset_split": {key: dict(value) for key, value in usage_by_split.items()},
        }
        return metrics, rows, {"router_statistics": router_stats, "expert_usage": expert_usage}
