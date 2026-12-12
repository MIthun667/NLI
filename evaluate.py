from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from mr_moe.config import load_config
from mr_moe.data import build_dataloaders
from mr_moe.trainer import Trainer
from mr_moe.utils import apply_overrides, seed_everything


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained checkpoint.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--override", action="append", default=[])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = apply_overrides(load_config(args.config), args.override)
    config["experiment"]["output_dir"] = str(Path(args.checkpoint).resolve().parent.parent)
    seed_everything(config["training"]["seed"])
    _, _, validation_loader, test_loader = build_dataloaders(config)
    trainer = Trainer(config, validation_loader, validation_loader, test_loader)
    trainer.model.load_state_dict(torch.load(args.checkpoint, map_location=trainer.device))
    metrics, predictions, analysis = trainer.evaluate(test_loader, split_name="test")
    print({"metrics": metrics, "prediction_count": len(predictions), "analysis": analysis})


if __name__ == "__main__":
    main()
