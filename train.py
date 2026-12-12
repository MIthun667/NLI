from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from mr_moe.config import load_config
from mr_moe.data import build_dataloaders
from mr_moe.trainer import Trainer
from mr_moe.utils import apply_overrides, ensure_dir, seed_everything


def derive_output_dir(config: dict) -> str:
    experiment = config["experiment"]
    return str(
        Path(experiment["output_root"])
        / experiment["dataset_group"]
        / experiment["track"]
        / experiment["name"]
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train MR-MoE or baseline models.")
    parser.add_argument("--config", required=True, help="Path to YAML config.")
    parser.add_argument("--override", action="append", default=[], help="Override config values with key=value.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    config = apply_overrides(config, args.override)
    config["experiment"]["output_dir"] = derive_output_dir(config)
    ensure_dir(config["experiment"]["output_dir"])
    seed_everything(config["training"]["seed"])
    _, train_loader, validation_loader, test_loader = build_dataloaders(config)
    trainer = Trainer(config, train_loader, validation_loader, test_loader)
    trainer.train()


if __name__ == "__main__":
    main()
