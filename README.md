# MR-MoE: Multilingual Reasoning Mixture-of-Experts

A mixture-of-experts model for natural language reasoning that routes each input to specialized experts based on the **task**, the **language** and the input itself. Evaluated on three benchmarks:

- **ANLI**: adversarial natural language inference
- **XNLI**: cross-lingual natural language inference
- **CommonsenseQA**: commonsense multiple-choice QA

## Model

`MRMoEModel` (`src/mr_moe/modeling/mr_moe.py`) puts a router and a set of expert MLPs on top of a multilingual encoder:

- The **reasoning router** sees the encoder representation plus optional **task** and **language embeddings**.
- **Top-k routing** (top-1 or top-2) sends each input to its most relevant experts, with a shared expert always active.
- Training adds **load-balance**, **router entropy** and **expert diversity** losses, and an **adversarial consistency** loss on ANLI.

## Experiments

Every benchmark has baseline, proposed and ablation configs under `configs/<benchmark>/`:

| Type | Configs |
|---|---|
| Baselines | mBERT, XLM-R base, XLM-R large |
| Proposed | Full MR-MoE |
| Ablations | No MoE, shared expert only, top-1 vs. top-2 routing, and removing each auxiliary loss, router input or expert |

## Run

```bash
python train.py --config configs/anli/proposed/anli_full_mr_moe.yaml
python train.py --config configs/xnli/base_xnli.yaml --override training.epochs=3
bash run.sh                 # run the full suite of configs
python evaluate.py --help
```
