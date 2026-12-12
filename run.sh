#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"

run_group() {
  local label="$1"
  shift
  for config in "$@"; do
    echo "[$label] Running $config"
    "$PYTHON_BIN" "$ROOT_DIR/train.py" --config "$ROOT_DIR/$config"
  done
}

PROPOSED_XNLI=(
  "configs/xnli/proposed/xnli_full_mr_moe.yaml"
)
ABLATIONS_XNLI=(
  "configs/xnli/ablations/xnli_wo_moe.yaml"
  "configs/xnli/ablations/xnli_wo_reasoning_router.yaml"
  "configs/xnli/ablations/xnli_wo_language_embedding.yaml"
  "configs/xnli/ablations/xnli_wo_expert_diversity.yaml"
  "configs/xnli/ablations/xnli_wo_load_balance.yaml"
  "configs/xnli/ablations/xnli_wo_router_entropy.yaml"
  "configs/xnli/ablations/xnli_top1_router.yaml"
  "configs/xnli/ablations/xnli_top2_router.yaml"
  "configs/xnli/ablations/xnli_shared_expert_only.yaml"
  "configs/xnli/ablations/xnli_language_only_router.yaml"
  "configs/xnli/ablations/xnli_task_only_router.yaml"
)
BASELINES_XNLI=(
  "configs/xnli/baselines/xnli_xlmr_base.yaml"
  "configs/xnli/baselines/xnli_xlmr_large.yaml"
  "configs/xnli/baselines/xnli_mbert.yaml"
)

PROPOSED_ANLI=(
  "configs/anli/proposed/anli_full_mr_moe.yaml"
)
ABLATIONS_ANLI=(
  "configs/anli/ablations/anli_wo_moe.yaml"
  "configs/anli/ablations/anli_wo_reasoning_router.yaml"
  "configs/anli/ablations/anli_wo_adversarial_consistency.yaml"
  "configs/anli/ablations/anli_wo_expert_diversity.yaml"
  "configs/anli/ablations/anli_wo_load_balance.yaml"
  "configs/anli/ablations/anli_wo_router_entropy.yaml"
  "configs/anli/ablations/anli_top1_router.yaml"
  "configs/anli/ablations/anli_top2_router.yaml"
  "configs/anli/ablations/anli_contradiction_expert_removed.yaml"
  "configs/anli/ablations/anli_shared_expert_only.yaml"
)
BASELINES_ANLI=(
  "configs/anli/baselines/anli_xlmr_base.yaml"
  "configs/anli/baselines/anli_xlmr_large.yaml"
  "configs/anli/baselines/anli_mbert.yaml"
)

PROPOSED_CSQA=(
  "configs/commonsenseqa/proposed/csqa_full_mr_moe.yaml"
)
ABLATIONS_CSQA=(
  "configs/commonsenseqa/ablations/csqa_wo_moe.yaml"
  "configs/commonsenseqa/ablations/csqa_wo_commonsense_expert.yaml"
  "configs/commonsenseqa/ablations/csqa_wo_reasoning_router.yaml"
  "configs/commonsenseqa/ablations/csqa_wo_expert_diversity.yaml"
  "configs/commonsenseqa/ablations/csqa_wo_load_balance.yaml"
  "configs/commonsenseqa/ablations/csqa_wo_router_entropy.yaml"
  "configs/commonsenseqa/ablations/csqa_top1_router.yaml"
  "configs/commonsenseqa/ablations/csqa_top2_router.yaml"
  "configs/commonsenseqa/ablations/csqa_shared_expert_only.yaml"
  "configs/commonsenseqa/ablations/csqa_choice_pair_encoder_only.yaml"
)
BASELINES_CSQA=(
  "configs/commonsenseqa/baselines/csqa_xlmr_base.yaml"
  "configs/commonsenseqa/baselines/csqa_xlmr_large.yaml"
  "configs/commonsenseqa/baselines/csqa_mbert.yaml"
)

usage() {
  cat <<'EOF'
Usage:
  ./run.sh proposed_xnli
  ./run.sh proposed_anli
  ./run.sh proposed_csqa
  ./run.sh ablations_xnli
  ./run.sh ablations_anli
  ./run.sh ablations_csqa
  ./run.sh baselines_xnli
  ./run.sh baselines_anli
  ./run.sh baselines_csqa
  ./run.sh all_xnli
  ./run.sh all_anli
  ./run.sh all_csqa
  ./run.sh all
EOF
}

TARGET="${1:-}"
case "$TARGET" in
  proposed_xnli) run_group "proposed_xnli" "${PROPOSED_XNLI[@]}" ;;
  proposed_anli) run_group "proposed_anli" "${PROPOSED_ANLI[@]}" ;;
  proposed_csqa) run_group "proposed_csqa" "${PROPOSED_CSQA[@]}" ;;
  ablations_xnli) run_group "ablations_xnli" "${ABLATIONS_XNLI[@]}" ;;
  ablations_anli) run_group "ablations_anli" "${ABLATIONS_ANLI[@]}" ;;
  ablations_csqa) run_group "ablations_csqa" "${ABLATIONS_CSQA[@]}" ;;
  baselines_xnli) run_group "baselines_xnli" "${BASELINES_XNLI[@]}" ;;
  baselines_anli) run_group "baselines_anli" "${BASELINES_ANLI[@]}" ;;
  baselines_csqa) run_group "baselines_csqa" "${BASELINES_CSQA[@]}" ;;
  all_xnli)
    run_group "proposed_xnli" "${PROPOSED_XNLI[@]}"
    run_group "ablations_xnli" "${ABLATIONS_XNLI[@]}"
    run_group "baselines_xnli" "${BASELINES_XNLI[@]}"
    ;;
  all_anli)
    run_group "proposed_anli" "${PROPOSED_ANLI[@]}"
    run_group "ablations_anli" "${ABLATIONS_ANLI[@]}"
    run_group "baselines_anli" "${BASELINES_ANLI[@]}"
    ;;
  all_csqa)
    run_group "proposed_csqa" "${PROPOSED_CSQA[@]}"
    run_group "ablations_csqa" "${ABLATIONS_CSQA[@]}"
    run_group "baselines_csqa" "${BASELINES_CSQA[@]}"
    ;;
  all)
    run_group "proposed_xnli" "${PROPOSED_XNLI[@]}"
    run_group "proposed_anli" "${PROPOSED_ANLI[@]}"
    run_group "proposed_csqa" "${PROPOSED_CSQA[@]}"
    run_group "ablations_xnli" "${ABLATIONS_XNLI[@]}"
    run_group "ablations_anli" "${ABLATIONS_ANLI[@]}"
    run_group "ablations_csqa" "${ABLATIONS_CSQA[@]}"
    run_group "baselines_xnli" "${BASELINES_XNLI[@]}"
    run_group "baselines_anli" "${BASELINES_ANLI[@]}"
    run_group "baselines_csqa" "${BASELINES_CSQA[@]}"
    ;;
  *)
    usage
    exit 1
    ;;
esac
