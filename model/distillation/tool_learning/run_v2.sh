#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
export CUDA_VISIBLE_DEVICES="${TRAINPILOT_GPU_UUID:?Explicit checked GPU UUID required}"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
PYTHON=.venv/bin/python
RUN=runs/tool_distill_v2
FROZEN=runs/frozen/student-distill-r2-20261204/adapter
mkdir -p "$RUN/evaluation"
exec 9>"$RUN/experiment.lock"
flock -n 9 || exit 1
trap 'printf "%s\n" "$?" > "$RUN/experiment.exit-code"' EXIT
free=$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=memory.free --format=csv,noheader,nounits)
if (( free < 40000 )); then printf 'GPU_BUSY_ABORT\n'; exit 2; fi
if [[ ! -f "$RUN/init_adapter/adapter_model.safetensors" ]]; then
    "$PYTHON" -m model.distillation.tool_learning.token_adapter
fi
cp runs/tool_distill_v1/evaluation/frozen_development.json "$RUN/evaluation/frozen_development.json"
"$PYTHON" -m model.distillation.tool_learning.control prepare --run-dir "$RUN"
if [[ ! -f "$RUN/student/checkpoint.pt" ]]; then
    "$PYTHON" -m model.trainer.qwen_lora_sft --config model/config/tool_distill_v2.json --max-updates 2
fi
"$PYTHON" -m model.trainer.qwen_lora_sft --config model/config/tool_distill_v2.json --resume "$RUN/student/checkpoint.pt"
tool_eval() {
    local name="$1" adapter="$2" split="$3"
    if [[ ! -f "$RUN/evaluation/${name}_${split}.json" ]]; then
        "$PYTHON" -m model.distillation.tool_learning.evaluate --adapter "$adapter" --split "$split" --output "$RUN/evaluation/${name}_${split}.json"
    fi
}
old_eval() {
    local name="$1" adapter="$2" panel="$3"
    if [[ ! -f "$RUN/evaluation/${name}_${panel}.json" ]]; then
        "$PYTHON" -m model.distillation.tool_learning.retention --adapter "$adapter" --panel "$panel" --output "$RUN/evaluation/${name}_${panel}.json"
    fi
}
for epoch in 01 02; do
    tool_eval "epoch_$epoch" "$RUN/student/epoch_${epoch}/adapter" val
    old_eval "epoch_$epoch" "$RUN/student/epoch_${epoch}/adapter" development
done
selected=$("$PYTHON" -m model.distillation.tool_learning.control select --run-dir "$RUN" --epochs 2)
tool_eval candidate "$selected" test
tool_eval frozen "$FROZEN" test
old_eval candidate "$selected" regression
if [[ ! -f "$RUN/evaluation/candidate_opaque.json" ]]; then
    "$PYTHON" -m model.distillation.evaluate --base runs/distill_fullsft_base --adapter "$selected" \
        --data-dir runs/distill_glm53_round2/data --dataset-format round2 --panel opaque_test \
        --output "$RUN/evaluation/candidate_opaque.json"
fi
"$PYTHON" -m model.distillation.tool_learning.control report --run-dir "$RUN"
printf 'TOKEN_REPAIR_EXPERIMENT_COMPLETE\n'
