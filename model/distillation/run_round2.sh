#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES="${TRAINPILOT_GPU_UUID:?Explicit GPU UUID required}"
PYTHON=.venv/bin/python
RUN=runs/distill_glm53_round2
mkdir -p "$RUN/evaluation"
exec 9>"$RUN/experiment.lock"
flock -n 9 || exit 1
trap 'printf "%s\n" "$?" > "$RUN/experiment.exit-code"' EXIT
check_gpu() {
    free=$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=memory.free --format=csv,noheader,nounits)
    if (( free < 40000 )); then printf 'GPU_BUSY_ABORT\n'; exit 2; fi
}
check_gpu
evaluate() {
    local name="$1" adapter="$2" panel="$3"
    if [[ ! -f "$RUN/evaluation/${name}_${panel}.json" ]]; then
        "$PYTHON" -m model.distillation.evaluate --base runs/distill_fullsft_base --adapter "$adapter" \
            --data-dir "$RUN/data" --output "$RUN/evaluation/${name}_${panel}.json" --panel "$panel" --dataset-format round2
    fi
}
evaluate pilot runs/distill_glm53_pilot/student/epoch_02/adapter val
evaluate pilot runs/distill_glm53_pilot/student/epoch_02/adapter test
evaluate v6 runs/trainpilot_agent_lora_v6/adapter test
for ((waited=0; waited<3600; waited+=10)); do
    if [[ -f "$RUN/data/TEACHER_READY" ]]; then break; fi
    sleep 10
done
[[ -f "$RUN/data/TEACHER_READY" ]] || { printf 'TEACHER_DATA_NOT_READY\n'; exit 3; }
check_gpu
"$PYTHON" -m model.distillation.round2_control check
if [[ ! -f "$RUN/student/checkpoint.pt" ]]; then
    "$PYTHON" -m model.trainer.qwen_lora_sft --config model/config/distill_glm53_round2.json --max-updates 2
fi
"$PYTHON" -m model.trainer.qwen_lora_sft --config model/config/distill_glm53_round2.json --resume "$RUN/student/checkpoint.pt"
for epoch in 01 02; do
    evaluate "epoch_$epoch" "$RUN/student/epoch_${epoch}/adapter" val
done
selected=$("$PYTHON" -m model.distillation.round2_control select)
evaluate selected "$selected" test
"$PYTHON" -m model.distillation.round2_control report
printf 'ROUND2_EXPERIMENT_COMPLETE\n'
