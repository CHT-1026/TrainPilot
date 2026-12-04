#!/usr/bin/env bash
# One bounded pilot; an explicit GPU UUID prevents accidental multi-GPU use.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES="${TRAINPILOT_GPU_UUID:?Set an explicitly inspected GPU UUID}"
PYTHON=.venv/bin/python
RUN=runs/distill_glm53_pilot
mkdir -p "$RUN/evaluation"
trap 'printf "%s\n" "$?" > "$RUN/experiment.exit-code"' EXIT
exec 9>"$RUN/experiment.lock"
flock -n 9 || { printf 'Another experiment owns this directory.\n'; exit 1; }
free=$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=memory.free --format=csv,noheader,nounits)
if (( free < 40000 )); then printf 'GPU no longer idle; experiment not started.\n'; exit 1; fi
"$PYTHON" -c 'import torch; print("CUDA_PREFLIGHT",torch.__version__,torch.cuda.get_device_name(0),torch.cuda.mem_get_info()); assert torch.cuda.is_bf16_supported()'
if [[ ! -f runs/distill_fullsft_base/export_manifest.json ]]; then
    "$PYTHON" -m model.distillation.export_base
fi
"$PYTHON" -m model.distillation.check_inputs
"$PYTHON" -m model.trainer.qwen_lora_sft --config model/config/distill_glm53_pilot.json --prepare-only
for panel in val test; do
    if [[ -f "$RUN/evaluation/baseline_${panel}.json" ]]; then continue; fi
    "$PYTHON" -m model.distillation.evaluate --base runs/distill_fullsft_base \
        --adapter runs/trainpilot_agent_lora_v6/adapter --data-dir "$RUN/data" \
        --output "$RUN/evaluation/baseline_${panel}.json" --panel "$panel"
done
if [[ ! -f "$RUN/student/checkpoint.pt" ]]; then
    "$PYTHON" -m model.trainer.qwen_lora_sft --config model/config/distill_glm53_pilot.json --max-updates 2
fi
"$PYTHON" -m model.trainer.qwen_lora_sft --config model/config/distill_glm53_pilot.json --resume "$RUN/student/checkpoint.pt"
for epoch in 01 02 03; do
    if [[ -f "$RUN/evaluation/epoch_${epoch}_val.json" ]]; then continue; fi
    "$PYTHON" -m model.distillation.evaluate --base runs/distill_fullsft_base \
        --adapter "$RUN/student/epoch_${epoch}/adapter" --data-dir "$RUN/data" \
        --output "$RUN/evaluation/epoch_${epoch}_val.json" --panel val
done
selected=$("$PYTHON" -m model.distillation.report select)
if [[ ! -f "$RUN/evaluation/selected_test.json" ]]; then
"$PYTHON" -m model.distillation.evaluate --base runs/distill_fullsft_base \
    --adapter "$selected" --data-dir "$RUN/data" --output "$RUN/evaluation/selected_test.json" --panel test
fi
"$PYTHON" -m model.distillation.report summarize
printf 'DISTILL_EXPERIMENT_COMPLETE\n'
