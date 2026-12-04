#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
export CUDA_VISIBLE_DEVICES="${TRAINPILOT_GPU_UUID:?Explicit checked GPU UUID required}"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
PYTHON=.venv/bin/python
RUN=runs/tool_distill_v3
SOURCE=runs/frozen/student-tool-distill-v2-20261204/adapter
mkdir -p "$RUN/evaluation"
exec 9>"$RUN/experiment.lock"
flock -n 9 || exit 1
trap 'echo "$?" > "$RUN/experiment.exit-code"' EXIT
free=$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=memory.free --format=csv,noheader,nounits)
if (( free < 40000 )); then exit 2; fi
"$PYTHON" -m model.distillation.tool_learning.round3_control prepare
if [[ ! -f "$RUN/student/checkpoint.pt" ]]; then
 "$PYTHON" -m model.trainer.qwen_lora_sft --config model/config/tool_distill_v3.json --max-updates 2
fi
"$PYTHON" -m model.trainer.qwen_lora_sft --config model/config/tool_distill_v3.json --resume "$RUN/student/checkpoint.pt"
tool_eval() {
 local name="$1" adapter="$2" split="$3"
 if [[ ! -f "$RUN/evaluation/${name}_${split}.json" ]]; then
  "$PYTHON" -m model.distillation.tool_learning.evaluate --adapter "$adapter" --data-dir "$RUN/data" --split "$split" --output "$RUN/evaluation/${name}_${split}.json"
 fi
}
for epoch in 01 02; do
 tool_eval "epoch_$epoch" "$RUN/student/epoch_${epoch}/adapter" val
 if [[ ! -f "$RUN/evaluation/epoch_${epoch}_development.json" ]]; then
 "$PYTHON" -m model.distillation.tool_learning.retention --adapter "$RUN/student/epoch_${epoch}/adapter" --panel development --output "$RUN/evaluation/epoch_${epoch}_development.json"
 fi
done
selected=$("$PYTHON" -m model.distillation.tool_learning.round3_control select)
tool_eval candidate "$selected" test
tool_eval baseline "$SOURCE" test
if [[ ! -f "$RUN/evaluation/candidate_historical120.json" ]]; then
 "$PYTHON" -m model.distillation.tool_learning.evaluate --adapter "$selected" --data-dir runs/tool_distill_v1/data --split test --output "$RUN/evaluation/candidate_historical120.json"
fi
cp runs/tool_distill_v2/evaluation/candidate_test.json "$RUN/evaluation/baseline_historical120.json"
if [[ ! -f "$RUN/evaluation/candidate_regression.json" ]]; then
"$PYTHON" -m model.distillation.tool_learning.retention --adapter "$selected" --panel regression --output "$RUN/evaluation/candidate_regression.json"
fi
if [[ ! -f "$RUN/evaluation/candidate_opaque.json" ]]; then
"$PYTHON" -m model.distillation.evaluate --base runs/distill_fullsft_base --adapter "$selected" --data-dir runs/distill_glm53_round2/data --dataset-format round2 --panel opaque_test --output "$RUN/evaluation/candidate_opaque.json"
fi
"$PYTHON" -m model.distillation.tool_learning.round3_control report
echo ROUND3_COMPLETE
