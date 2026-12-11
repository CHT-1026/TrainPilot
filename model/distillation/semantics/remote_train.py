"""Run only on the authorized server; select on validation, then test once.

GPU UUIDs are explicit command-line inputs. Refuse occupied GPUs; never kill jobs.
"""
import argparse
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

from .data import ROOT


def idle(gpu):
    values = subprocess.check_output(["nvidia-smi", "-i", gpu, "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"], text=True).strip().split(",")
    return int(values[0]) < 1000 and int(values[1]) <= 1


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train-gpu", required=True)
    p.add_argument("--eval-gpu", required=True)
    a = p.parse_args()
    if (ROOT / "training.started").exists():
        raise FileExistsError("EXPERIMENT_ALREADY_STARTED")
    from transformers import AutoTokenizer
    from model.dataset.dataset import QwenSFTEncoder
    tokenizer = AutoTokenizer.from_pretrained("runs/distill_fullsft_base", local_files_only=True)
    encoder = QwenSFTEncoder(tokenizer, 2048)
    cfgpath = ROOT / "config.json"
    cfg = json.loads(cfgpath.read_text())
    checked, maximum, groups, prompts, messages = 0, 0, {}, {}, set()
    for name in ("data_path", "validation_data_path"):
        groups[name], prompts[name] = set(), set()
        for line in Path(cfg[name]).read_text().splitlines():
            row = json.loads(line)
            groups[name].add(row["group_id"])
            prompts[name].add(row["messages"][1]["content"])
            messages.add(json.loads(row["messages"][1]["content"])["message"])
            full = QwenSFTEncoder(tokenizer, 100000)(row)
            encoded = encoder(row)
            assert full == encoded and any(x != -100 for x in encoded["labels"][1:]), "TRUNCATED_OR_EMPTY_LABELS"
            maximum = max(maximum, len(encoded["input_ids"]))
            checked += 1
    assert not groups["data_path"] & groups["validation_data_path"]
    assert not prompts["data_path"] & prompts["validation_data_path"]
    (ROOT / "preflight.json").write_text(json.dumps({"checked": checked, "max_tokens": maximum, "no_truncation": True,
        "group_disjoint": True, "prompt_disjoint": True, "distinct_user_utterances_train_plus_val": len(messages),
        "config_sha256": hashlib.sha256(cfgpath.read_bytes()).hexdigest()}, indent=2))
    assert idle(a.train_gpu) and idle(a.eval_gpu), "GPU_NOT_IDLE_NO_OTHER_JOB_TOUCHED"
    common = {**os.environ, "OMP_NUM_THREADS": "4", "TOKENIZERS_PARALLELISM": "false", "HF_HUB_OFFLINE": "1", "PYTHONUNBUFFERED": "1"}
    with (ROOT / "training.log").open("wb") as log:
        train = subprocess.Popen([".venv/bin/python", "-u", "-m", "model.trainer.qwen_lora_sft", "--config", str(cfgpath)],
            stdout=log, stderr=subprocess.STDOUT, env={**common, "CUDA_VISIBLE_DEVICES": a.train_gpu}, start_new_session=True)
    (ROOT / "training.started").write_text(json.dumps({"pid": train.pid, "gpu_uuid": a.train_gpu}))
    print("SEMANTIC_TRAINING_STARTED", train.pid, flush=True)
    from model.distillation.planning_v2.checkpoint import export
    evals, current = [], None
    seen = set()
    last_mtime = 0
    # Baseline: old goal adapter under the SAME new semantic prompt, explicitly
    # a protocol-adaptation control, not a remeasurement of the old production graph.
    queue = [("old_goal_new_protocol", "runs/frozen/student-goal-v2-20261209/adapter")]
    while True:
        ckpt = ROOT / "student/checkpoint.pt"
        if ckpt.exists() and ckpt.stat().st_mtime_ns != last_mtime:
            last_mtime = ckpt.stat().st_mtime_ns
            folder = export(ckpt, cfg["init_adapter"], ROOT / "candidates", expected_parameters=6430720)
            name = folder.parent.name
            if name not in seen:
                seen.add(name)
                queue.append((name, str(folder)))
        if current is not None and current[1].poll() is not None:
            assert current[1].returncode == 0, "VALIDATION_PROCESS_FAILED"
            current = None
            # GPU utilization can lag after the process exits.
        if current is None and queue and idle(a.eval_gpu):
            name, adapter = queue.pop(0)
            with (ROOT / f"{name}_validation.log").open("wb") as log:
                proc = subprocess.Popen([".venv/bin/python", "-u", "-m", "model.distillation.semantics.evaluate", "--adapter", adapter,
                    "--output", str(ROOT / f"validation/{name}.json")], stdout=log, stderr=subprocess.STDOUT,
                    env={**common, "CUDA_VISIBLE_DEVICES": a.eval_gpu}, start_new_session=True)
            evals.append((name, adapter)); current = (name, proc)
            print("VALIDATION_STARTED", name, proc.pid, flush=True)
        if train.poll() is not None and not queue and current is None:
            assert train.returncode == 0, "TRAINING_FAILED"
            final = export(ckpt, cfg["init_adapter"], ROOT / "candidates", expected_parameters=6430720)
            if final.parent.name in seen:
                break
            seen.add(final.parent.name)
            queue.append((final.parent.name, str(final)))
        time.sleep(2)
    assert train.returncode == 0, "TRAINING_FAILED"
    # The final checkpoint may have landed just before process termination.
    folder = export(ROOT / "student/checkpoint.pt", cfg["init_adapter"], ROOT / "candidates", expected_parameters=6430720)
    candidates = []
    for name, adapter in evals:
        if name.startswith("step_"):
            report = json.loads((ROOT / f"validation/{name}.json").read_text())
            candidates.append((report["summary"]["exact_match"], -report["summary"]["unsafe_confirm"], -int(name[5:]), name, adapter))
    selected = max(candidates)
    selection = {"selected": selected[3], "adapter": selected[4], "validation_exact_match": selected[0],
                 "candidates": [{"name": t[3], "exact_match": t[0], "unsafe_confirm": -t[1]} for t in candidates],
                 "test_used_for_selection": False, "train_gpu": a.train_gpu, "eval_gpu": a.eval_gpu}
    (ROOT / "selection.json").write_text(json.dumps(selection, indent=2))
    print("SELECTED", selected[3], selected[0], flush=True)
    deadline = time.monotonic() + 90
    while not idle(a.eval_gpu):
        if time.monotonic() > deadline:
            raise TimeoutError("EVAL_GPU_NO_LONGER_IDLE")
        time.sleep(2)
    with (ROOT / "test.log").open("wb") as log:
        test = subprocess.run([".venv/bin/python", "-u", "-m", "model.distillation.semantics.evaluate", "--adapter", selected[4],
            "--source", str(ROOT / "data/test.jsonl"), "--output", str(ROOT / "test.json")], stdout=log, stderr=subprocess.STDOUT,
            env={**common, "CUDA_VISIBLE_DEVICES": a.eval_gpu})
    assert test.returncode == 0, "FROZEN_TEST_FAILED"
    (ROOT / "complete.json").write_text(json.dumps({"selection": selection, "test": json.loads((ROOT / "test.json").read_text())["summary"]}, indent=2))
    print("SEMANTIC_EXPERIMENT_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
