"""Evaluate every frozen problem, including cases the teacher failed.

Reports task-specific programmatic checks, not an overall Agent accuracy.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import time

from model.distillation.output_data import digest, read_rows, validate


def main():
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from model.serving.weights import generate
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--panel", choices=["val", "test", "opaque_val", "opaque_test"], default="test")
    parser.add_argument("--dataset-format", choices=["pilot", "round2"], default="pilot")
    args = parser.parse_args()
    if args.output.exists(): raise FileExistsError("Evaluation output exists")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(args.base, local_files_only=True)
    base = AutoModelForCausalLM.from_pretrained(args.base, local_files_only=True,
                                               dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda")
    model = PeftModel.from_pretrained(base, args.adapter).eval()
    if args.dataset_format == "round2":
        from model.distillation.round2_data import validate as round2_validate
        from model.distillation.audit_scores import audit_validate
        if args.panel.startswith('opaque_'):
            split=args.panel.split('_')[1]
            panels={args.panel:read_rows(args.data_dir/f'problems_{split}_opaque.jsonl')}
        else:panels = {"fresh_"+args.panel: read_rows(args.data_dir / f"problems_{args.panel}.jsonl")}
        if args.panel == "val":panels["old_development"] = read_rows(args.data_dir / "old_development.jsonl")
        elif args.panel == "test":
            legacy=read_rows(args.data_dir / "legacy_test.jsonl")
            panels["historical_pilot_test"]=[r for r in legacy if r["split"]=="test"]
            panels["old_business_regression"]=[r for r in legacy if r["split"]=="regression"]
    else:
        panels = {"distillation_"+args.panel: read_rows(args.data_dir / f"problems_{args.panel}.jsonl")}
        if args.panel == "test": panels["old_business_regression"] = read_rows(args.data_dir / "regression_test.jsonl")
    max_new_tokens=512 if args.dataset_format == "round2" else 256
    summaries, records = {}, []
    started = time.monotonic()
    for panel, rows in panels.items():
        groups = defaultdict(lambda: {"passed": 0, "total": 0})
        for index, row in enumerate(rows):
            messages=row["messages"] if "messages" in row else [{"role":"user","content":row["prompt"]}]
            ids = tokenizer.apply_chat_template(messages,
                                                tokenize=True, add_generation_prompt=True, enable_thinking=False)
            result = generate(model, tokenizer, ids, "cuda", max_new_tokens=max_new_tokens)
            check=(audit_validate if panel in {"historical_pilot_test","old_business_regression"} else round2_validate) if args.dataset_format=="round2" else validate
            ok = result["stop_reason"] != "max_new_tokens" and check(row, result["text"])
            record = {"panel": panel, "id": row["id"], "family": row["family"], "passed": ok,
                      "gold": row.get("gold",row.get("gold_text")), "output": result["text"], "finish_reason": result["stop_reason"]}
            records.append(record)
            groups[row["family"]]["total"] += 1
            groups[row["family"]]["passed"] += int(ok)
            if (index+1) % 20 == 0 or index+1 == len(rows):
                print(json.dumps({"panel": panel, "done": index+1, "total": len(rows)}), flush=True)
        summaries[panel] = {"passed": sum(r["passed"] for r in records if r["panel"] == panel),
                            "total": len(rows), "by_family": dict(groups)}
    report = {"adapter": args.adapter, "adapter_sha256": digest(Path(args.adapter) / "adapter_model.safetensors"),
              "base_export_sha256": digest(Path(args.base) / "export_manifest.json"),
              "decode": "greedy", "max_new_tokens": max_new_tokens, "dataset_format":args.dataset_format, "precision": "bfloat16_base_fp32_adapter",
              "panels": summaries, "seconds": round(time.monotonic()-started, 2), "records": records,
              "limitations": "Small synthetic frozen holdout and old JSON regression; no claim of general semantic or end-to-end Agent accuracy."}
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "records"}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
