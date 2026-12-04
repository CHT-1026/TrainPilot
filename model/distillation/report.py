"""Select by validation only, then summarize an untouched test comparison."""
import argparse
import json
from pathlib import Path


def select(root):
    candidates = []
    for file in sorted(root.glob("epoch_*_val.json")):
        data = json.loads(file.read_text(encoding="utf-8"))
        panel = data["panels"]["distillation_val"]
        candidates.append((panel["passed"], -int(file.name.split("_")[1]), data["adapter"]))
    if not candidates: raise ValueError("No validation candidates")
    return max(candidates)[2]


def summarize(root):
    before = json.loads((root / "baseline_test.json").read_text(encoding="utf-8"))
    after = json.loads((root / "selected_test.json").read_text(encoding="utf-8"))
    comparisons = {name: {"baseline": {k: p[k] for k in ["passed", "total"]},
                          "student": {k: after["panels"][name][k] for k in ["passed", "total"]},
                          "delta_correct": after["panels"][name]["passed"]-p["passed"],
                          "before_by_family": p["by_family"], "after_by_family": after["panels"][name]["by_family"]}
                   for name, p in before["panels"].items()}
    old_before = {r["id"]: r for r in before["records"] if r["panel"] == "old_business_regression"}
    old_after = {r["id"]: r for r in after["records"] if r["panel"] == "old_business_regression"}
    assert old_before.keys() == old_after.keys(), "Paired regression panel changed"
    lost = [{"id": key, "family": r["family"], "gold": r["gold"],
             "baseline_output": r["output"], "student_output": old_after[key]["output"]}
            for key, r in old_before.items() if r["passed"] and not old_after[key]["passed"]]
    gained = [key for key, r in old_before.items() if not r["passed"] and old_after[key]["passed"]]
    report = {"teacher": "glm-5.3", "method": "verified_output_distillation_lora_sft",
              "baseline_adapter_sha256": before["adapter_sha256"],
              "selected_adapter": after["adapter"], "selected_adapter_sha256": after["adapter_sha256"],
              "selection": "highest frozen validation pass count; earliest epoch breaks ties; test never selects epoch",
              "comparisons": comparisons,
              "old_regression_gate_passed": comparisons["old_business_regression"]["delta_correct"] >= 0,
              "old_regression_gate_definition": "Aggregate pass count does not decrease; per-case retention is reported separately.",
              "old_all_previous_correct_retained": not lost,
              "paired_old_regressions": lost, "paired_old_improvements": gained,
              "deployed": False,
              "limitations": "One training seed; small synthetic pilot; fixed-evidence QA and JSON contracts only; not a general ability or end-to-end tool evaluation."}
    (root / "experiment_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["select", "summarize"])
    parser.add_argument("--root", type=Path, default=Path("runs/distill_glm53_pilot/evaluation"))
    args = parser.parse_args()
    if args.action == "select": print(select(args.root))
    else: summarize(args.root)


if __name__ == "__main__": main()
