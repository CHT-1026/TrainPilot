"""Post-hoc scoring bug audit; never alter samples, weights or epoch selection.

The frozen scorer incorrectly rejects the grammatical temporal particle 时.
Keep original model text and original scores, and score BOTH saved outputs with
one narrowly documented equivalence correction. This is not a fresh holdout run.
"""
from collections import defaultdict
import json
from pathlib import Path

from model.distillation.output_data import digest, read_rows, validate


def audit_validate(problem, output):
    if problem.get("family") == "rag_time":
        output = output.replace("在2024年时", "在2024年")
    return validate(problem, output)


def main():
    root = Path("runs/distill_glm53_pilot")
    evaluation = root / "evaluation"
    problems = read_rows(root / "data/problems_test.jsonl") + read_rows(root / "data/regression_test.jsonl")
    by_id = {r["id"]: r for r in problems}
    results, corrections = {}, []
    for name in ["baseline_test", "selected_test"]:
        saved = json.loads((evaluation / f"{name}.json").read_text(encoding="utf-8"))
        panels = defaultdict(lambda: {"passed": 0, "total": 0})
        for r in saved["records"]:
            passed = r["finish_reason"] != "max_new_tokens" and audit_validate(by_id[r["id"]], r["output"])
            panels[r["panel"]]["total"] += 1
            panels[r["panel"]]["passed"] += int(passed)
            if passed != r["passed"]:
                corrections.append({"model": name, "id": r["id"], "original_passed": r["passed"],
                                    "audited_passed": passed, "original_output": r["output"],
                                    "reason": "Allow the grammatical temporal particle 时; facts, years and citations remain checked."})
        results[name] = dict(panels)
    report = {"posthoc": True, "training_changed": False, "epoch_selection_changed": False,
              "new_generation_calls": 0, "scoring_fix": "Normalize 在2024年时 to 在2024年 before the existing conservative factual check.",
              "original_scores_preserved_in": ["baseline_test.json", "selected_test.json"],
              "input_sha256": {name: digest(evaluation / f"{name}.json") for name in results},
              "audited_scores": results, "corrections": corrections,
              "limitations": "Post-hoc evaluation repair, not a newly untouched benchmark or proof of broad semantic accuracy."}
    (evaluation / "scoring_audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = json.loads((evaluation / "experiment_report.json").read_text(encoding="utf-8"))
    summary["posthoc_scoring_audit"] = {k: report[k] for k in ["posthoc", "training_changed", "epoch_selection_changed", "audited_scores", "scoring_fix"]}
    (evaluation / "experiment_report.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "corrections"}, ensure_ascii=False))


if __name__ == "__main__": main()
