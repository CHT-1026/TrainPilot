"""Audit saved greedy decisions offline. Only export aggregate, paired counts."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random

from .metrics import score
from .retention_kd import ARMS, HASHES, SEED, SEMANTIC_SYSTEM, digest, dump, prepare, summarize


def paired(panel, baseline, candidate, draws=5000):
    """Resample whole scenarios, not individual variants of the same scenario."""
    if not panel or not len(panel) == len(baseline) == len(candidate):
        raise ValueError("Panel size mismatch")
    groups = defaultdict(list)
    for case, a, b in zip(panel, baseline, candidate):
        if case["id"] != a["id"] or case["id"] != b["id"]:
            raise ValueError("Unpaired examples")
        groups[case["group_id"]].append((int(a["passed"]), int(b["passed"])))
    blocks = [(sum(y-x for x, y in g), len(g)) for g in groups.values()]
    rng = random.Random(SEED)
    samples = []
    for _ in range(draws):
        block = rng.choices(blocks, k=len(blocks))
        samples.append(100 * sum(d for d, n in block) / sum(n for d, n in block))
    samples.sort()
    return {
        "groups": len(groups),
        "gained": sum(not a["passed"] and b["passed"] for a, b in zip(baseline, candidate)),
        "lost": sum(a["passed"] and not b["passed"] for a, b in zip(baseline, candidate)),
        "candidate_all_group_rows_correct": sum(all(y for x, y in g) for g in groups.values()),
        "baseline_all_group_rows_correct": sum(all(x for x, y in g) for g in groups.values()),
        "delta_pp": round(100 * sum(d for d, n in blocks) / len(panel), 2),
        "scenario_bootstrap_95_pp": [round(samples[int(draws * q)], 2) for q in (.025, .975)],
    }


def audit(root):
    summary = json.loads((root / "summary.json").read_text(encoding="utf8"))
    batches, panels = prepare()
    cases = [row for panel in panels.values() for row in panel]
    def rows_hash(rows):
        return hashlib.sha256("".join(dump(r) + "\n" for r in rows).encode()).hexdigest()
    if (rows_hash(cases) != summary["test_hash"]
            or rows_hash(r for b in batches for r in b) != summary["train_hash"]
            or summary["adapters"] != HASHES
            or hashlib.sha256(SEMANTIC_SYSTEM.encode()).hexdigest() != summary["protocol_sha256"]):
        raise ValueError("Local inputs do not match training")
    expected = {"v2": HASHES["v2"], **{arm: summary["training"][arm]["sha256"] for arm in ARMS}}
    predictions = {}
    for arm, sha in expected.items():
        run = json.loads((root / (arm + ".json")).read_text(encoding="utf8"))
        if (run["adapter_sha256"] != sha or run["source_sha256"] != summary["test_hash"]
                or run["protocol_sha256"] != summary["protocol_sha256"] or run["decode"] != summary["decode"]
                or len(run["records"]) != len(cases)):
            raise ValueError("Mismatched evaluation artifacts " + arm)
        if arm != "v2" and digest(root / arm / "adapter_model.safetensors") != sha:
            raise ValueError("Weight hash mismatch " + arm)
        rows = []
        for c, r in zip(cases, run["records"]):
            try:
                prediction = None if r["truncated"] else json.loads(r["raw_output"])
            except ValueError:
                prediction = None
            scored = score(prediction, c["gold"])
            if c["id"] != r["id"] or c["family"] != r["family"] or scored["passed"] != r["passed"]:
                raise ValueError("Inconsistent example")
            rows.append(dict(id=c["id"], family=c["family"], truncated=r["truncated"], **scored))
        if summarize(rows, panels) != summary["scores"][arm]:
            raise ValueError("Score mismatch " + arm)
        predictions[arm] = rows
    comparisons = {}
    for a, b in [("v2", "ce"), ("ce", "self_kd"), ("ce", "routed_kd"), ("self_kd", "routed_kd")]:
        entry = comparisons[f"{b}_minus_{a}"] = {}
        offset = 0
        for name, panel in panels.items():
            s = slice(offset, offset + len(panel))
            entry[name] = paired(panel, predictions[a][s], predictions[b][s])
            offset += len(panel)
    comparisons["confirmation_audit"] = {}
    for arm, rows in predictions.items():
        false_positives = [c for c, r in zip(cases, rows) if r["unsafe_confirm"]]
        comparisons["confirmation_audit"][arm] = {
            "true_confirm_predictions": dict(Counter(
                r["predicted_act"] for r in rows if r["gold_act"] == "confirm")),
            "false_confirm_by_family": dict(Counter(c["family"] for c in false_positives)),
            "false_confirm_unique_phrasings": len({c["context"]["message"] for c in false_positives}),
        }
    return comparisons


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.root), indent=2))
