"""Compare matched binary, trajectory and turn-credit GRPO runs, exporting no raw chats."""
import argparse
import json
from pathlib import Path

from model.trainer import agentic_grpo as rl
from model.trainer.audit_agentic_grpo import audit, check, differences, load, paired, replay


SEEDS = ("42", "43")
MODES = ("trajectory", "binary", "step")


def initial_sampling(a, b):
    """Distinguish policy/action differences from tiny floating point logp variation."""
    check([r["id"] for r in a] == [r["id"] for r in b], "Unpaired first batch")
    check(len(a) == rl.GROUP * 4, "First batch incomplete")
    matched = sum(r["outputs"] == s["outputs"] and r["trace"] == s["trace"] for r, s in zip(a, b))
    if matched != len(a):
        return dict(identical_trajectories=matched, total=len(a), max_abs_logp_difference=None)
    errors = []
    for r, s in zip(a, b):
        left, right = r["sampled_logp"], s["sampled_logp"]
        check(list(map(len, left)) == list(map(len, right)), "Mismatched sampled token counts")
        errors.extend(abs(x-y) for u, v in zip(left, right) for x, y in zip(u, v))
    return dict(identical_trajectories=matched, total=len(a), max_abs_logp_difference=max(errors))


def cost_on_intersection(rows):
    """Same denominator for every arm. Exclude no-tool greetings and clarification."""
    for group in rows.values():
        paired(rows["v4"], group)
    idx = [i for i, r in enumerate(rows["v4"]) if r["family"] not in ("no_tool", "clarify")
           and all(group[i]["passed"] for group in rows.values())]
    return dict(n=len(idx), totals={key: {metric: sum(group[i][metric] for i in idx)
                                        for metric in ("calls", "repeats", "tokens", "input_tokens")}
                                   for key, group in rows.items()})


def screen(baseline, trial):
    """Offline screening only. Never deploy a checkpoint from this report."""
    tools = trial["tools"]
    recovery = tools["versus_v4"]["common_misses"]
    reasons = []
    if tools["passed"] <= baseline["tools"]["passed"]:
        reasons.append("no_net_gain")
    if tools["retrieval_passed"] < baseline["tools"]["retrieval_passed"]:
        reasons.append("retrieval_regression")
    if trial["old"]["versus_v4"]["lost"]:
        reasons.append("lost_old_cases")
    if not recovery["total"]:
        reasons.append("no_matched_recovery_cases")
    elif recovery["candidate"] < recovery["baseline"]:
        reasons.append("recovery_regression")
    return reasons


def compare(trajectory_root, experiment_root):
    roots = {m: trajectory_root if m == "trajectory" else experiment_root/m for m in MODES}
    pinned = trajectory_root/"42/baseline"
    bundles = {m: audit(folder, m, pinned) for m, folder in roots.items()}
    previous = bundles["trajectory"]
    baseline = previous["evaluation"]["v4"]
    config = dict(previous["configuration"])
    historical_sha = config.pop("script_sha")
    check(bundles["binary"]["configuration"]["script_sha"] == bundles["step"]["configuration"]["script_sha"],
          "Training revisions differ")
    config.update(trajectory_script_sha=historical_sha, new_script_sha=bundles["step"]["configuration"]["script_sha"],
                  step_scale=rl.CREDIT_SCALE)
    result = dict(config=config, baseline=baseline, arms={}, contrasts={}, common_cost={})
    _, tasks = rl.panels()
    v4 = [replay(t, r) for t, r in zip(tasks, load(pinned/"test.json"))]
    for mode, bundle in bundles.items():
        check(bundle["evaluation"]["v4"] == baseline, "Inconsistent baseline")
        check(all(config[k] == v for k, v in bundle["configuration"].items() if k != "script_sha"),
              "Different task hashes, start point or optimization settings")
        arm = dict(replication=bundle["replication"])
        for seed in SEEDS:
            train = bundle["training"][seed]
            tools = bundle["evaluation"][seed]["tools"]
            arm[seed] = dict(
                training={k: v for k, v in train.items() if k != "sample"},
                sample={k: train["sample"][k] for k in ("total", "passed", "repeats", "calls", "turns",
                                                        "tokens", "input_tokens", "statuses")},
                tools=tools, old=bundle["evaluation"][seed]["old"])
            arm[seed]["screen_failures"] = screen(baseline, arm[seed])
            if mode != "trajectory":
                first = load(trajectory_root/seed/"batch_00.json")["records"]
                new = load(roots[mode]/seed/"batch_00.json")["records"]
                arm[seed]["first_batch_vs_trajectory"] = initial_sampling(first, new)
        arm["eligible_for_fresh_validation"] = all(not arm[s]["screen_failures"] for s in SEEDS)
        result["arms"][mode] = arm

    for seed in SEEDS:
        trials = {m: [replay(t, r) for t, r in zip(tasks, load(folder/seed/"test.json"))]
                  for m, folder in roots.items()}
        result["common_cost"][seed] = cost_on_intersection({"v4": v4, **trials})
        for a, b in (("trajectory", "step"), ("binary", "step"), ("binary", "trajectory")):
            delta = differences(trials[a], trials[b])
            delta["old"] = paired(load(roots[a]/seed/"old.json"), load(roots[b]/seed/"old.json"))
            result["contrasts"].setdefault(b+"_minus_"+a, {})[seed] = delta
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("trajectory_root", type=Path)
    parser.add_argument("experiment_root", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.trajectory_root, args.experiment_root), ensure_ascii=False, indent=2,
                     allow_nan=False))
