"""Re-execute sampled and greedy tool actions, compare paired outcomes, export aggregates only."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

from model.trainer import agentic_grpo as rl
from model.distillation.round2_data import validate as validate_old


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def replay(task, row):
    ep = rl.Episode(task)
    check(len(row["outputs"]) == row["turns"] <= rl.ROUNDS, "Round count")
    evidence = set(map(tuple, task["required_evidence"]))
    empty_before_evidence = False
    for i, text in enumerate(row["outputs"]):
        check(ep.status is None, "Trailing turn after termination")
        prev_calls = len(ep.env.calls)
        before = set(ep.env.delivered)
        ep.apply(text, not (i == row["turns"] - 1 and row["status"] == "truncated"))
        # Stricter than the raw empty-hit diagnostic: missing evidence at the time
        # of the empty search and a later, distinct model decision must supply it.
        if (evidence - before and evidence - set(ep.env.delivered)
                and any(c["result"].get("hits") == [] for c in ep.env.calls[prev_calls:])):
            empty_before_evidence = True
    if row["status"] == "context_limit" and ep.status is None:
        ep.status = "context_limit"
    check(ep.env.calls == row["trace"], "Observation does not reproduce")
    for key, value in ep.record().items():
        if key not in {"tokens", "input_tokens", "turns"}:
            check(row[key] == value, "Scoring mismatch " + key)
    if "sampled_logp" in row:
        lp = row["sampled_logp"]
        check(len(lp) == row["turns"] and sum(map(len, lp)) == row["tokens"], "Bad logp lengths")
        check(all(math.isfinite(v) and v <= 0 for turn in lp for v in turn), "Bad sampled logp")
    return dict(**row, needs_recovery=empty_before_evidence,
                recovered_after_miss=empty_before_evidence and row["passed"])


def stats(rows):
    n = len(rows)
    totals = {k: sum(r[k] for r in rows) for k in ("passed", "calls", "turns", "tokens", "input_tokens",
                                                   "repeats", "needs_recovery", "recovered_after_miss")}
    by_family = {}
    for f in sorted({r["family"] for r in rows}):
        group = [r for r in rows if r["family"] == f]
        by_family[f] = dict(total=len(group), passed=sum(r["passed"] for r in group),
                            calls=sum(r["calls"] for r in group))
    retrieval = [r for r in rows if r["family"] not in ("no_tool", "clarify")]
    failed = [r for r in rows if not r["passed"] and r["family"] not in ("missing", "no_tool", "clarify")]
    return dict(total=n, **totals, by_family=by_family, statuses=dict(Counter(r["status"] for r in rows)),
                failed_despite_complete_evidence=sum(r["coverage"] == 1 for r in failed),
                failed_without_complete_evidence=sum(r["coverage"] < 1 for r in failed),
                retrieval_total=len(retrieval), retrieval_passed=sum(r["passed"] for r in retrieval),
                errors=dict(Counter(e for r in rows for e in r["errors"])),
                actual_tools=dict(Counter(c["name"] if c["name"] in {"search", "list", "read"} else "unknown"
                                          for row in rows for c in row["trace"])))


def paired(base, rows):
    check([r["id"] for r in base] == [r["id"] for r in rows], "Unpaired evaluation")
    wins = sum(not x["passed"] and y["passed"] for x, y in zip(base, rows))
    losses = sum(x["passed"] and not y["passed"] for x, y in zip(base, rows))
    return dict(gained=wins, lost=losses, delta=wins-losses)


def differences(base, rows):
    """Paired costs and matched recovery. Do not equate different triggered subsets."""
    d = paired(base, rows)
    common = [(x, y) for x, y in zip(base, rows) if x["needs_recovery"] and y["needs_recovery"]]
    d["common_misses"] = dict(total=len(common), baseline=sum(x["passed"] for x, _ in common),
                              candidate=sum(y["passed"] for _, y in common))
    d["calls_delta"] = sum(y["calls"] - x["calls"] for x, y in zip(base, rows))
    solved = [(x, y) for x, y in zip(base, rows) if x["passed"] and y["passed"]]
    d["both_solved"] = dict(total=len(solved), baseline_calls=sum(x["calls"] for x, _ in solved),
                            candidate_calls=sum(y["calls"] for _, y in solved))
    return d


def replicated_changes(base, first, second):
    """Three-way comparisons expose offsetting errors hidden by aggregate scores."""
    paired(base, first)
    paired(base, second)
    counts = Counter()
    for a, b, c in zip(base, first, second):
        key = "".join("1" if r["passed"] else "0" for r in (a, b, c))
        counts[key] += 1
    return dict(gained_both=counts["011"], lost_both=counts["100"],
                pattern_v4_42_43=dict(sorted(counts.items())))


def train_stats(folder, train):
    batches, flat, binary_flat, any_success, active_tokens = [], 0, 0, 0, 0
    all_rows = []
    for i in range(rl.STEPS):
        b = load(folder / f"batch_{i:02}.json")
        info = b["stats"]
        check(info["step"] == i+1, "Step sequence")
        rows = b["records"]
        check(len(rows) == rl.GROUP*4, "Batch size")
        check(info["successes"] == sum(r["passed"] for r in rows), "Sample success count")
        batches.append(info)
        for k, task in enumerate(train[4*i:4*i+4]):
            group = [replay(task, r) for r in rows[k*rl.GROUP:(k+1)*rl.GROUP]]
            check(all("sampled_logp" in r for r in group), "Missing training logp")
            flat_group = len({r["reward"] for r in group}) == 1
            flat += flat_group
            binary_flat += len({r["passed"] for r in group}) == 1
            any_success += any(r["passed"] for r in group)
            if not flat_group:
                active_tokens += sum(r["tokens"] for r in group)
            all_rows.extend(group)
    for key, value in (("flat", flat), ("binary_flat", binary_flat), ("pass_at_group", any_success),
                       ("action_tokens", active_tokens)):
        check(sum(r.get(key, 0) for r in batches) == value, "Mismatch " + key)
    check(active_tokens > 0, "No learning signal")
    weighted = {k: sum(r.get(k, 0) * r.get("action_tokens", 0) for r in batches) / active_tokens
                for k in ("kl", "clip_fraction", "abs_logp_gap")}
    return dict(groups=len(train), flat=flat, binary_flat=binary_flat, pass_at_group=any_success,
                updates=sum(r["active"] > 0 for r in batches), action_tokens=active_tokens,
                grad_clipped=sum(r.get("grad_norm", 0) > 1 for r in batches),
                seconds=batches[-1]["seconds"], **weighted, sample=stats(all_rows))


def audit(root):
    train, test = rl.panels()
    old = rl.read(rl.OLD)
    report = {"configuration": {}, "training": {}, "evaluation": {}}
    baseline, first = {}, {}
    report["replication"] = {}
    for seed in (42, 43):
        folder = root / str(seed)
        meta = load(folder / "meta.json")
        check(meta["seed"] == seed and meta["start_sha"] == rl.START, "Wrong seed or initial adapter")
        check(meta["script_sha"] == rl.sha(rl.__file__), "Training code differs")
        check(meta["old_sha"] == rl.sha(rl.OLD), "Regression panel mismatch")
        for name, panel in [("train", train), ("test", test)]:
            path = folder / (name + "_tasks.json")
            check(load(path) == panel and meta[name+"_sha"] == rl.sha(path), "Task mismatch")
        check(meta["candidate_sha"] == rl.sha(folder / "adapter/adapter_model.safetensors"), "Adapter mismatch")
        config = {k: meta[k] for k in ("start_sha", "script_sha", "train_sha", "test_sha", "old_sha",
                                       "group", "steps", "lr", "beta", "clip", "max_tokens", "rounds",
                                       "calls", "trainable")}
        if seed == 42:
            report["configuration"] = config
        check(config == report["configuration"], "Different settings across seeds")
        report["training"][str(seed)] = dict(**train_stats(folder, train), gpu=meta["gpu"],
                                             peak_allocated=meta["peak_allocated"], adapter_sha=meta["candidate_sha"])
        for label, directory in ([("v4", folder / "baseline")] if seed == 42 else []) + [(str(seed), folder)]:
            raw, previous = load(directory / "test.json"), load(directory / "old.json")
            check(len(raw) == len(test) and len(previous) == len(old), "Incomplete evaluation")
            records = [replay(t, r) for t, r in zip(test, raw)]
            for t, r in zip(old, previous):
                check(r["id"] == t["id"], "Old panel order")
                # No stop flags were persisted on the old panel. Never count an
                # unverified answer as correct. Flag any parser disagreement.
                check(bool(validate_old(t, r["output"])) == r["passed"], "Old answer mismatch")
            result = dict(tools=stats(records), old=dict(total=len(old), passed=sum(r["passed"] for r in previous)))
            for key, items in (("tools", records), ("old", previous)):
                if label == "v4":
                    baseline[key] = items
                else:
                    result[key]["versus_v4"] = (differences if key == "tools" else paired)(baseline[key], items)
                    if seed == 42:
                        first[key] = items
                    else:
                        report["replication"][key] = replicated_changes(baseline[key], first[key], items)
            report["evaluation"][label] = result
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.root), ensure_ascii=False, indent=2, allow_nan=False))
