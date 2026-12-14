"""Re-execute sampled and greedy tool actions, compare paired outcomes, export aggregates only."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

from model.trainer import agentic_grpo as rl
from model.distillation.round2_data import validate as validate_old

# Frozen trajectory-only trainer from b3a1212. Its artifacts predate the mode field.
TRAJECTORY_SHA = "414194e609c427a5e39f617dbd9f956af6b80634711ec78541fff2623b2fcbad"
CREDIT_SHA = "9c852cb1ffa2c24cf87ca31127ac9d1f69ce9a9eb1e27d386720f828ebbb0f57"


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


def verify_credit(task, group, mode, counts):
    """Independently reconstruct the group baseline, token lengths and turn credits."""
    binary = mode == "binary"
    rewards = [float(r["passed"]) if binary else r["reward"] for r in group]
    failed = not any(r["passed"] for r in group)
    flat = len(set(rewards)) == 1
    if mode in ("skip_failed", "cap_last"):
        counts["all_failed_groups"] += failed
        counts["flat_failed_groups"] += flat and failed
    if flat or (failed and mode == "skip_failed"):
        check(all("advantages" not in r and "signals" not in r for r in group), "Skipped group used")
        if not flat:
            counts["skipped_nonflat"] += 1
            counts["skipped_tokens"] += sum(r["tokens"] for r in group)
        return
    mean = sum(rewards) / len(rewards)
    std = math.sqrt(sum((v-mean)**2 for v in rewards) / len(rewards))
    for row, reward in zip(group, rewards):
        adv = (reward-mean) / (std + 1e-4)
        lengths = list(map(len, row["sampled_logp"]))
        check(lengths == row["turn_lengths"] and min(lengths) > 0, "Changed turn length")
        actual = row["advantages"]
        check(len(actual) == len(lengths), "Missing turn credit")
        if binary:
            check("signals" not in row, "Binary reward used step labels")
            signals = [0] * len(lengths)
        else:
            signals = rl.local_signals(task, row["outputs"], row["status"], row["passed"])
            check(signals == row["signals"], "Step signals differ from replay")
        center = sum(v*n for v, n in zip(signals, lengths)) / sum(lengths)
        conserved = sum(v*n for v, n in zip(actual, lengths)) / sum(lengths)
        expected = [adv + rl.CREDIT_SCALE*(s-center) for s in signals]
        if mode == "cap_last" and failed and signals[-1] == -1 and expected[-1] > 0:
            counts["capped_turns"] += 1
            counts["capped_tokens"] += lengths[-1]
            counts["removed_advantage_mass"] += expected[-1]*lengths[-1]/sum(lengths)
            expected[-1] = 0.
            check(actual[-1] == 0., "Bad terminal credit not removed")
        target = sum(v*n for v, n in zip(expected, lengths)) / sum(lengths)
        check(abs(conserved-target) < 1e-5, "Trajectory advantage changed")
        for i, (value, signal) in enumerate(zip(actual, signals)):
            check(abs(value-expected[i]) < 1e-5, "Wrong turn credit")
            counts["active_turns"] += 1
            if not binary:
                counts[{1: "positive", -1: "negative", 0: "neutral"}[signal]] += 1
                counts["sign_changes"] += value * adv < 0
                counts["negative_signal_positive_advantage"] += signal == -1 and value > 0
                if not row["passed"] and signal == 1:
                    counts["progress_in_failures"] += 1
                    counts["progress_rescued"] += adv <= 0 < value
                    counts["positive_progress_after"] += value > 0
                if signal == -1 and i == len(actual)-1:
                    counts["penalized_last_turns"] += 1
                    counts["negative_last_advantages"] += value < 0
                    counts["positive_last_before"] += adv > 0
                    counts["positive_last_after"] += value > 0
                    counts["positive_last_failed_group"] += value > 0 and not any(r["passed"] for r in group)
                    counts["positive_last_tokens"] += lengths[i] if value > 0 else 0


def train_stats(folder, train, mode="trajectory"):
    batches, flat, binary_flat, any_success, active_tokens = [], 0, 0, 0, 0
    all_rows, credits = [], Counter()
    for i in range(rl.STEPS):
        b = load(folder / f"batch_{i:02}.json")
        info = b["stats"]
        check(info["step"] == i+1, "Step sequence")
        rows = b["records"]
        check(len(rows) == rl.GROUP*4, "Batch size")
        check(info["successes"] == sum(r["passed"] for r in rows), "Sample success count")
        batches.append(info)
        prior = credits.copy()
        used_tokens = used_rows = 0
        for k, task in enumerate(train[4*i:4*i+4]):
            group = [replay(task, r) for r in rows[k*rl.GROUP:(k+1)*rl.GROUP]]
            check(all("sampled_logp" in r for r in group), "Missing training logp")
            if mode != "trajectory":
                verify_credit(task, group, mode, credits)
            flat_group = len({r["passed" if mode == "binary" else "reward"] for r in group}) == 1
            flat += flat_group
            binary_flat += len({r["passed"] for r in group}) == 1
            any_success += any(r["passed"] for r in group)
            if not flat_group and (mode != "skip_failed" or any(r["passed"] for r in group)):
                used_rows += len(group)
                used_tokens += sum(r["tokens"] for r in group)
            all_rows.extend(group)
        active_tokens += used_tokens
        check(info["active"] == used_rows and info.get("action_tokens", 0) == used_tokens,
              "Batch normalization or action mask mismatch")
        if mode in ("skip_failed", "cap_last"):
            for field in ("skipped_nonflat", "capped_turns", "capped_tokens"):
                check(info[field] == credits[field]-prior[field], "Mismatch " + field)
    for key, value in (("flat", flat), ("binary_flat", binary_flat), ("pass_at_group", any_success),
                       ("action_tokens", active_tokens)):
        check(sum(r.get(key, 0) for r in batches) == value, "Mismatch " + key)
    check(active_tokens > 0, "No learning signal")
    weighted = {k: sum(r.get(k, 0) * r.get("action_tokens", 0) for r in batches) / active_tokens
                for k in ("kl", "clip_fraction", "abs_logp_gap")}
    if mode != "trajectory":
        weighted["credit"] = dict(credits)
    return dict(groups=len(train), flat=flat, binary_flat=binary_flat, pass_at_group=any_success,
                updates=sum(r["active"] > 0 for r in batches), action_tokens=active_tokens,
                grad_clipped=sum(r.get("grad_norm", 0) > 1 for r in batches),
                seconds=batches[-1]["seconds"], **weighted, sample=stats(all_rows))


def evaluation_rows(directory, test, old):
    raw, previous = load(directory / "test.json"), load(directory / "old.json")
    check(len(raw) == len(test) and len(previous) == len(old), "Incomplete evaluation")
    records = [replay(t, r) for t, r in zip(test, raw)]
    for t, r in zip(old, previous):
        check(r["id"] == t["id"], "Old panel order")
        # Stop flags were not persisted. Flag any parser disagreement.
        check(bool(validate_old(t, r["output"])) == r["passed"], "Old answer mismatch")
    return records, previous


def audit(root, mode="trajectory", baseline_folder=None):
    check(mode in rl.REWARDS, "Unknown training mode")
    if baseline_folder is None:
        baseline_folder = root / "42/baseline"
    train, test = rl.panels()
    old = rl.read(rl.OLD)
    report = {"configuration": {}, "training": {}, "evaluation": {}}
    baseline, first = {}, {}
    report["replication"] = {}
    for seed in (42, 43):
        folder = root / str(seed)
        meta = load(folder / "meta.json")
        check(meta["seed"] == seed and meta["start_sha"] == rl.START, "Wrong seed or initial adapter")
        check(meta.get("mode", "trajectory") == mode, "Wrong reward mode")
        legacy = mode == "trajectory" and "mode" not in meta and meta["script_sha"] == TRAJECTORY_SHA
        legacy |= mode in ("step", "binary", "trajectory") and meta["script_sha"] == CREDIT_SHA
        check(legacy or meta["script_sha"] == rl.sha(rl.__file__), "Training code differs")
        check(meta.get("credit_scale", 0) == (rl.CREDIT_SCALE if mode in ("step", "skip_failed", "cap_last") else 0), "Credit scale")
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
        report["training"][str(seed)] = dict(**train_stats(folder, train, mode), gpu=meta["gpu"],
                                             peak_allocated=meta["peak_allocated"], adapter_sha=meta["candidate_sha"])
        for label, directory in ([("v4", baseline_folder)] if seed == 42 else []) + [(str(seed), folder)]:
            records, previous = evaluation_rows(directory, test, old)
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
