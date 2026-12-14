"""Replay failed-group interventions, including a separately budgeted teacher arm."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

from model.trainer import agentic_grpo as rl, failure_sft, failure_teacher
from model.trainer.audit_agentic_grpo import (
    audit, check, differences, evaluation_rows, load, paired, replicated_changes, stats,
)
from model.trainer.compare_agentic_credit import SEEDS, cost_on_intersection, initial_sampling, screen


def verify_updates(rows, updates):
    expected = Counter(r["source_episode_id"] for r in rows)
    check(list(expected) == [r["id"] for r in updates], "Changed teacher update order")
    for u in updates:
        check(u["decisions"] == expected[u["id"]] and u["tokens"] >= u["decisions"] > 0,
              "Wrong number of supervised actions")
        check(all(math.isfinite(u[k]) and u[k] >= 0 for k in ("ce", "grad_norm")), "Invalid SFT loss or norm")


def audit_teacher(root, seed):
    src = load(root/"cap_last"/seed/"meta.json")
    folder = root/"teacher"/seed
    data = root/"corrections"/seed
    meta = load(folder/"meta.json")
    check(meta["seed"] == int(seed) and meta["source_sha"] == src["candidate_sha"]
          and meta["trainer_sha"] == src["script_sha"] and meta["script_sha"] == rl.sha(failure_sft.__file__)
          and meta["candidate_sha"] == rl.sha(folder/"adapter/adapter_model.safetensors")
          and all(meta[k] == src[k] for k in ("lr", "test_sha", "old_sha", "trainable")),
          "Teacher run provenance mismatch")
    summary, packet = failure_teacher.reconstruct(root, int(seed))
    check(summary == load(data/"summary.json") and packet == load(data/"packet.json")
          and packet["rows"] == load(data/"supervision.json")
          and meta["supervision_sha"] == rl.sha(data/"packet.json"), "Changed correction data")
    updates = load(folder/"updates.json")
    verify_updates(packet["rows"], updates)
    check(len(updates) == summary["accepted"], "Missing SFT updates")
    return dict(**summary, updates=len(updates), action_tokens=sum(u["tokens"] for u in updates),
                grad_clipped=sum(u["grad_norm"] > 1 for u in updates),
                **{k: meta[k] for k in ("candidate_sha", "script_sha", "supervision_sha", "gpu", "seconds", "lr")})


def change_stage(base, rows):
    """Separate changed tool traces from different answers on the very same observations."""
    paired(base, rows)
    counts = Counter()
    for a, b in zip(base, rows):
        if a["passed"] != b["passed"]:
            event = "lost" if a["passed"] else "gained"
            stage = "same_trace" if a["trace"] == b["trace"] else "changed_trace"
            counts[event+"_"+stage] += 1
    return dict(counts)


def same_trace_losses(base, rows):
    paired(base, rows)
    losses = [b for a, b in zip(base, rows) if a["passed"] and not b["passed"] and a["trace"] == b["trace"]]
    return dict(total=len(losses), families=dict(Counter(r["family"] for r in losses)),
                errors=dict(Counter(e for r in losses for e in r["errors"])))


def compare(pinned, step, root):
    paths = {"step": step, "cap_last": root/"cap_last", "skip_failed": root/"skip_failed"}
    bundles = {key: audit(folder, key, pinned) for key, folder in paths.items()}
    config = dict(bundles["step"]["configuration"])
    step_sha = config.pop("script_sha")
    baseline = bundles["step"]["evaluation"]["v4"]
    for b in bundles.values():
        check(b["evaluation"]["v4"] == baseline and all(b["configuration"][k] == v for k, v in config.items()),
              "Unmatched panel, baseline or optimization settings")
    arms = {k: dict(replication=b["replication"]) for k, b in bundles.items()}
    arms["teacher"] = {}
    report = dict(config=dict(**config, step_sha=step_sha, trainer_sha=rl.sha(rl.__file__),
                              step_scale=rl.CREDIT_SCALE),
                  baseline=baseline, arms=arms, common_cost={}, contrasts={})
    _, test = rl.panels()
    old = rl.read(rl.OLD)
    v4, v4_old = evaluation_rows(pinned, test, old)
    teacher_runs = []
    attempted, accepted = set(), set()
    for seed in SEEDS:
        trials, previous = {"v4": v4}, {"v4": v4_old}
        first = load(step/seed/"batch_00.json")["records"]
        for mode, folder in paths.items():
            b = bundles[mode]
            training = dict(b["training"][seed])
            sample = training.pop("sample")
            row = dict(**b["evaluation"][seed], training=training, sample=sample)
            if mode != "step":
                row["first_batch_vs_step"] = initial_sampling(first, load(folder/seed/"batch_00.json")["records"])
            arms[mode][seed] = row
            trials[mode], previous[mode] = evaluation_rows(folder/seed, test, old)

        sft = audit_teacher(root, seed)
        check(sft["planned"] == arms["cap_last"][seed]["training"]["credit"]["all_failed_groups"],
              "Missing correction attempts")
        attempted.update(r["id"] for r in load(root/"corrections"/seed/"requests.json"))
        accepted.update(r["id"] for r in load(root/"teacher"/seed/"updates.json"))
        records, prev = evaluation_rows(root/"teacher"/seed, test, old)
        teacher_runs.append((records, prev))
        trials["teacher"], previous["teacher"] = records, prev
        arms["teacher"][seed] = dict(
            training=sft, tools=dict(**stats(records), versus_v4=differences(v4, records)),
            old=dict(total=len(old), passed=sum(r["passed"] for r in prev), versus_v4=paired(v4_old, prev)))
        report["common_cost"][seed] = cost_on_intersection(trials)
        for a, b in (("step", "cap_last"), ("step", "skip_failed"), ("cap_last", "teacher"), ("step", "teacher")):
            delta = differences(trials[a], trials[b])
            delta["old"] = paired(previous[a], previous[b])
            delta["stage"] = change_stage(trials[a], trials[b])
            delta["same_trace_losses"] = same_trace_losses(trials[a], trials[b])
            report["contrasts"].setdefault(b+"_minus_"+a, {})[seed] = delta
    report["distinct_teacher_tasks"] = dict(attempted=len(attempted), accepted=len(accepted))
    arms["teacher"]["replication"] = {
        key: replicated_changes(base, teacher_runs[0][i], teacher_runs[1][i])
        for i, (key, base) in enumerate((("tools", v4), ("old", v4_old)))}
    for arm in arms.values():
        for s in SEEDS:
            arm[s]["screen_failures"] = screen(baseline, arm[s])
        arm["eligible_for_fresh_validation"] = all(not arm[s]["screen_failures"] for s in SEEDS)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("baseline", "step", "experiment", "output"):
        p.add_argument(arg, type=Path)
    args = p.parse_args()
    if args.output.suffix != ".json":
        p.error("Output must be a JSON file")
    result = compare(args.baseline, args.step, args.experiment)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)+"\n",
                           encoding="utf8", newline="\n")
