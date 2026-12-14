"""Audit four evidence arms offline. Publish counts, paired contrasts and hashes only."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import random

from model.trainer import agentic_grpo as rl, evidence_panel as panel, evidence_train as train
from model.trainer.audit_agentic_grpo import (
    check, load, evaluation_rows, differences, paired, replay, stats,
)


def verify_fixed(tasks, rows):
    check(len(tasks) == len(rows), "Incomplete fixed panel")
    for t, r in zip(tasks, rows):
        check(type(r["stopped"]) is bool and 0 < r["tokens"] <= rl.LIMIT, "Bad generation length")
        fresh = panel.score(t, r["output"], r["stopped"])
        check(all(r[k] == v for k, v in fresh.items()), "Score or task changed")
    return rows


def diagnose(rows):
    """Separate readable status choices from top-level envelope and evidence errors."""
    counts = Counter()
    for r in rows:
        try:
            raw = json.loads(r["output"]) if r["stopped"] else None
        except (ValueError, RecursionError):
            raw = None
        status = raw.get("status") if isinstance(raw, dict) else None
        if status in panel.STATUS:
            counts["readable_status"] += 1
            counts["raw_status_ok"] += status == r["gold"]
            counts["raw_false_answer"] += r["gold"] != panel.STATUS[0] and status == panel.STATUS[0]
            counts["raw_false_refusal"] += r["gold"] == panel.STATUS[0] and status == panel.STATUS[1]
        if isinstance(raw, dict) and set(raw).intersection({"segments", "next_offset", "total_segments", "hits"}):
            counts["extra_tool_fields"] += 1
        if r["label"] == "invalid":
            reason = ("truncated" if not r["stopped"] else "continued_tool" if "<tool_call>" in r["output"]
                      else "bad_envelope" if isinstance(raw, dict) else "not_json_object")
        elif not r["status_ok"]:
            reason = "wrong_status"
        elif not r["answer_ok"]:
            reason = "wrong_text"
        elif not r["refs_ok"]:
            reason = "wrong_refs"
        else:
            reason = "passed"
        counts[reason] += 1
    return dict(counts)


def autonomous(task, row):
    """Require real observations of both one-line documents, even for abstention."""
    replay(panel.free_task(task), row)
    seen = {v["doc_id"] for c in row["trace"] for field in ("segments", "hits")
            for v in c["result"].get(field, [])}
    full = seen == {d["doc_id"] for d in task["documents"]}
    answer = row["outputs"][-1] if row["outputs"] else ""
    scored = panel.score(task, answer, row["status"] == "final")
    return dict(scored, passed=full and scored["passed"] and row["passed"],
                complete=full, calls=row["calls"], repeats=row["repeats"], tokens=row["tokens"])


def paired_groups(a, b):
    """Resample complete question bundles, not the individual variants."""
    result = paired(a, b)
    groups = {}
    for x, y in zip(a, b):
        check(x["group"] == y["group"] and x["variant"] == y["variant"], "Unmatched variant")
        group = groups.setdefault(x["group"], {})
        check(x["variant"] not in group, "Duplicate variant")
        group[x["variant"]] = int(y["passed"])-int(x["passed"])
    check(groups and all(set(g) == set(panel.VARIANTS) for g in groups.values()), "Incomplete bundles")
    diffs = [sum(g.values()) for g in groups.values()]
    rng = random.Random(20261214)
    samples = sorted(sum(rng.choices(diffs, k=len(diffs))) for _ in range(5000))
    return dict(**result, groups=len(groups), improved=sum(d > 0 for d in diffs),
                regressed=sum(d < 0 for d in diffs), tied=diffs.count(0),
                delta_pp=round(100*sum(diffs)/len(a), 2),
                bootstrap95_pp=[round(100*samples[i]/len(a), 2) for i in (125, 4874)])


def verify_training(folder, meta, arm):
    rows = load(folder/"updates.json")
    check(meta["candidate"] == rl.sha(folder/"adapter/adapter_model.safetensors"), "Adapter mismatch")
    check(len(rows) == panel.SIZES["train"], "Wrong update count")
    for i, row in enumerate(rows, 1):
        check(all(math.isfinite(v) for v in row.values()), "Nonfinite loss")
        check(row["step"] == i and row["vocab"] == 151936 and row["new_tokens"] > 0, "Bad update")
        check((row["replay_tokens"] > 0) == (arm != "sft"), "Replay mask")
        check(row["kl"] >= -1e-5 and (arm == "kd" or row["kl"] == 0), "Unexpected KL")
    check(arm != "kd" or any(r["kl"] > 0 for r in rows), "No KD signal")
    return dict(steps=len(rows), adapter=meta["candidate"], inputs=meta["inputs"],
                seconds=meta["train_seconds"], peak_bytes=meta["peak_bytes"],
                new_tokens=sum(r["new_tokens"] for r in rows), replay_tokens=sum(r["replay_tokens"] for r in rows),
                grad_clipped=sum(r["norm"] > 1 for r in rows), vocab=rows[0]["vocab"],
                mean_step_kl=sum(r["kl"] for r in rows)/len(rows))


def audit(root, baseline):
    new = panel.panel("train")
    test = panel.panel("test") + panel.panel("transfer")
    free = [t for t in test if t["split"] == "transfer"][:60]
    tools, old = rl.panels()[1], rl.read(rl.OLD)
    common = dict(seed=train.SEED, start=rl.START, lr=train.LR, train=panel.digest(new), test=panel.digest(test),
                  trainer=rl.sha(train.__file__), panel=rl.sha(panel.__file__), rl=rl.sha(rl.__file__),
                  old=rl.sha(rl.OLD), tools=panel.digest(tools))
    report = dict(config=common, arms={}, contrasts={})
    raw = {}
    for arm in train.ARMS:
        folder = root/arm
        meta = load(folder/"meta.json")
        check(meta["arm"] == arm and all(meta[k] == v for k, v in common.items()), "Run provenance mismatch")
        fixed = verify_fixed(test, load(folder/"fixed.json"))
        trials = load(folder/"free.json")
        check(len(trials) == len(free), "Missing free episodes")
        live = [autonomous(t, r) for t, r in zip(free, trials)]
        legacy, previous = evaluation_rows(baseline if arm == "v4" else folder, tools, old)
        raw[arm] = dict(fixed=fixed, free=live, tools=legacy, old=previous)
        result = dict(gpu=meta["gpu"], fixed=panel.metrics(fixed), fixed_diagnostics=diagnose(fixed),
                      test=panel.metrics([r for r in fixed if r["split"] == "test"]),
                      transfer=panel.metrics([r for r in fixed if r["split"] == "transfer"]),
                      free=dict(**panel.metrics(live), **{k: sum(x[k] for x in live)
                                                         for k in ("complete", "calls", "repeats", "tokens")}),
                      tools=stats(legacy), old=dict(total=len(previous), passed=sum(r["passed"] for r in previous)))
        subset = [r for r in fixed if r["split"] == "transfer"][:len(free)]
        result["free_minus_fixed"] = paired_groups(subset, live)
        result["free_fixed_subset"] = panel.metrics(subset)
        if arm != "v4":
            result["training"] = verify_training(folder, meta, arm)
        report["arms"][arm] = result

    info = [report["arms"][k]["training"] for k in train.ARMS[1:]]
    check(len({x["inputs"]["new"] for x in info}) == len({x["new_tokens"] for x in info}) == 1,
          "Different new batches")
    check(info[1]["inputs"] == info[2]["inputs"] and info[1]["replay_tokens"] == info[2]["replay_tokens"],
          "Different retention batches")
    for a, b in (("v4", "sft"), ("v4", "replay"), ("v4", "kd"), ("sft", "replay"), ("replay", "kd")):
        report["contrasts"][b+"_minus_"+a] = {
            k: fn(raw[a][k], raw[b][k]) for k, fn in (("fixed", paired_groups), ("free", paired_groups),
                                                     ("tools", differences), ("old", paired))}
        for split in ("test", "transfer"):
            left, right = ([r for r in raw[k]["fixed"] if r["split"] == split] for k in (a, b))
            report["contrasts"][b+"_minus_"+a][split] = paired_groups(left, right)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for field in ("root", "baseline", "output"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    if args.output.suffix != ".json":
        parser.error("Expected a JSON output file")
    result = audit(args.root, args.baseline)
    if (args.root/"kd/wording.json").is_file():
        from model.trainer.evidence_wording import report
        folder = args.root/"kd"
        wording = report(folder)
        orig = load(folder/"fixed.json")[-wording["original"]["total"]:]
        again = load(folder/"wording.json")["rows"][::2]
        valid = [(x, y) for x, y in zip(orig, again) if "invalid" not in (x["label"], y["label"])]
        wording["repeat_control"] = dict(valid_pairs=len(valid),
                                         flips=sum(x["label"] != y["label"] for x, y in valid),
                                         paired=paired(orig, again))
        result["posthoc_wording_kd"] = wording
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n",
                           encoding="utf8", newline="\n")
