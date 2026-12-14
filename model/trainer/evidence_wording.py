"""Post-hoc, within-item wording swap on the held-out transfer panel. No optimization."""
import argparse
from collections import Counter
from pathlib import Path

from model.trainer import agentic_grpo as rl, evidence_panel as panel
from model.trainer.evidence_train import evaluate
from model.trainer.evidence_audit import check, load, paired_groups, verify_fixed


def swapped(tasks):
    templates = panel.PROMPTS["transfer"]
    pairs = []
    for t in tasks:
        check(t["split"] == "transfer", "Only the transfer split is eligible")
        prompts = [s.format(**t) for s in templates]
        check(len(prompts) == 2 and t["question"] in prompts, "Unknown wording")
        pairs.append(dict(t, question=prompts[1-prompts.index(t["question"])]))
    return pairs


def experiment(folder):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from peft import PeftModel
    from model.serving.token_rows import materialized_token_rows
    meta = load(folder/"meta.json")
    adapter = folder/"adapter"
    check(meta["arm"] == "kd" and rl.sha(adapter/"adapter_model.safetensors") == meta["candidate"],
          "Unrecognized model")
    out = folder/"wording.json"
    check(not out.exists(), "Refusing to overwrite")
    tok = AutoTokenizer.from_pretrained(rl.BASE, local_files_only=True)
    base = AutoModelForCausalLM.from_pretrained(rl.BASE, local_files_only=True, dtype=torch.bfloat16,
                                               attn_implementation="sdpa").to("cuda")
    model = PeftModel.from_pretrained(base, adapter).eval()
    original = panel.panel("transfer")
    changed = swapped(original)
    # Both versions run interleaved in equal-length batches with the reloaded adapter.
    joint = [t for pair in zip(original, changed) for t in pair]
    with materialized_token_rows(model, "default"):
        results = evaluate(model, tok, joint)
    rl.write(out, dict(weights=meta["candidate"], code=rl.sha(__file__), inputs=panel.digest(joint), rows=results))
    print("DONE", flush=True)


def report(folder):
    data = load(folder/"wording.json")
    check(data["weights"] == rl.sha(folder/"adapter/adapter_model.safetensors")
          and data["code"] == rl.sha(__file__), "Different model or implementation")
    original = panel.panel("transfer")
    changed = swapped(original)
    check(data["inputs"] == panel.digest([t for pair in zip(original, changed) for t in pair]), "Input mismatch")
    a = verify_fixed(original, data["rows"][::2])
    b = verify_fixed(changed, data["rows"][1::2])
    first = verify_fixed(original, load(folder/"fixed.json")[-len(original):])
    valid = [(x, y) for x, y in zip(a, b) if "invalid" not in (x["label"], y["label"])]
    templates = panel.PROMPTS["transfer"]
    choices = [Counter() for _ in templates]
    for group, rows in ((original, a), (changed, b)):
        for t, r in zip(group, rows):
            j = [s.format(**t) for s in templates].index(t["question"])
            choices[j][r["label"]] += 1
    return dict(weights=data["weights"], code=data["code"], original=panel.metrics(a), alternate=panel.metrics(b),
                original_reproduced=sum(r["output"] == s["output"] for r, s in zip(first, a)),
                valid_pairs=len(valid), flips=sum(x["label"] != y["label"] for x, y in valid),
                decisions_by_template=list(map(dict, choices)), paired=paired_groups(a, b))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--audit", action="store_true")
    args = p.parse_args()
    if args.audit:
        print(report(args.folder))
    else:
        experiment(args.folder)
