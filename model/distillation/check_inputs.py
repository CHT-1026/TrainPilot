"""Verify transferred weights, data provenance and complete training targets."""
import argparse
import json
from pathlib import Path

from model.distillation.output_data import digest, read_rows


def main():
    from transformers import AutoTokenizer
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path("runs/distill_fullsft_base"))
    parser.add_argument("--data", type=Path, default=Path("runs/distill_glm53_pilot/data"))
    args = parser.parse_args()
    manifest = json.loads((args.base / "export_manifest.json").read_text(encoding="utf-8"))
    assert manifest["source_sha256"] == "22d430efa4b9d5079d7a5cc7c095a25f3a7d5496c2c5ab077907543e6741cba0"
    for name, sha in manifest["weights"].items():
        assert digest(args.base/name) == sha, "Incomplete or changed base shard: "+name
    adapter = Path("runs/trainpilot_agent_lora_v6/adapter/adapter_model.safetensors")
    assert digest(adapter) == "4d89275137bee224b724f06b2ff9990ab784d19e3ded9e570499b9abfd6407b8"
    summary = json.loads((args.data / "teacher_summary.json").read_text(encoding="utf-8"))
    for name, sha in summary["outputs"].items(): assert digest(args.data/name) == sha
    assert summary["validator_source_sha256"] == digest(Path(__file__).with_name("output_data.py"))
    tokenizer = AutoTokenizer.from_pretrained(args.base, local_files_only=True)
    lengths = {}
    for split in ["train", "val"]:
        rows = read_rows(args.data/f"{split}.jsonl")
        counts = [len(tokenizer.apply_chat_template(r["messages"], tokenize=True,
                                                   add_generation_prompt=False, enable_thinking=False)) for r in rows]
        assert counts and max(counts) <= 2048, f"{split} contains truncated examples: {max(counts)}"
        lengths[split] = {"count": len(rows), "max_tokens": max(counts)}
    groups = [{r["group_id"] for r in read_rows(args.data/f"{s}.jsonl")} for s in ["train", "val"]]
    assert not groups[0] & groups[1]
    heldout = read_rows(args.data/"problems_test.jsonl") + read_rows(args.data/"regression_test.jsonl")
    training = read_rows(args.data/"train.jsonl")
    assert not groups[0] & {r["group_id"] for r in heldout}
    assert not ({r["messages"][0]["content"] for r in training} & {r["prompt"] for r in heldout})
    report = {"weights_and_data_verified": True, "fully_retained_targets": True, "lengths": lengths,
              "base_parameters": manifest["unique_parameters"], "source_checkpoint_sha256": manifest["source_sha256"]}
    (args.data.parent / "input_verification.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report), flush=True)


if __name__ == "__main__": main()
