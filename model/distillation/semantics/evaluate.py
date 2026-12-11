"""Batched greedy semantic validation. Decoding and all raw predictions are recorded."""
import argparse
import hashlib
import json
import time
from pathlib import Path

from .data import ROOT
from .metrics import aggregate, score
from agent.app.semantics.protocol import SEMANTIC_SYSTEM


def evaluate(adapter, source, output, *, batch_size=8, max_new=512):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from model.serving.token_rows import materialized_token_rows
    if output.exists():
        raise FileExistsError(output)
    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained("runs/distill_fullsft_base", local_files_only=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    lm = AutoModelForCausalLM.from_pretrained("runs/distill_fullsft_base", local_files_only=True,
            dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda")
    model = PeftModel.from_pretrained(lm, adapter).eval()
    cases = [json.loads(s) for s in source.read_text(encoding="utf-8").splitlines() if s]
    rows = []
    started = time.monotonic()
    eos = list({tokenizer.eos_token_id, model.config.eos_token_id, tokenizer.convert_tokens_to_ids("<|im_end|>")} - {None})
    for start in range(0, len(cases), batch_size):
        chunk = cases[start:start + batch_size]
        prompts = [tokenizer.apply_chat_template([
            {"role": "system", "content": SEMANTIC_SYSTEM},
            {"role": "user", "content": json.dumps(c["context"], ensure_ascii=False, separators=(",", ":"))}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False) for c in chunk]
        encoded = tokenizer(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to("cuda")
        assert encoded.input_ids.shape[1] + max_new <= 4096, "NO_SILENT_TRUNCATION"
        with torch.inference_mode(), materialized_token_rows(model, "default"):
            generated = model.generate(**encoded, do_sample=False, max_new_tokens=max_new, eos_token_id=eos,
                                       pad_token_id=tokenizer.pad_token_id, use_cache=True)
        for i, case in enumerate(chunk):
            ids = generated[i, encoded.input_ids.shape[1]:].tolist()
            stopped = any(v in eos for v in ids)
            end = next((j for j, v in enumerate(ids) if v in eos), len(ids))
            raw = tokenizer.decode(ids[:end], skip_special_tokens=True)
            try:
                prediction = json.loads(raw) if stopped else None
            except ValueError:
                prediction = None
            rows.append({"id": case["id"], "family": case["family"], **score(prediction, case["gold"]),
                         "prediction": prediction, "raw_output": raw, "truncated": not stopped,
                         "prompt_tokens": int(encoded.attention_mask[i].sum()), "completion_tokens": end + int(stopped)})
        if len(rows) % 80 == 0 or len(rows) == len(cases):
            print(json.dumps({"done": len(rows), "passed": sum(r["passed"] for r in rows), "seconds": round(time.monotonic() - started, 1)}), flush=True)
    report = {"summary": aggregate(rows), "adapter_sha256": hashlib.sha256((Path(adapter) / "adapter_model.safetensors").read_bytes()).hexdigest(),
              "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(), "protocol_sha256": hashlib.sha256(SEMANTIC_SYSTEM.encode()).hexdigest(),
              "decode": {"mode": "greedy", "batch_size": batch_size, "base_dtype": "bfloat16", "adapter_dtype": "float32", "max_new_tokens": max_new},
              "seconds": time.monotonic() - started, "records": rows}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "records"}, ensure_ascii=False), flush=True)
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--adapter", required=True)
    p.add_argument("--source", type=Path, default=ROOT / "data/val.jsonl")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--batch-size", type=int, default=8)
    a = p.parse_args()
    evaluate(a.adapter, a.source, a.output, batch_size=a.batch_size)


if __name__ == "__main__":
    main()
