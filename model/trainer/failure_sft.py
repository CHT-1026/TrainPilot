"""One auxiliary SFT pass from the capped policy on verified teacher continuations."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import time

from model.trainer import agentic_grpo as rl


def prepare(rows, encoder, ids):
    groups = defaultdict(list)
    seen = set()
    for row in rows:
        task_id = row["source_episode_id"]
        if (task_id not in ids or row["group_id"] != ids[task_id] or row["id"] in seen
                or row["origin"] != "failed_group_correction" or not row["supervise_last_assistant"]):
            raise ValueError("Not a unique, verified training decision")
        seen.add(row["id"])
        data = encoder(row)
        tokens, labels = data["input_ids"], data["labels"]
        valid = [i for i, token in enumerate(labels) if token != -100]
        if not valid or valid[0] == 0 or len(tokens) > 4096 or valid != list(range(valid[0], valid[-1]+1)):
            raise ValueError("Invalid or truncated assistant target")
        if any(tokens[i] != labels[i] for i in valid):
            raise ValueError("Wrong token alignment")
        groups[task_id].append((tokens[:valid[0]], tokens[valid[0]:valid[-1]+1]))
    if not groups:
        raise ValueError("No accepted corrections")
    return groups


def train(root, seed, supervision):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from peft import PeftModel
    from model.serving.token_rows import materialized_token_rows
    from model.dataset.dataset import QwenSFTEncoder
    source = root/"cap_last"/str(seed)
    out = root/"teacher"/str(seed)
    meta = json.loads((source/"meta.json").read_text(encoding="utf8"))
    packet = json.loads(supervision.read_text(encoding="utf8"))
    if (meta["mode"] != "cap_last" or meta["seed"] != seed or packet["seed"] != seed
            or meta["candidate_sha"] != rl.sha(source/"adapter/adapter_model.safetensors")
            or meta["candidate_sha"] != packet["source_sha"] or meta["script_sha"] != rl.sha(rl.__file__)
            or meta["old_sha"] != rl.sha(rl.OLD)):
        raise ValueError("Incorrect source checkpoint or evaluation configuration")
    train_tasks, test = rl.panels()
    if json.loads((source/"test_tasks.json").read_text(encoding="utf8")) != test:
        raise ValueError("Changed test set")
    allowed = {}
    for step in range(rl.STEPS):
        rows = json.loads((source/f"batch_{step:02}.json").read_text(encoding="utf8"))["records"]
        for j, task in enumerate(train_tasks[4*step:4*step+4]):
            group = rows[j*rl.GROUP:(j+1)*rl.GROUP]
            if len(group) != rl.GROUP or any(r["id"] != task["id"] for r in group):
                raise ValueError("Changed training data")
            if not any(r["passed"] for r in group):
                allowed[task["id"]] = task["group_id"]
    tok = AutoTokenizer.from_pretrained(rl.BASE, local_files_only=True)
    groups = prepare(packet["rows"], QwenSFTEncoder(tok, 100000), allowed)
    out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(seed)
    lm = AutoModelForCausalLM.from_pretrained(rl.BASE, local_files_only=True, dtype=torch.bfloat16,
                                             attn_implementation="sdpa").to("cuda")
    student = PeftModel.from_pretrained(lm, source/"adapter", is_trainable=True).eval()
    for name, p in student.named_parameters():
        p.requires_grad_("lora_A." in name or "lora_B." in name)
    params = [p for p in student.parameters() if p.requires_grad]
    if sum(p.numel() for p in params) != meta["trainable"]:
        raise ValueError("Parameter count changed")
    opt = torch.optim.AdamW(params, lr=rl.LR)
    history = []
    start = time.monotonic()
    with materialized_token_rows(student, "default"):
        for task_id, actions in groups.items():
            count = sum(len(y) for _, y in actions)
            opt.zero_grad(set_to_none=True)
            ce = 0.
            for prompt, action in actions:
                inputs = rl.pack([(prompt, action)], tok.pad_token_id, "cuda")
                loss = -rl.selected_logps(student, *inputs).sum()/count
                loss.backward()
                ce += loss.item()
            norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
            opt.step()
            history.append(dict(id=task_id, tokens=count, decisions=len(actions), ce=ce, grad_norm=float(norm)))
            print("teacher SFT", seed, len(history), count, round(ce, 5), flush=True)
    seconds = time.monotonic()-start
    student.save_pretrained(out/"adapter", save_embedding_layers=False)
    rl.write(out/"updates.json", history)
    rl.write(out/"meta.json", dict(seed=seed, source_sha=meta["candidate_sha"], script_sha=rl.sha(__file__),
        trainer_sha=meta["script_sha"], supervision_sha=rl.sha(supervision), lr=rl.LR, seconds=seconds,
        candidate_sha=rl.sha(out/"adapter/adapter_model.safetensors"), test_sha=meta["test_sha"],
        old_sha=meta["old_sha"], trainable=meta["trainable"], gpu=torch.cuda.get_device_name()))
    with materialized_token_rows(student, "default"):
        rl.evaluate(student, tok, test, out)
    print("DONE", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--seed", type=int, choices=(42,43), required=True)
    p.add_argument("--supervision", type=Path, required=True)
    args = p.parse_args()
    train(args.root, args.seed, args.supervision)
