"""Compare final-answer SFT, replay and frozen V4 forward KL with paired inputs."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import random
import time

from model.trainer import agentic_grpo as rl, evidence_panel as panel

ARMS = ("v4", "sft", "replay", "kd")
REPLAY = {
    "old": "3ab759dfd9ae41b39ce65c2dfb0e30d3f84bb28576c9615564fddcc671a34e2e",
    "tool": "e432ad485e787a87c6895808f7feca106193262601e14de39ad0d6690e663d94",
}
LR = 2e-6
SEED = 42


def replay_rows(kind, seed):
    path = Path("runs/tool_distill_v4/data")/(kind+"_replay.jsonl")
    if rl.sha(path) != REPLAY[kind]:
        raise ValueError("Changed replay panel")
    rows = rl.read(path)
    random.Random(str(seed)+kind).shuffle(rows)
    return rows


def prepare(tok, tasks, arm, seed):
    from model.dataset.dataset import QwenSFTEncoder
    encoder = QwenSFTEncoder(tok, 20000)

    def encode(row):
        data = encoder(row)
        ids, labels = data["input_ids"], data["labels"]
        valid = [i for i, t in enumerate(labels) if t != -100]
        if not valid or valid[0] < 1 or any(labels[i] != ids[i] for i in valid):
            raise ValueError("Unaligned target")
        if row.get("supervise_last_assistant"):
            tools = json.loads(row["tools"]) if isinstance(row["tools"], str) else row["tools"]
            messages = [dict(m) for m in row["messages"][:-1]]
            for msg in messages:
                if isinstance(msg.get("tool_calls"), str):
                    msg["tool_calls"] = json.loads(msg["tool_calls"])
            prefix = tok.apply_chat_template(messages, tools=tools,
                                             tokenize=True, enable_thinking=False, add_generation_prompt=True)
            if ids[:valid[0]] != prefix or valid != list(range(valid[0], valid[-1]+1)):
                raise ValueError("Changed inference prefix or label span")
        return ids, labels

    new = [panel.sft_row(t) for t in tasks]
    random.Random(seed).shuffle(new)
    if len(new) % 5:
        raise ValueError("Incomplete new-data batch")
    batches = [[encode(r) for r in new[i:i+5]] for i in range(0, len(new), 5)]
    if max(len(x) for b in batches for x, _ in b) > 2048:
        raise ValueError("New prompt too long")
    hashes = dict(new=panel.digest(batches))
    if arm in ("replay", "kd"):
        for kind in REPLAY:
            selected = []
            for row in replay_rows(kind, seed):
                item = encode(row)
                if len(item[0]) <= 1536:
                    selected.append(item)
                if len(selected) == 2*len(batches):
                    break
            if len(selected) != 2*len(batches):
                raise ValueError("Insufficient replay")
            hashes[kind] = panel.digest(selected)
            for i, b in enumerate(batches):
                b.extend(selected[2*i:2*i+2])
    return batches, hashes


def project(model, inputs, mask, targets):
    hidden = model.get_base_model().model(input_ids=inputs, attention_mask=mask, use_cache=False).last_hidden_state
    return model.get_output_embeddings()(hidden[:, :-1][targets])


def optimize(model, ref, batches, pad):
    import torch
    from torch.nn.utils.rnn import pad_sequence
    from model.trainer.retention_kl import token_kl_sum
    params = [p for p in model.parameters() if p.requires_grad]
    if sum(p.numel() for p in params) != 6422528 or (ref and any(p.requires_grad for p in ref.parameters())):
        raise ValueError("Incorrect trainable parameters")
    opt = torch.optim.AdamW(params, lr=LR)
    updates = []
    for i, batch in enumerate(batches, 1):
        opt.zero_grad(set_to_none=True)
        info = dict(step=i, kl=0., replay_tokens=0)
        for label, items in (("new", batch[:5]), ("replay", batch[5:])):
            if not items:
                continue
            x, y = [pad_sequence([torch.tensor(item[j]) for item in items], batch_first=True,
                                 padding_value=fill).cuda() for j, fill in enumerate((pad, -100))]
            lengths = torch.tensor([len(r[0]) for r in items], device="cuda")
            mask = (torch.arange(x.shape[1], device="cuda")[None, :] < lengths[:, None]).long()
            targets = y[:, 1:] != -100
            logits = project(model, x, mask, targets)
            ce = torch.nn.functional.cross_entropy(logits.float(), y[:, 1:][targets])
            info[label+"_tokens"] = logits.size(0)
            info[label+"_ce"] = ce.item()
            info["vocab"] = logits.size(-1)
            loss = ce
            if label == "replay" and ref is not None:
                with torch.no_grad():
                    old = project(ref, x, mask, targets)
                kl = token_kl_sum(logits, old) / logits.size(0)
                info["kl"] = kl.item()
                loss = ce + kl
                del old
            (loss * (1. if len(batch) == 5 else .5)).backward()
            del logits, loss, ce
        info["norm"] = float(torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True))
        opt.step()
        updates.append(info)
        if i == 1 or i % 20 == 0:
            print("step", info, flush=True)
    return updates


def evaluate(model, tok, tasks):
    rows = []
    for i in range(0, len(tasks), 32):
        batch = tasks[i:i+32]
        prompts = [tok.apply_chat_template(panel.context(t)[0], tools=panel.TOOLS, tokenize=True,
                                            add_generation_prompt=True, enable_thinking=False) for t in batch]
        for t, (ids, _, text, stopped) in zip(batch, rl.decode(model, tok, prompts, False)):
            rows.append(dict(**panel.score(t, text, stopped), output=text, stopped=stopped, tokens=len(ids)))
        print("evidence", len(rows), sum(r["passed"] for r in rows), flush=True)
    return rows


def run(out, arm, seed):
    import torch
    from model.serving.token_rows import materialized_token_rows
    from transformers import AutoTokenizer
    if rl.sha(rl.V4/"adapter_model.safetensors") != rl.START:
        raise ValueError("V4 adapter changed")
    out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(seed)
    train = panel.panel("train")
    test = panel.panel("test") + panel.panel("transfer")
    tok = AutoTokenizer.from_pretrained(rl.BASE, local_files_only=True)
    meta = dict(arm=arm, seed=seed, start=rl.START, lr=LR, train=panel.digest(train), test=panel.digest(test),
                trainer=rl.sha(__file__), panel=rl.sha(panel.__file__), rl=rl.sha(rl.__file__),
                old=rl.sha(rl.OLD), tools=panel.digest(rl.panels()[1]), gpu=torch.cuda.get_device_name())
    batches = []
    if arm != "v4":
        batches, meta["inputs"] = prepare(tok, train, arm, seed)
    rl.write(out/"meta.json", meta)
    model = rl.load(arm != "v4")
    ref = rl.load(False) if arm == "kd" else None
    with ExitStack() as stack:
        stack.enter_context(materialized_token_rows(model, "default"))
        if ref is not None:
            stack.enter_context(materialized_token_rows(ref, "default"))
        if batches:
            start = time.monotonic()
            history = optimize(model, ref, batches, tok.pad_token_id)
            meta["train_seconds"] = round(time.monotonic()-start, 1)
            rl.write(out/"updates.json", history)
    if batches:
        model.save_pretrained(out/"adapter", save_embedding_layers=False)
        meta["candidate"] = rl.sha(out/"adapter/adapter_model.safetensors")
    with materialized_token_rows(model, "default"):
        rl.write(out/"fixed.json", evaluate(model, tok, test))
        free = [panel.free_task(t) for t in test if t["split"] == "transfer"][:60]
        rows = []
        for i in range(0, len(free), 20):
            for ep in rl.collect(model, tok, free[i:i+20], False):
                rows.append(dict(**ep.record(), trace=ep.env.calls, outputs=[s[3] for s in ep.steps]))
            print("free", len(rows), sum(r["passed"] for r in rows), flush=True)
        rl.write(out/"free.json", rows)
        if arm != "v4":
            rl.evaluate(model, tok, rl.panels()[1], out)
    meta["peak_bytes"] = torch.cuda.max_memory_allocated()
    rl.write(out/"meta.json", meta)
    print("DONE", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("arm", choices=ARMS)
    parser.add_argument("--seed", type=int, default=SEED)
    a = parser.parse_args()
    run(a.out, a.arm, a.seed)
