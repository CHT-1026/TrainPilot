"""Controlled full-vocabulary KD for the semantic router. Run from the repo root."""
import argparse
from collections import defaultdict
from contextlib import ExitStack
from datetime import date, timedelta
import hashlib
import json
from pathlib import Path
import random
import time

from agent.app.semantics.protocol import SEMANTIC_SYSTEM
from model.distillation.semantics.data import decision, task
from model.distillation.semantics.metrics import score

BASE = Path("runs/distill_fullsft_base")
V2_DATA = Path("runs/semantic_v2_20261211/data")
SEED = 20261214
HASHES = {
    "v1": "8fc119ebd9f736d679b0a04355005be98b48d65120209880e6c08f40eb1aef52",
    "v2": "8ac617097b76869c764aa75c1f910ae4c5684973ca7e4df6034177d3c15ea089",
}
ADAPTERS = {k: Path(f"runs/frozen/student-semantic-{k}-20261211/adapter") for k in HASHES}
ARMS = ("ce", "self_kd", "routed_kd")
TEMP, WEIGHT, LR = 1.5, 1.0, 2e-5


def dump(x):
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"))


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    with path.open(encoding="utf8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write(path, rows):
    with path.open("x", encoding="utf8", newline="\n") as f:
        for row in rows:
            f.write(dump(row) + "\n")
    return digest(path)


def contrasts(test):
    """Six counterfactuals per scenario. Hold out wording, dates and reasons together."""
    reasons = (["核对租赁账单", "陪家人办理入学", "参加合唱排练", "预约上门验房"],
               ["领取维修配件", "陪孩子办理转学", "参加志愿培训", "办理宠物登记"])[test]
    for i in range(32 if test else 64):
        typ = ("年假", "事假", "调休", "年假")[(i + i // 4) % 4]
        d = date(2054 if test else 2049, 1, 5) + timedelta(days=i * 7)
        day = (d + timedelta(days=max(0, 7 - d.weekday()) if d.weekday() >= 5 else 0)).isoformat()
        reason = reasons[i % 4]
        info = f"{day}请一天{typ}，原因是{reason}"
        lookup, mine = task("lookup", topics=[[typ]]), task("mine")
        leave = task("leave", dict(leave_type=typ, start_date=day, end_date=day, reason=reason))
        cases = [
            ("lookup", [lookup], f"我考虑{info}。不用填单，只帮我查{typ}制度",
             f"暂时只想看{typ}的规定，别建草稿。背景是我打算{info}"),
            ("leave", [leave], f"{typ}规定不用查了，替我拟申请，{info}",
             f"不需要查{typ}的条款，我要你帮忙填单。{info}"),
            ("mine", [mine], f"我上次说过「{info}」。不用再办，查一下我的申请进度",
             f"看看我提交的单子到哪了就行，别新开申请。原话是「{info}」"),
            ("lookup_mine", [lookup, mine], f"查{typ}制度和我的申请进度。虽然打算{info}，但先别填单",
             f"别替我办{info}的手续。把{typ}规定和我已提交的申请列出来"),
            ("lookup_leave", [lookup, leave], f"查一下{typ}制度，再准备一份申请，{info}",
             f"帮我起草请假单，{info}。另外也想看{typ}政策"),
            ("all", [lookup, mine, leave], f"查{typ}制度和我的申请记录，再拟一份新申请，{info}",
             f"我要填请假单，{info}。顺带看看我交过的单子，再找找{typ}的规定"),
        ]
        group = f"contrast_{'test' if test else 'train'}_{i}"
        for name, tasks, train_msg, test_msg in cases:
            gold = decision(tasks=tasks)
            if not score(gold, gold)["passed"]:
                raise ValueError(name)
            yield dict(id=group + "_" + name, group_id=group, family=name, gold=gold,
                       context=dict(today="2026-12-14", message=test_msg if test else train_msg,
                                    history=[], active_task=None, last_question=""))


def as_sft(c):
    return dict(id=c["id"], group_id=c["group_id"], supervise_last_assistant=True, messages=[
        {"role": "system", "content": SEMANTIC_SYSTEM},
        {"role": "user", "content": dump(c["context"])},
        {"role": "assistant", "content": dump(c["gold"])}])


def prepare():
    rng = random.Random(SEED)
    new = list(map(as_sft, contrasts(False)))
    rng.shuffle(new)
    replay = read(V2_DATA / "sft_train.jsonl")
    panels = {"contrast": list(contrasts(True))}
    original = defaultdict(list)
    for row in read(Path("runs/semantic_v1_20261211/data/test.jsonl")):
        original[row["family"]].append(row)
    panels["original"] = [x for k in sorted(original) for x in rng.sample(original[k], 6)]
    panels["progressive"] = rng.sample(read(V2_DATA / "test_states.jsonl"), 128)
    tests = [c for rows in panels.values() for c in rows]
    groups = {c["group_id"] for c in tests}
    prompts = {dump(c["context"]) for c in tests}
    pools = []
    for prefix in ("sem1_", "progressive2_"):
        pool = [r for r in replay if r["id"].startswith(prefix) and r["group_id"] not in groups
                and dump(json.loads(r["messages"][1]["content"])) not in prompts]
        pools.append(rng.sample(pool, len(new) // 2))
    batches = [new[i:i+4] + pools[0][i//2:i//2+2] + pools[1][i//2:i//2+2]
               for i in range(0, len(new), 4)]
    for batch in batches:
        for row in batch:
            if (row["group_id"] in groups or dump(json.loads(row["messages"][1]["content"])) in prompts
                    or row["messages"][0]["content"] != SEMANTIC_SYSTEM or not row["supervise_last_assistant"]):
                raise ValueError("Unexpected prompt, supervision or split overlap")
    return batches, panels


def selected_logits(model, ids, mask, labels):
    # Causal shift BEFORE selection. Never allocate [batch, prompt_length, vocab].
    hidden = model.get_base_model().model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
    return model.get_output_embeddings()(hidden[:, :-1][labels[:, 1:] != -100])


def train(arm, batches, teachers, out, pad):
    import torch
    from torch.nn.utils.rnn import pad_sequence
    from model.serving.token_rows import materialized_token_rows
    from model.trainer.retention_kl import token_kl_sum

    torch.manual_seed(SEED)
    student = load("v2", True)
    for name, param in student.named_parameters():
        param.requires_grad_("lora_A." in name or "lora_B." in name)
    params = [p for p in student.parameters() if p.requires_grad]
    count = sum(p.numel() for p in params)
    if not count or any(p.dtype != torch.float32 for p in params):
        raise ValueError("Expected trainable FP32 LoRA matrices")
    optimizer = torch.optim.AdamW(params, lr=LR)
    start = time.monotonic()
    trace = []
    # eval() disables dropout for the paired comparison, gradients remain enabled.
    with materialized_token_rows(student, "default"):
        for step, batch in enumerate(batches, 1):
            def padded(key, fill):
                return pad_sequence([torch.tensor(x[key]) for x in batch], batch_first=True,
                                    padding_value=fill).to("cuda")
            ids, labels = padded("input_ids", pad), padded("labels", -100)
            mask = torch.arange(ids.size(1), device="cuda")[None, :] < torch.tensor(
                [len(x["input_ids"]) for x in batch], device="cuda")[:, None]
            targets = labels[:, 1:]
            valid = targets != -100
            n_new = int(valid[:4].sum())
            old_tokens = int(valid[4:].sum())
            optimizer.zero_grad(set_to_none=True)
            logits = selected_logits(student, ids, mask.long(), labels)
            ce = torch.nn.functional.cross_entropy(logits.float(), targets[valid])
            kl = ce.new_zeros(())
            if arm != "ce":
                with torch.no_grad():
                    chunks = []
                    for offset, teacher in [(4, "v1" if arm == "routed_kd" else "v2"), (6, "v2")]:
                        s = slice(offset, offset + 2)
                        chunks.append(selected_logits(teachers[teacher], ids[s], mask[s].long(), labels[s]))
                    ref = torch.cat(chunks)
                kl = token_kl_sum(logits[n_new:], ref, TEMP) / old_tokens
            loss = ce + WEIGHT * kl
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
            optimizer.step()
            trace.append(dict(step=step, ce=ce.item(), kl=kl.item(), norm=grad.item(),
                              replay_tokens=old_tokens, new_tokens=n_new, vocab=logits.size(-1)))
            if step == 1 or step % 12 == 0:
                print(arm, trace[-1], round(time.monotonic() - start, 2), flush=True)
    folder = out / arm
    student.save_pretrained(folder, save_embedding_layers=False)
    write(folder / "trace.jsonl", trace)
    return dict(parameters=count, seconds=round(time.monotonic() - start, 2),
                sha256=digest(folder / "adapter_model.safetensors"), steps=len(trace),
                vocabulary=trace[0]["vocab"], new_tokens=sum(r["new_tokens"] for r in trace),
                replay_tokens=sum(r["replay_tokens"] for r in trace),
                first_kl=trace[0]["kl"], mean_kl=sum(r["kl"] for r in trace)/len(trace),
                mean_ce=sum(r["ce"] for r in trace)/len(trace), clipped=sum(r["norm"] > 1 for r in trace))


def load(version, trainable=False):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM
    base = AutoModelForCausalLM.from_pretrained(BASE, local_files_only=True, dtype=torch.bfloat16,
                                              attn_implementation="sdpa").to("cuda")
    model = PeftModel.from_pretrained(base, ADAPTERS[version], is_trainable=trainable).eval()
    if not trainable:
        model.requires_grad_(False)
    return model


def main(out):
    import torch
    import peft
    import transformers
    from model.dataset.dataset import QwenSFTEncoder
    from model.serving.token_rows import materialized_token_rows
    from model.distillation.semantics.evaluate import evaluate

    out.mkdir(parents=True, exist_ok=False)
    for k, adapter in ADAPTERS.items():
        if digest(adapter / "adapter_model.safetensors") != HASHES[k]:
            raise ValueError("Unexpected adapter " + k)
    batches, panels = prepare()
    report = dict(seed=SEED, lr=LR, temperature=TEMP, weight=WEIGHT, adapters=HASHES,
                  gpu=torch.cuda.get_device_name(), torch=torch.__version__, transformers=transformers.__version__,
                  peft=peft.__version__, script_sha256=digest(Path(__file__)),
                  base={p.name: digest(p) for p in sorted(BASE.iterdir())
                        if p.name in ("tokenizer.json", "config.json") or p.suffix == ".safetensors"},
                  training={}, scores={})
    report["train_hash"] = write(out / "train.jsonl", [r for b in batches for r in b])
    report["test_hash"] = write(out / "test.jsonl", [r for p in panels.values() for r in p])
    tokenizer = transformers.AutoTokenizer.from_pretrained(BASE, local_files_only=True)
    encoder = QwenSFTEncoder(tokenizer, 100000)
    encoded = [[encoder(r) for r in b] for b in batches]
    for batch in encoded:
        for row in batch:
            if len(row["input_ids"]) > 3072 or not any(t != -100 for t in row["labels"][1:]):
                raise ValueError("Long sequence or empty assistant target")
    print("preflight", len(encoded), report["train_hash"], report["test_hash"], flush=True)
    with ExitStack() as stack:
        teachers = {v: load(v) for v in ADAPTERS}
        for model in teachers.values():
            stack.enter_context(materialized_token_rows(model, "default"))
        for arm in ARMS:
            report["training"][arm] = train(arm, encoded, teachers, out, tokenizer.pad_token_id)
            (out / "training.json").write_text(dump(report), encoding="utf8")
    del teachers, model
    torch.cuda.empty_cache()
    for arm in ("v2", *ARMS):
        adapter = ADAPTERS["v2"] if arm == "v2" else out / arm
        print("evaluating", arm, flush=True)
        result = evaluate(str(adapter), out / "test.jsonl", out / (arm + ".json"), batch_size=32, max_new=160)
        report["scores"][arm] = summarize(result["records"], panels)
        report["protocol_sha256"] = result["protocol_sha256"]
        report["decode"] = result["decode"]
        (out / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n", encoding="utf8")
    print("DONE", flush=True)


def summarize(rows, panels):
    scores = {}
    start = 0
    for name, panel in panels.items():
        subset = rows[start:start+len(panel)]
        start += len(panel)
        if [r["id"] for r in subset] != [c["id"] for c in panel]:
            raise ValueError("Evaluation rows out of order")
        scores[name] = dict(total=len(panel), **{k: sum(r[k] for r in subset)
                            for k in ("passed", "valid", "tasks_correct", "unsafe_confirm", "truncated")})
        if name == "contrast":
            scores[name]["by_family"] = {f: sum(r["passed"] for r in subset if r["family"] == f)
                                          for f in sorted({r["family"] for r in subset})}
            scores[name]["unrequested_leave"] = sum("leave" in r["received"] and "leave" not in r["wanted"]
                                                     for r in subset)
    return scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args().output)
