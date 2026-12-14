"""Online multi-turn GRPO on isolated, fictional TrainPilot tool environments."""
import argparse
from collections import Counter
import json
from pathlib import Path
import time

from model.distillation.tool_learning.data import read, sha
from model.distillation.tool_learning.environment import Environment, SYSTEM, TOOLS, canonical, FAMILIES
from model.distillation.tool_learning.round4_data import make_task
from model.distillation.tool_learning.scoring import validate
from model.serving.tool_protocol import parse_tool_output, template_messages

BASE = Path("runs/distill_fullsft_base")
V4 = Path("runs/frozen/student-tool-distill-v4-20261205/adapter")
START = "966939a04d1ceefd5f0f21af48bd6f998c7912e71e790f58f7b7eecdb7039116"
OLD = Path("runs/distill_glm53_round2/data/old_development.jsonl")
GROUP, STEPS, LIMIT, ROUNDS, CALLS = 4, 10, 320, 8, 10
LR, BETA, CLIP = 1e-6, .02, .2
REWARDS = ("trajectory", "step", "binary", "skip_failed", "cap_last")
CREDIT_SCALE = .75


def panels():
    train = []
    for i in range(STEPS):
        for family in ("empty_retry", "pagination", "two_hop", ("conflict", "time")[i % 2]):
            train.append(make_task("train", family, i, 141))
    # Distinct task seeds. Reuse the existing fictional document schema and phrasing banks.
    test = [make_task("test", f, i, 142) for f in FAMILIES for i in range(12)]
    for key in ("id", "question", "group_id"):
        if len({x[key] for x in train + test}) != len(train + test):
            raise ValueError("Non-unique " + key)
    if {d["doc_id"] for t in train for d in t["documents"]} & {
            d["doc_id"] for t in test for d in t["documents"]}:
        raise ValueError("Document overlap")
    return train, test


def grade(task, env, final, status):
    """Reward only server-recorded observations. No process credit for fabricated citations."""
    check = validate(task, final, env) if status == "final" else {"passed": False, "errors": [status]}
    keys = {tuple(x) for x in task["required_evidence"]}
    full = {(c["doc_id"], c["locator"], c["quote"]) for c in final["citations"]} if check["passed"] else set()
    if check["passed"] and any((d, loc, env.delivered[d, loc]) not in full for d, loc in keys):
        check = {"passed": False, "errors": ["partial_quote"]}
    invalid = sum("error" in c["result"] for c in env.calls)
    repeats = len(env.calls) - len({canonical([c["name"], c["arguments"]]) for c in env.calls})
    coverage = len(keys & set(env.delivered)) / len(keys) if keys else 0.
    passed = check["passed"] and not invalid
    if passed:
        reward = 1.
    elif invalid or status != "final" or any(e.startswith("citation_") for e in check["errors"]):
        reward = -.5
    else:
        reward = -.25 + .2 * coverage
    reward -= .04 * repeats
    empty = [i for i, c in enumerate(env.calls) if c["result"].get("hits") == []]
    recovered = bool(passed and empty and any(c["result"].get("hits") or c["result"].get("segments")
                                             for c in env.calls[empty[0]+1:]))
    return dict(passed=bool(passed), reward=round(reward, 6), coverage=coverage,
                errors=check["errors"] + (["invalid_call"] if invalid else []),
                repeats=repeats, empty=bool(empty), recovered=recovered)


class Episode:
    def __init__(self, task):
        self.task, self.env = task, Environment(task)
        self.messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": task["question"]}]
        self.steps, self.final, self.status = [], None, None

    def apply(self, text, stopped):
        if not stopped:
            self.status = "truncated"
            return
        try:
            message = parse_tool_output(text)
            calls = message.get("tool_calls", [])
            if calls:
                if message.get("content") or message.get("reasoning_content"):
                    raise ValueError("Mixed response")
                if len(self.env.calls) + len(calls) > CALLS:
                    self.status = "call_limit"
                    return
                self.messages.append(message)
                for c in calls:
                    fn = c["function"]
                    result = self.env.run(fn["name"], json.loads(fn["arguments"]))
                    self.messages.append({"role": "tool", "content": canonical(result), "tool_call_id": c["id"]})
            else:
                self.final = json.loads(text)
                self.status = "final"
        except (ValueError, TypeError, KeyError, RecursionError):
            self.status = "protocol"

    def record(self):
        status = self.status or "round_limit"
        return dict(id=self.task["id"], family=self.task["family"], status=status,
                    calls=len(self.env.calls), turns=len(self.steps),
                    tokens=sum(len(s[1]) for s in self.steps), input_tokens=sum(len(s[0]) for s in self.steps),
                    **grade(self.task, self.env, self.final, status))


def decode(model, tok, prompts, sample, limit=LIMIT):
    """Left-padded cached decoding. Capture log p at the actual sampling step."""
    import torch
    eos = sorted({tok.eos_token_id, model.config.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")} - {None})
    length = max(map(len, prompts))
    if length + limit > 4096:
        raise ValueError("context overflow")
    ids = torch.tensor([[tok.pad_token_id] * (length-len(p)) + p for p in prompts], device="cuda")
    mask = (torch.arange(length, device="cuda")[None, :] >=
            length - torch.tensor(list(map(len, prompts)), device="cuda")[:, None]).long()
    positions = (mask.cumsum(-1) - 1).clamp_min(0)
    cache, outputs, probs = None, [], []
    done = torch.zeros(len(prompts), dtype=torch.bool, device="cuda")
    with torch.inference_mode():
        for _ in range(limit):
            out = model(input_ids=ids, attention_mask=mask, position_ids=positions, use_cache=True,
                        past_key_values=cache, logits_to_keep=1)
            cache = out.past_key_values
            logits = out.logits[:, -1].float()
            ids = torch.multinomial(logits.softmax(-1), 1) if sample else logits.argmax(-1, keepdim=True)
            outputs.append(ids[:, 0])
            probs.append(logits.log_softmax(-1).gather(1, ids)[:, 0])
            for token in eos:
                done |= ids[:, 0] == token
            if done.all():
                break
            positions = positions[:, -1:] + 1
            mask = torch.cat([mask, torch.ones_like(ids)], 1)
    result = []
    for seq, logp in zip(torch.stack(outputs, 1).tolist(), torch.stack(probs, 1).tolist()):
        end = next((i for i, x in enumerate(seq) if x in eos), len(seq))
        result.append((seq[:end+1], logp[:end+1], tok.decode(seq[:end], skip_special_tokens=False), end < len(seq)))
    return result


def collect(model, tok, tasks, sample):
    episodes = [Episode(t) for t in tasks]
    for _ in range(ROUNDS):
        active, prompts = [], []
        for ep in episodes:
            if ep.status:
                continue
            ids = tok.apply_chat_template(template_messages(ep.messages), tools=TOOLS, tokenize=True,
                                          add_generation_prompt=True, enable_thinking=False)
            if len(ids) + LIMIT > 4096:
                ep.status = "context_limit"
                continue
            active.append(ep)
            prompts.append(ids)
        if not active:
            break
        for ep, prompt, (ids, logp, text, stopped) in zip(active, prompts, decode(model, tok, prompts, sample)):
            ep.steps.append((prompt, ids, logp, text))
            ep.apply(text, stopped)
    return episodes


def selected_logps(model, tokens, mask, targets):
    hidden = model.get_base_model().model(input_ids=tokens, attention_mask=mask, use_cache=False).last_hidden_state
    logits = model.get_output_embeddings()(hidden[:, :-1][targets]).float()
    return logits.log_softmax(-1).gather(1, tokens[:, 1:][targets].unsqueeze(-1)).squeeze(-1)


def pack(steps, pad, device):
    import torch
    length = max(len(p)+len(y) for p, y, *_ in steps)
    tokens = torch.tensor([p+y+[pad]*(length-len(p)-len(y)) for p, y, *_ in steps], device=device)
    lens = torch.tensor([[len(p), len(p)+len(y)] for p, y, *_ in steps], device=device)
    columns = torch.arange(length, device=device)[None, :]
    mask = columns < lens[:, 1:]
    return tokens, mask.long(), (mask & (columns >= lens[:, :1]))[:, 1:]


def local_signals(task, outputs, status, passed):
    """Replay from an empty state. Only fresh required passages count as progress."""
    replay = Episode(task)
    required = set(map(tuple, task["required_evidence"]))
    seen, signals = set(), []
    for i, text in enumerate(outputs):
        if replay.status is not None:
            raise ValueError("Actions after termination")
        before = set(replay.env.delivered)
        start = len(replay.env.calls)
        replay.apply(text, not (i == len(outputs) - 1 and status == "truncated"))
        bad = False
        for call in replay.env.calls[start:]:
            key = canonical([call["name"], call["arguments"]])
            if key in seen or "error" in call["result"]:
                bad = True
            seen.add(key)
        if replay.status is not None:
            signal = 1 if replay.status == "final" and passed else -1
        elif bad:
            signal = -1
        elif (set(replay.env.delivered) - before) & required:
            signal = 1
        else:
            signal = 0
        signals.append(signal)
    if status == "context_limit" and replay.status is None:
        replay.status = status
    score = replay.record()
    if score["passed"] != passed or score["status"] != status:
        raise ValueError("Terminal outcome changed on replay")
    return signals


def distribute(advantage, signals, lengths):
    """Shift credit between turns, conserving the original token-weighted advantage."""
    if not lengths or len(signals) != len(lengths) or min(lengths) <= 0:
        raise ValueError("Expected a positive action length per signal")
    center = sum(s*n for s, n in zip(signals, lengths)) / sum(lengths)
    return [advantage + CREDIT_SCALE * (s - center) for s in signals]


def control_failed_group(credit, signals, all_failed, mode):
    """Only suppress positive policy credit on a bad last action. Keep its KL term."""
    if mode == "cap_last" and all_failed and signals[-1] < 0 and credit[-1] > 0:
        return [*credit[:-1], 0.]
    return credit


def update(student, ref, opt, params, episodes, records, pad, mode="trajectory"):
    import torch
    from model.trainer.qwen_grpo import grpo_loss, group_advantages
    if mode not in REWARDS:
        raise ValueError("Unknown reward strategy")
    selected, flat, binary_flat, any_pass = [], 0, 0, 0
    skipped = capped = clipped_tokens = 0
    for start in range(0, len(episodes), GROUP):
        rows = records[start:start+GROUP]
        if len({r["id"] for r in rows}) != 1:
            raise ValueError("Group mixes tasks")
        rewards = [float(r["passed"]) if mode == "binary" else r["reward"] for r in rows]
        binary_flat += len({r["passed"] for r in rows}) == 1
        all_failed = not any(r["passed"] for r in rows)
        any_pass += not all_failed
        if len(set(rewards)) == 1:
            flat += 1
            continue
        if mode == "skip_failed" and all_failed:
            skipped += 1
            continue
        for ep, row, adv in zip(episodes[start:start+GROUP], rows, group_advantages(rewards).tolist()):
            lengths = [len(s[1]) for s in ep.steps]
            credit = [adv] * len(lengths)
            if mode in ("step", "skip_failed", "cap_last"):
                signals = local_signals(ep.task, [s[3] for s in ep.steps], row["status"], row["passed"])
                credit = distribute(adv, signals, lengths)
                adjusted = control_failed_group(credit, signals, all_failed, mode)
                if adjusted != credit:
                    capped += 1
                    clipped_tokens += lengths[-1]
                credit = adjusted
                row["signals"] = signals
            if mode != "trajectory":
                row["advantages"] = credit
                row["turn_lengths"] = lengths
            for (p, y, old, _), value in zip(ep.steps, credit):
                selected.append((p, y, old, value, sum(lengths)))
    active = len(episodes) - (flat + skipped) * GROUP
    info = dict(flat=flat, binary_flat=binary_flat, pass_at_group=any_pass, active=active)
    if mode in ("skip_failed", "cap_last"):
        info.update(skipped_nonflat=skipped, capped_turns=capped, capped_tokens=clipped_tokens)
    if not selected:
        return info
    opt.zero_grad(set_to_none=True)
    selected.sort(key=lambda x: len(x[0])+len(x[1]))
    stats = Counter()
    for start in range(0, len(selected), 3):
        batch = selected[start:start+3]
        args = pack(batch, pad, "cuda")
        with torch.no_grad():
            reference = selected_logps(ref, *args)
        current = selected_logps(student, *args)
        offset, total = 0, current.new_zeros(())
        for _, y, old, adv, n in batch:
            s = slice(offset, offset + len(y))
            offset += len(y)
            old = torch.tensor(old, device="cuda")
            loss, diag = grpo_loss(current[s], old, reference[s], adv, beta=BETA, clip=CLIP)
            total = total + loss * (len(y) / n / active)
            stats["tokens"] += len(y)
            stats["abs_logp_gap"] += (current[s].detach()-old).abs().sum().item()
            for key in ("kl", "clip_fraction"):
                stats[key] += diag[key]*len(y)
        if offset != current.numel():
            raise ValueError("Incorrect action mask")
        total.backward()
    info["grad_norm"] = float(torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True))
    opt.step()
    info.update({k: v / stats["tokens"] for k, v in stats.items() if k != "tokens"})
    info["action_tokens"] = stats["tokens"]
    return info


def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2)+"\n", encoding="utf8")


def evaluate(model, tok, test, folder):
    from model.distillation.round2_data import validate as valid_old
    rows, old_rows = [], []
    for i in range(0, len(test), 24):
        for ep in collect(model, tok, test[i:i+24], False):
            rows.append(dict(**ep.record(), trace=ep.env.calls, outputs=[s[3] for s in ep.steps]))
        print(folder.name, "test", len(rows), sum(r["passed"] for r in rows), flush=True)
    write(folder / "test.json", rows)
    old = read(OLD)
    for i in range(0, len(old), 24):
        batch = old[i:i+24]
        prompts = [tok.apply_chat_template(r.get("messages") or [{"role": "user", "content": r["prompt"]}],
                                          tokenize=True, add_generation_prompt=True, enable_thinking=False) for r in batch]
        for r, (_, _, text, stopped) in zip(batch, decode(model, tok, prompts, False, 512)):
            old_rows.append(dict(id=r["id"], passed=bool(stopped and valid_old(r, text)), output=text))
    write(folder / "old.json", old_rows)
    print(folder.name, "old", sum(r["passed"] for r in old_rows), len(old_rows), flush=True)


def load(trainable):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM
    lm = AutoModelForCausalLM.from_pretrained(BASE, local_files_only=True, dtype=torch.bfloat16,
                                             attn_implementation="sdpa").to("cuda")
    model = PeftModel.from_pretrained(lm, V4, is_trainable=trainable).eval()
    for name, p in model.named_parameters():
        p.requires_grad_(trainable and ("lora_A." in name or "lora_B." in name))
    return model


def main(out, seed, mode="trajectory"):
    import torch
    from model.serving.token_rows import materialized_token_rows
    from transformers import AutoTokenizer
    out.mkdir(parents=True, exist_ok=False)
    if sha(V4 / "adapter_model.safetensors") != START:
        raise ValueError("V4 adapter mismatch")
    train, test = panels()
    write(out / "train_tasks.json", train)
    write(out / "test_tasks.json", test)
    meta = dict(seed=seed, mode=mode, credit_scale=CREDIT_SCALE if mode in ("step", "skip_failed", "cap_last") else 0,
                start_sha=START, train_sha=sha(out / "train_tasks.json"), test_sha=sha(out / "test_tasks.json"),
                old_sha=sha(OLD), group=GROUP, steps=STEPS, lr=LR, beta=BETA, clip=CLIP, max_tokens=LIMIT,
                rounds=ROUNDS, calls=CALLS, gpu=torch.cuda.get_device_name(), script_sha=sha(__file__))
    write(out / "meta.json", meta)
    torch.manual_seed(seed)
    tok = AutoTokenizer.from_pretrained(BASE, local_files_only=True)
    student, ref = load(True), load(False)
    params = [p for p in student.parameters() if p.requires_grad]
    meta["trainable"] = sum(p.numel() for p in params)
    if meta["trainable"] != 6422528 or any(p.requires_grad for p in ref.parameters()):
        raise ValueError("Unexpected reference or policy parameters")
    opt = torch.optim.AdamW(params, lr=LR)
    started = time.monotonic()
    with materialized_token_rows(student, "default"), materialized_token_rows(ref, "default"):
        for i in range(STEPS):
            tasks = [t for t in train[i*4:i*4+4] for _ in range(GROUP)]
            episodes = collect(student, tok, tasks, True)
            rows = [ep.record() for ep in episodes]
            info = update(student, ref, opt, params, episodes, rows, tok.pad_token_id, mode)
            info.update(step=i+1, successes=sum(r["passed"] for r in rows), seconds=round(time.monotonic()-started, 2))
            print("update", info, flush=True)
            write(out / f"batch_{i:02}.json", {"stats": info, "records": [
                dict(**r, trace=ep.env.calls, outputs=[s[3] for s in ep.steps],
                     sampled_logp=[s[2] for s in ep.steps]) for r, ep in zip(rows, episodes)]})
    student.save_pretrained(out / "adapter", save_embedding_layers=False)
    meta["candidate_sha"] = sha(out / "adapter/adapter_model.safetensors")
    meta["peak_allocated"] = torch.cuda.max_memory_allocated()
    write(out / "meta.json", meta)
    with materialized_token_rows(student, "default"):
        evaluate(student, tok, test, out)
    if seed == 42 and mode == "trajectory":
        baseline = out / "baseline"
        baseline.mkdir()
        with materialized_token_rows(ref, "default"):
            evaluate(ref, tok, test, baseline)
    print("DONE", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True, choices=[42, 43])
    parser.add_argument("--reward", choices=REWARDS, default="trajectory")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    main(args.output, args.seed, args.reward)
