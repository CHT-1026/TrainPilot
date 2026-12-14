"""Collect verified GLM corrections for all-failed training groups, on the API client only."""
import argparse
from collections import Counter
import json
from pathlib import Path
import threading
import time
from urllib.parse import urlparse
from concurrent.futures import ThreadPoolExecutor

from model.distillation.tool_learning.rollout import run
from model.distillation.tool_learning.round3_teacher import training_rows
from model.trainer import agentic_grpo as rl
from model.trainer.audit_agentic_grpo import check, load, replay

MAX_ATTEMPTS = 120
MODEL = "glm-5.3"


def choose_prefix(task, rows):
    """Prefer the most useful valid prefix. Do not seed a failed terminal answer."""
    best = ()
    selected = []
    for row in rows:
        env = rl.Environment(task)
        required = set(map(tuple, task["required_evidence"]))
        seen = set()
        for c in row["trace"][:4]:
            key = rl.canonical([c["name"], c["arguments"]])
            if key in seen or "error" in c["result"]:
                break
            seen.add(key)
            observed = env.run(c["name"], c["arguments"])
            check(observed == c["result"], "Seed observation changed")
            rank = (len(required & set(env.delivered)), int(bool(env.known_ids)), -len(env.calls))
            if rank > best:
                best, selected = rank, env.calls[:]
    return selected


def requests_for(folder):
    train, _ = rl.panels()
    meta = load(folder/"meta.json")
    check(meta["mode"] == "cap_last" and meta["start_sha"] == rl.START, "Wrong source")
    check(load(folder/"train_tasks.json") == train and meta["train_sha"] == rl.sha(folder/"train_tasks.json"),
          "Training panel changed")
    for step in range(rl.STEPS):
        rows = load(folder/f"batch_{step:02}.json")["records"]
        check(len(rows) == 4*rl.GROUP, "Incomplete group")
        for j, task in enumerate(train[4*step:4*step+4]):
            check(task["split"] == "train", "Not a training task")
            group = [replay(task, r) for r in rows[j*rl.GROUP:(j+1)*rl.GROUP]]
            if not any(r["passed"] for r in group):
                yield task, choose_prefix(task, group)


def verified_rows(task, prefix, episode):
    """Validate again against fresh documents and the stricter RL success criteria."""
    check(task["split"] == "train" and episode["split"] == "train" and task["id"] == episode["id"],
          "Training-only corrections")
    check(episode["calls"][:len(prefix)] == prefix, "Wrong correction prefix")
    if not episode["passed"] or episode["status"] != "finished":
        return []
    env = rl.Environment(task)
    messages = episode["messages"]
    check(messages[:2] == [{"role": "system", "content": rl.SYSTEM},
                           {"role": "user", "content": task["question"]}], "Changed prompt")
    check(episode["teacher_start_message_index"] == 2 + 2*len(prefix), "Wrong teacher boundary")
    pending = []
    for m in messages[2:-1]:
        if m["role"] == "assistant":
            check(not pending and m.get("tool_calls") and not m.get("content"), "Unexpected assistant")
            pending.extend(m["tool_calls"])
        else:
            check(m["role"] == "tool" and pending, "Unexpected observation")
            call = pending.pop(0)
            fn = call["function"]
            check(call["id"] == m["tool_call_id"], "Unbound observation")
            result = env.run(fn["name"], json.loads(fn["arguments"]))
            check(result == json.loads(m["content"]), "Unverified teacher observation")
    check(not pending and env.calls == episode["calls"], "Teacher replay mismatch")
    check(messages[-1]["role"] == "assistant", "Missing response")
    final = json.loads(messages[-1]["content"])
    if not rl.grade(task, env, final, "final")["passed"]:
        return []
    return training_rows(task, episode, "failed_group_correction")


def collect(root, seed, settings_path, workers=3):
    import httpx
    from dotenv import dotenv_values
    settings = dotenv_values(settings_path)
    base = settings["OPENAI_API_BASE"].rstrip("/")
    url = urlparse(base)
    check(url.scheme == "https" and url.hostname and url.hostname == settings["TEACHER_APPROVED_HOST"]
          and not url.username and not url.password and not url.query and not url.fragment, "Unapproved endpoint")
    check(settings["OPENAI_MODEL"] == MODEL and settings["OPENAI_API_KEY"], "Teacher configuration missing")
    parent = root/"cap_last"/str(seed)
    tasks = list(requests_for(parent))
    check(bool(tasks), "No failed training groups")
    target = root/"corrections"/str(seed)
    target.mkdir(parents=True, exist_ok=False)
    lock = threading.Lock()
    ledger = []

    def request(pair):
        task, prefix = pair
        with httpx.Client(trust_env=False, timeout=90, follow_redirects=False) as client:
            def complete(messages, tools):
                payload = dict(model=MODEL, messages=messages, tools=tools, tool_choice="auto", temperature=0,
                               max_tokens=4096, thinking={"type": "enabled"}, reasoning_effort="low")
                for attempt in range(2):
                    with lock:
                        if len(ledger) >= MAX_ATTEMPTS:
                            raise RuntimeError("API request budget exhausted")
                        event = dict(id=task["id"], status=None, tokens=0)
                        ledger.append(event)
                    try:
                        r = client.post(base+"/chat/completions", json=payload,
                                        headers={"Authorization": "Bearer " + settings["OPENAI_API_KEY"]})
                        event["status"] = r.status_code
                        r.raise_for_status()
                        body = r.json()
                        event["tokens"] = (body.get("usage") or {}).get("total_tokens", 0)
                        choice = body["choices"][0]
                        return dict(message=choice["message"], stop_reason=choice.get("finish_reason"))
                    except httpx.HTTPError:
                        if attempt or event["status"] not in (None, 429, 500, 502, 503, 504):
                            raise
                        time.sleep(1)
            ep = run(task, complete, max_rounds=rl.ROUNDS-len(prefix), max_calls=rl.CALLS, seed_calls=prefix)
        rows = verified_rows(task, prefix, ep)
        # No hidden reasoning, HTTP headers or free-form error strings in saved records.
        ep.pop("turns", None)
        rl.write(target/(task["id"]+".json"), ep)
        print("teacher", seed, task["family"], ep["status"], len(rows), flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(request, tasks))
    rl.write(target/"requests.json", ledger)
    finalize(root, seed)


def reconstruct(root, seed):
    """Recheck stored responses without spending API calls or changing any files."""
    parent = root/"cap_last"/str(seed)
    target = root/"corrections"/str(seed)
    tasks = list(requests_for(parent))
    groups = [verified_rows(t, prefix, load(target/(t["id"]+".json"))) for t, prefix in tasks]
    ledger = load(target/"requests.json")
    source_sha = load(parent/"meta.json")["candidate_sha"]
    adapter = parent/"adapter/adapter_model.safetensors"
    if adapter.exists():
        check(rl.sha(adapter) == source_sha, "Adapter hash mismatch")
    rows = [r for group in groups for r in group]
    summary = dict(seed=seed, teacher=MODEL, planned=len(tasks), accepted=sum(bool(v) for v in groups),
                   decisions=len(rows), api_attempts=len(ledger), tokens=sum(e["tokens"] for e in ledger),
                   statuses=dict(Counter(str(e["status"]) for e in ledger)),
                   source_sha=source_sha)
    check({e["id"] for e in ledger} == {t["id"] for t, _ in tasks}
          and len(ledger) <= MAX_ATTEMPTS, "Invalid request ledger")
    check(bool(rows), "No verified teacher decisions")
    payload = json.dumps(rows, ensure_ascii=False)
    check(not any(x in payload for x in ("Bearer ", "TEACHER_APPROVED_HOST", "API_KEY",
                                        "https://", "reasoning_content", "api_base", "<think>")),
          "Unexpected content in teacher packet")
    return summary, dict(seed=seed, source_sha=source_sha, rows=rows)


def finalize(root, seed):
    target = root/"corrections"/str(seed)
    summary, packet = reconstruct(root, seed)
    rl.write(target/"summary.json", summary)
    rl.write(target/"supervision.json", packet["rows"])
    rl.write(target/"packet.json", packet)
    print(summary, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--seed", type=int, required=True, choices=(42, 43))
    config = p.add_mutually_exclusive_group(required=True)
    config.add_argument("--settings", type=Path)
    config.add_argument("--rebuild", action="store_true")
    a = p.parse_args()
    if a.rebuild:
        finalize(a.root, a.seed)
    else:
        collect(a.root, a.seed, a.settings)
