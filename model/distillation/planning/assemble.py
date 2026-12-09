"""Filter executed teacher plans, build replay mixtures, and pin a reproducible LoRA recipe."""
from collections import Counter
import json
from pathlib import Path
import random

from agent.app.planning.compact import PLAN_SYSTEM
from agent.app.planning.schema import Proposal
from .data import RUN, canonical, read, sha, write


def verified_rows(record):
    accepted = {}
    bad = set()
    for e in record.get("events", []):
        if e["kind"] == "plan_accepted": accepted[e["revision"]] = e["proposal"]
        if e["kind"] == "step_rejected" or (e["kind"] == "tool_result" and not e["observation"]["ok"]):
            bad.add(e["revision"])
    # A failed search action can be a legitimate first action in a recovery trajectory. Keep only
    # revisions that didn't use guessed references or rejected steps; empty search itself isn't a label error.
    step_bad = {e["revision"] for e in record.get("events", []) if e["kind"] == "step_rejected"}
    for item in record["rows"]:
        if item["system"] == PLAN_SYSTEM:
            proposal = Proposal.model_validate(item["proposal"]).model_dump()
            revisions = [rev for rev, p in accepted.items() if p == proposal]
            if not revisions or all(rev in step_bad for rev in revisions): continue
            # Explicitly reject the common teacher syntax error even if a later replan recovered.
            serialized = canonical(proposal)
            if '"$ref:' in serialized or '"$input:' in serialized: continue
        yield item


def main():
    data=RUN/"data"; records=[json.loads(p.read_text(encoding="utf-8")) for p in (RUN/"teacher_v2").glob("*.json")]
    assert len(records)==120, "teacher_collection_incomplete"
    planning=[]
    for record in sorted(records,key=lambda x:x["id"]):
        for i,item in enumerate(verified_rows(record)):
            planning.append({"id":f"{record['id']}_verified_{i}","group_id":record["id"],"family":record["family"],
                "messages":[{"role":"system","content":item["system"]},
                            {"role":"user","content":json.dumps(item["context"],ensure_ascii=False,separators=(",",":"))},
                            {"role":"assistant","content":json.dumps(item["proposal"],ensure_ascii=False,separators=(",",":"))}],
                "supervise_last_assistant":True,"retention_reference":False})
    write(data/"verified_teacher.jsonl",planning)
    # Old training data only; no development/test records enter SFT or KL replay.
    old=read("runs/distill_glm53_round2/data/train.jsonl")
    tools=read("runs/tool_distill_v4/data/round_03_train.jsonl")
    tools=[r for r in tools if not r.get("retention_reference",False) and r.get("tools")]
    rng=random.Random(20261209);rng.shuffle(old);rng.shuffle(tools)
    mix=[]
    for repeat in range(6):
        for row in planning: mix.append({**row,"id":row["id"]+f"_repeat{repeat}","source":"executed_api_teacher"})
    for i,row in enumerate(old[:640]):
        mix.append({**row,"id":f"old_replay_{i}","group_id":f"old_train_{i}","family":"old_business_replay",
                    "source":"previous_training_only","supervise_last_assistant":True,"retention_reference":True})
    for i,row in enumerate(tools[:256]):
        mix.append({**row,"id":f"tool_replay_{i}","group_id":f"tool_train_{i}","family":"old_tool_replay",
                    "source":"previous_training_only","supervise_last_assistant":True,"retention_reference":False})
    # Fixed CE monitoring set is drawn from separate training scenarios; held-out validation remains rollout-only.
    # Use separate goals per hash group for CE validation, never include their weighted repeats in SFT.
    ce_groups={r["group_id"] for r in planning if int(__import__('hashlib').sha256(r["group_id"].encode()).hexdigest()[:8],16)%10==0}
    validation=[r for r in planning if r["group_id"] in ce_groups]
    mix=[r for r in mix if r["group_id"] not in ce_groups]
    rng.shuffle(mix)
    write(data/"train.jsonl",mix);write(data/"ce_val.jsonl",validation)
    config={"model":"runs/distill_fullsft_base","data_path":(data/"train.jsonl").as_posix(),
            "validation_data_path":(data/"ce_val.jsonl").as_posix(),"output_dir":(RUN/"student").as_posix(),
            "init_adapter":"runs/frozen/student-tool-distill-v4-20261205/adapter",
            "epochs":2,"batch_size":4,"accumulation_steps":2,"max_length":4096,"learning_rate":1e-5,
            "weight_decay":0.01,"optimizer":"adamw","grad_clip":1.0,"device":"cuda","dtype":"bfloat16",
            "seed":20261209,"cpu_threads":4,"log_steps":25,"save_steps":100,
            "save_training_state":True,"save_epoch_adapters":True,
            "retention_adapter":"runs/frozen/student-distill-r2-20261204/adapter",
            "retention_kl_weight":1.0,"retention_temperature":1.0}
    (RUN/"config.json").write_text(json.dumps(config,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    summary={"unique_verified_teacher_decisions":len(planning),"teacher_tasks":len(records),
             "train_records":len(mix),"ce_validation_records":len(validation),"ce_groups":sorted(ce_groups),
             "training_sources":dict(Counter(r["source"] for r in mix)),
             "weighted_repeats_are_not_unique_tasks":True,"train_sha256":sha(data/"train.jsonl"),
             "ce_validation_sha256":sha(data/"ce_val.jsonl"),"config_sha256":sha(RUN/"config.json")}
    (data/"assembly.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(canonical(summary),flush=True)

if __name__=="__main__":main()
