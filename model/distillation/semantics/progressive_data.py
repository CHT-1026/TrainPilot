"""Fictional multi-turn dialogues executed through the actual ordinary business nodes.

V1's supplied one-missing-slot contexts did not reproduce progressive collection
from an empty request. This curriculum uses real node questions, partial slots,
drafts, side queries and isolated SQLite confirmations. No production rows.
"""
import asyncio
import hashlib
import itertools
import json
import random
from datetime import date,timedelta
from pathlib import Path
from unittest.mock import patch

from agent.app.domain.user.models import UserContext
from agent.app.semantics.context import context_from_state
from agent.app.semantics.routing import route
from agent.app.semantics.schema import SemanticDecision
from agent.app.workflows.chat_nodes.leave import create_leave_nodes
from agent.app.workflows.chat_nodes.query import create_query_nodes
from agent.app.workflows.chat_nodes.execute import create_execution_nodes
from agent.app.workflows.chat_nodes.response import create_response_nodes
from agent.app.services.leave_service import LeaveApplicationService
from agent.local_runtime.business_eval_support import SQLiteSandbox
from .data import canonical,decision,training_row,write

ROOT=Path("runs/semantic_v2_20261211")
REASONS={"train":["办理住房公积金手续","接家人出院","参加亲友婚礼","安排搬迁","处理家庭事务","陪孩子就诊","办理个人证件","修理家中设备","参加技能考试","办理银行业务","陪同老人检查","处理家中装修"],
 "val":["安排车辆维修","办理档案查询","参加学校活动","陪亲属复查"],
 "test":["办理房屋交接手续","参加孩子毕业活动","陪同家属做检查","安排家庭设备安装","办理个人登记业务","处理亲属住院手续"]}
TYPES=["年假","病假","事假","婚假","产假","丧假"]
ORDERS=list(itertools.permutations(["type","dates","reason"]))


def plan_episode(split,n):
    rng=random.Random({"train":2026121121,"val":2026121122,"test":2026121123}[split]+n*29)
    split_index={"train":0,"val":1,"test":2}[split]
    a=date({"train":2032,"val":2038,"test":2046}[split],1,7)+timedelta(days=n*3)
    while a.weekday()>3:a+=timedelta(days=1)
    b=a+timedelta(days=1)
    typ=rng.choice(TYPES);reason=rng.choice(REASONS[split]);order=ORDERS[n%6]
    initial=rng.choice([
        ["我要请假","我想请假，帮我处理一下","有个请假申请要办","我需要请假","帮我准备一份请假草稿","我打算请几天假"],
        ["想办理一次请假，你带我填一下","我准备休假，请帮我起草申请","请协助我填写请假单"],
        ["能帮我办理请假手续吗，信息我逐项告诉你","有个休假的事，请帮我准备申请材料","这次我要办请假，我们一步步填"]][split_index])
    fields={"leave_type":typ,"start_date":str(a),"end_date":str(b),"reason":reason}
    wordings={
        "type":[[typ,f"假别是{typ}",f"请假类型：{typ}"],[f"我用{typ}",typ],[f"这次按{typ}算",f"我选{typ}"]],
        "dates":[[f"{a}到{b}",f"开始{a}，结束{b}",f"时间：{a}至{b}"],[f"起始日期{a}，终止日期{b}"],[f"从{a.year}年{a.month}月{a.day}日休到{b.year}年{b.month}月{b.day}日",f"日期是{a}—{b}"]],
        "reason":[[reason,f"原因是{reason}",f"因为{reason}"],[f"具体事由是{reason}"],[f"主要为了{reason}",reason]]}
    turns=[{"message":initial,"gold":decision("leave"),"family":"empty_request","expected_slots":{}}]
    current={}
    for step,key in enumerate(order):
        update={"type":{"leave_type":typ},"dates":{"start_date":str(a),"end_date":str(b)},"reason":{"reason":reason}}[key]
        current.update(update)
        turns.append({"message":rng.choice(wordings[key][split_index]),"gold":decision("leave",update,act="answer"),
                      "family":f"progressive_{key}_{step+1}","expected_slots":current.copy()})
        if step==1 and n%4==0:
            turns.append({"message":["先留着我已填的信息，查查我的申请","先别丢掉刚才填的内容，看看本人申请","已填内容先保留，帮我看我交过的申请"][split_index],
                          "gold":decision("mine"),"family":"side_query_during_collection","expected_slots":current.copy()})
    if n%3==0:
        fresh=rng.choice([t for t in TYPES if t!=typ]);current["leave_type"]=fresh
        phrases=[f"把这份草稿的假别改为{fresh}，其他信息保留",f"我想调整类型，改成{fresh}，日期和原因照旧",f"请假类别换成{fresh}，其余内容都对"]
        turns.append({"message":phrases[split_index],"gold":decision("leave",{"leave_type":fresh},act="revise"),"family":"revise_type_prepared","expected_slots":current.copy()})
    elif n%3==1:
        fresh=rng.choice([r for r in REASONS[split] if r!=reason]);current["reason"]=fresh
        phrases=[f"把原因改为{fresh}，假别日期不变",f"请假理由调整为{fresh}，其余不用修改",f"前面的理由换成{fresh}，其他内容照旧"]
        turns.append({"message":phrases[split_index],"gold":decision("leave",{"reason":fresh},act="revise"),"family":"revise_reason_prepared","expected_slots":current.copy()})
    ending="confirm" if n%2 else "cancel"
    message=rng.choice(["确认提交","确认当前草稿","同意提交"]) if ending=="confirm" else rng.choice(["取消当前草稿","放弃这次未提交的草稿","不办了，取消当前操作"])
    turns.append({"message":message,"gold":decision(act=ending),"family":"terminal_"+ending,"expected_slots":current.copy()})
    return {"id":f"progressive2_{split}_{n:04d}","source":"fictional_production_node_trajectory","turns":turns,"slots":fields}


async def collect(episode,*,split):
    actor=UserContext(user_id="synthetic_employee",name="合成员工",role="employee",department="技术部",manager_id="synthetic_manager")
    db=SQLiteSandbox(":memory:");db.seed("leave_synthetic_existing",owner=actor.user_id,start="2031-02-03",end="2031-02-04")
    service=LeaveApplicationService(connect=db.connection,transact=db.transaction)
    nodes={**create_leave_nodes(),**create_query_nodes(),**create_execution_nodes(),**create_response_nodes(None)}
    state={"user":actor.model_dump(),"messages":[],"conversation_context":{},"dialog_state":{},"planning_mode":False,"draft_version":0}
    records=[]
    mapping={"submit_application":"submit_leave","query":"query","confirm_action":"execute_pending","cancel_action":"clear_pending"}
    try:
        with patch("agent.app.workflows.chat_nodes.query.leave_service",service),patch("agent.app.workflows.chat_nodes.execute.leave_service",service):
            for index,turn in enumerate(episode["turns"]):
                state.update(user_message=turn["message"],intent="",extracted_info={},current_task="",task_result="",response="",last_result=None)
                state["messages"].append({"role":"user","content":turn["message"]})
                context=context_from_state(state,today="2026-12-11")
                gold=SemanticDecision.model_validate(turn["gold"])
                records.append({"id":episode["id"]+f"_t{index}","group_id":episode["id"],"family":turn["family"],"split":split,
                                "source":"fictional_actual_business_node_context","context":context,"gold":gold.model_dump()})
                state.update(route(gold,state,planning_enabled=False,active_task=context["active_task"]))
                assert state["current_task"] in mapping,(episode["id"],index,state["current_task"])
                state.update(nodes[mapping[state["current_task"]]](state))
                result=await nodes["response_generator"](state)
                state["messages"].extend(result.pop("messages"));state.update(result)
                if index<len(episode["turns"])-1 and state["current_task"]=="submit_application":
                    known=(state.get("pending_action") or {}).get("draft") or state["conversation_context"].get("accumulated_extracted_info",{})
                    assert all(known.get(k)==v for k,v in turn["expected_slots"].items()),(episode["id"],index)
            submitted=len(db.rows())-1
            assert submitted==int(episode["turns"][-1]["gold"]["act"]=="confirm")
    finally:db.db.close()
    return records


async def main_async():
    root=ROOT;data=root/"data"
    if (data/"manifest.json").exists():raise FileExistsError("PRESERVE_FROZEN_PROGRESSIVE_SPLITS")
    all_records={};manifest={"source":"Fictional dialogues using actual production leave/query/confirmation nodes and isolated SQLite. No real records.","splits":{},"sha256":{}}
    for split,n in [("train",1200),("val",160),("test",320)]:
        episodes=[plan_episode(split,i) for i in range(n)]
        records=[]
        for e in episodes:records.extend(await collect(e,split=split))
        unique={canonical(r["context"]):r for r in records};rows=list(unique.values())
        all_records[split]=rows
        write(data/f"{split}_episodes.jsonl",episodes);write(data/f"{split}_states.jsonl",rows)
        manifest["splits"][split]={"episodes":n,"trajectory_turns":len(records),"unique_contexts":len(rows),"unique_utterances":len({r['context']['message'] for r in rows})}
        for name in [f"{split}_episodes.jsonl",f"{split}_states.jsonl"]:
            manifest["sha256"][name]=hashlib.sha256((data/name).read_bytes()).hexdigest()
    prompts={k:{canonical(r["context"]) for r in rows} for k,rows in all_records.items()}
    assert not prompts["train"]&prompts["val"] and not prompts["train"]&prompts["test"] and not prompts["val"]&prompts["test"]
    old=[json.loads(s) for s in Path("runs/semantic_v1_20261211/data/train.jsonl").read_text(encoding="utf-8").splitlines()]
    from agent.app.capabilities.policy_engine import blocking_failures,validate_leave_draft
    usable=[r for r in old if not (r["context"]["active_task"] and r["context"]["active_task"].get("confirmation") and blocking_failures(validate_leave_draft(r["context"]["active_task"]["slots"])[0]))]
    replay=[]
    for family in sorted({r["family"] for r in usable}):
        group=[r for r in usable if r["family"]==family];random.Random(2026121124).shuffle(group);replay.extend(group[:80])
    teacher=[json.loads(s) for s in Path("runs/semantic_v1_20261211/data/teacher_accepted.jsonl").read_text(encoding="utf-8").splitlines()]
    train=[training_row(r) for r in all_records["train"]+replay+teacher]
    # Canonical prompt dedup, preserving complete scenario groups and old train-only provenance.
    train=list({r["messages"][1]["content"]:r for r in train}.values());random.Random(2026121125).shuffle(train)
    write(data/"sft_train.jsonl",train);write(data/"sft_val.jsonl",[training_row(r) for r in all_records["val"]])
    manifest.update(train_rows=len(train),old_training_replay=len(replay),teacher_training_replay=len(teacher),
                    old_1280_test_role="Regression only; already inspected in phase 1, never fresh again.",
                    selection="Mean of raw exact match on new progressive validation and original V1 validation; then fewer unsafe confirmations; then earlier step. New test unused.")
    (data/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    cfg={"model":"runs/distill_fullsft_base","data_path":(data/"sft_train.jsonl").as_posix(),"validation_data_path":(data/"sft_val.jsonl").as_posix(),
         "output_dir":(root/"student").as_posix(),"init_adapter":"runs/frozen/student-semantic-v1-20261211/adapter", "epochs":2,"max_updates":400,
         "batch_size":8,"accumulation_steps":1,"max_length":3072,"learning_rate":1e-5,"weight_decay":.01,"optimizer":"adamw","grad_clip":1.,
         "device":"cuda","dtype":"bfloat16","seed":2026121125,"cpu_threads":4,"log_steps":25,"save_steps":100,"save_training_state":True,"save_epoch_adapters":True}
    (root/"config.json").write_text(json.dumps(cfg,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(manifest,ensure_ascii=False),flush=True)


if __name__=="__main__":asyncio.run(main_async())
