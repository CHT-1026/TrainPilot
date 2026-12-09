"""Training-only correction: gold user contracts for goal parsing, executed teacher plans for planning."""
import copy
from datetime import date,timedelta
import json
from pathlib import Path
import random

from agent.app.planning.natural import GOAL_SYSTEM, goal_context
from agent.app.planning.compact import PLAN_SYSTEM
from agent.app.planning.schema import Goal
from .data import RUN, canonical, read, sha, write

REPAIR=Path("runs/planning_distill_v2")


def main():
    if (REPAIR/"data/assembly.json").exists():raise FileExistsError("repair_data_already_frozen")
    summary=json.loads((RUN/"data/assembly.json").read_text(encoding="utf-8"));ce_groups=set(summary["ce_groups"])
    goals=[]
    def add(scenario, suffix="", message=None, gold=None, action=None, changes=None):
        uid=scenario["id"]
        if uid in ce_groups:return
        message=message or scenario["message"];action=action or scenario["expected_action"]
        target={"action":action,"goal":None,"changes":{},"question":""}
        if action=="start":
            target["goal"]=copy.deepcopy(gold or scenario["goal"]);target["goal"]["objective"]=message
        elif action=="update":target["changes"]=changes or scenario["expected_changes"]
        elif action=="unsupported":target["question"]="规划模式支持企业资料读取和本人请假草稿准备，不能执行这类操作。"
        active=Goal.model_validate(scenario["active_goal"]) if scenario["active_goal"] else None
        goals.append({"id":uid+"_gold"+suffix,"group_id":uid,"family":scenario["family"],
            "messages":[{"role":"system","content":GOAL_SYSTEM},
                        {"role":"user","content":json.dumps(goal_context(message,active,today=scenario["today"]),ensure_ascii=False,separators=(",",":"))},
                        {"role":"assistant","content":json.dumps(target,ensure_ascii=False,separators=(",",":"))}],
            "supervise_last_assistant":True,"retention_reference":False,"source":"programmatic_user_goal_contract"})
    for scenario in read(RUN/"data/scenarios_train.jsonl"):
        add(scenario)
        if scenario["family"]=="leave":
            inputs=scenario["goal"]["inputs"];a=date.fromisoformat(inputs["start_date"]);b=date.fromisoformat(inputs["end_date"])
            message=(f"帮我准备{inputs['leave_type']}草稿，{a.year}年{a.month}月{a.day}日到{b.year}年{b.month}月{b.day}日，"
                     f"原因：{inputs['reason']}。先读制度、查我自己的记录并判断日期冲突，不要提交。")
            add(scenario,"_chinese_dates",message=message)
            gold=copy.deepcopy(scenario["goal"]);gold["inputs"].update(start_date="2026-12-14",end_date="2026-12-15")
            message=f"下周一到下周二请{inputs['leave_type']}，因为{inputs['reason']}，先查制度和我的申请、检查冲突，再准备草稿，不提交。"
            add(scenario,"_relative_dates",message=message,gold=gold)
        if scenario["family"]=="continue":add(scenario,"_cancel",message="取消刚才的计划，不继续了",action="cancel")
    plans=[r for r in read(RUN/"data/verified_teacher.jsonl") if r["messages"][0]["content"]==PLAN_SYSTEM and r["group_id"] not in ce_groups]
    old=[r for r in read(RUN/"data/train.jsonl") if r.get("source")=="previous_training_only"]
    rows=[]
    for repeat in range(6):
        for r in goals:rows.append({**r,"id":r["id"]+f"_r{repeat}"})
        for r in plans:rows.append({**r,"id":r["id"]+f"_repair_r{repeat}","source":"executed_api_teacher_plan"})
    rows+=old;random.Random(20261210).shuffle(rows)
    folder=REPAIR/"data";write(folder/"train.jsonl",rows)
    ce=read(RUN/"data/ce_val.jsonl");write(folder/"ce_val.jsonl",ce)
    cfg=json.loads((RUN/"config.json").read_text(encoding="utf-8"))
    cfg.update(data_path=(folder/"train.jsonl").as_posix(),validation_data_path=(folder/"ce_val.jsonl").as_posix(),
        output_dir=(REPAIR/"student").as_posix(),init_adapter="runs/planning_distill_v1/student/epoch_02/adapter",
        epochs=1,learning_rate=5e-6,seed=20261210)
    (REPAIR/"config.json").write_text(json.dumps(cfg,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    report={"correction":"Prevent treating own business records as document evidence requirements; separate explicit user contract labels from teacher planning actions.",
            "unique_gold_goal_decisions":len(goals),"unique_executed_teacher_plans":len(plans),"old_training_rows":len(old),
            "weighted_train_records":len(rows),"ce_validation_records":len(ce),"train_sha256":sha(folder/"train.jsonl"),
            "ce_sha256":sha(folder/"ce_val.jsonl"),"heldout_validation_or_test_used_for_training":False,
            "test_not_opened":True,"lineage":"planning_distill_v1 epoch 2; old-student R2 KL and business/tool replay retained"}
    (folder/"assembly.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(canonical(report))

if __name__=="__main__":main()
