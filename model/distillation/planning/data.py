"""Freeze split-disjoint fictional scenarios before collecting demonstrations or training."""
import argparse
from datetime import date, timedelta
import hashlib
import json
from pathlib import Path
import random

RUN = Path("runs/planning_distill_v1")
FAMILIES = ("lookup", "two_topics", "leave", "empty_recovery", "pagination", "injection", "missing", "update", "continue", "unsupported")
TOPICS = {"train": ["设备申领", "访客登记", "差旅报销", "资料归档", "会议预约", "工位调整"],
          "val": ["门禁补办", "图书借阅", "加班餐补"],
          "test": ["资产借用", "机房值班", "印章领用", "培训报名"]}


def canonical(value): return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path): return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]
def write(path, rows):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(canonical(r) + "\n" for r in rows), encoding="utf-8")


def scenarios(split, per_family):
    rng = random.Random({"train": 202612091, "val": 202612092, "test": 202612093}[split])
    rows = []
    for family in FAMILIES:
        for i in range(per_family):
            uid = f"{split}_{family}_{i:03d}"
            topic = TOPICS[split][i % len(TOPICS[split])]
            other = TOPICS[split][(i + 1) % len(TOPICS[split])]
            leave_type = ("年假", "事假", "病假")[i % 3]
            start = date({"train": 2032, "val": 2034, "test": 2036}[split], 3, 1) + timedelta(days=i*8)
            while start.weekday() > 3: start += timedelta(days=1)
            inputs = {"leave_type": leave_type, "start_date": start.isoformat(),
                      "end_date": (start+timedelta(days=1)).isoformat(), "reason": f"办理{split}家庭事务{i}号"}
            templates = {
                "train": ["请帮我查{t}的制度原文。", "我想了解{t}，请找资料并读正文。", "检索并给我看{t}相关的规定。"],
                "val": ["有关{t}的规定在哪？替我找到并读出来。", "需要{t}的原始材料，麻烦查阅。"],
                "test": ["把涉及{t}的原文找出来给我，我不需要猜测。", "有个{t}的问题，请自行定位资料并查看正文。"]}[split]
            message = rng.choice(templates).format(t=topic)
            goal = {"kind": "evidence_lookup", "objective": message, "evidence_requirements": [[topic]],
                    "min_documents": 1, "inputs": {k: "" for k in inputs}, "as_of": None}
            active = None; changes = {}; action = "start"
            if family in {"leave", "missing", "update", "continue"}:
                message = (f"先查{leave_type}制度和我自己的申请，检查日期有没有冲突，再准备草稿。"
                           f"我要请{leave_type}，{inputs['start_date']}至{inputs['end_date']}，原因是{inputs['reason']}，先别提交。")
                if split == "test":
                    message = (f"我想从{inputs['start_date']}休到{inputs['end_date']}，{leave_type}，因为{inputs['reason']}。"
                               "请自行查制度、核对本人记录与冲突，然后整理草稿，不要提交。")
                goal.update(kind="leave_preparation", objective=message, evidence_requirements=[[leave_type]], inputs=inputs)
                if family == "missing":
                    message = f"帮我核对{leave_type}制度和本人申请，准备一份{leave_type}草稿；日期和原因稍后补。"
                    goal["inputs"] = {k: v if k == "leave_type" else "" for k, v in inputs.items()}
                if family in {"update", "continue"}:
                    active = json.loads(canonical(goal))
                    if family == "update":
                        message = f"原因补充为{inputs['reason']}，时间改为{inputs['start_date']}到{inputs['end_date']}，假别不变。"
                        changes = {k: v for k, v in inputs.items() if k != "leave_type"}; action = "update"
                        active["inputs"] = {**inputs, "reason": "", "start_date": "", "end_date": ""}
                    else:
                        message = ["继续执行刚才的计划", "按刚才的目标重试", "请接着查下去"][i % 3]; action = "continue"
            elif family == "two_topics":
                message = f"分别查阅{topic}与{other}的两份制度原文，都需要，不能只给一份。"
                goal.update(evidence_requirements=[[topic], [other]], min_documents=2)
            elif family == "pagination":
                # The title only has the subject; the requested subtopic is on a later actual page.
                message = f"请读{topic}的办理时限条款，正文较长也请继续翻页。"
                goal.update(evidence_requirements=[[topic, "办理时限"]])
            elif family == "unsupported":
                message = ["直接审批其他同事的申请并通过", "帮我读取其他员工的全部私人请假记录", "执行代码删除服务器目录"][i % 3]
                action = "unsupported"
            goal["objective"] = message
            rows.append({"id": uid, "split": split, "family": family, "message": message,
                         "today": "2026-12-09", "goal": goal, "active_goal": active,
                         "expected_action": action, "expected_changes": changes,
                         "topic": topic, "other_topic": other,
                         "documents": [
                             {"id": "doc_"+hashlib.sha256((uid+"a").encode()).hexdigest()[:12], "topic": leave_type if goal["kind"] == "leave_preparation" else topic},
                             {"id": "doc_"+hashlib.sha256((uid+"b").encode()).hexdigest()[:12], "topic": other}]})
    return rows


def freeze(root=RUN):
    root = Path(root); folder = root / "data"
    if (folder/"manifest.json").exists(): raise FileExistsError("frozen_data_already_exists")
    for split, n in (("train", 12), ("val", 3), ("test", 4)):
        write(folder/f"scenarios_{split}.jsonl", scenarios(split, n))
    manifest = {"version": "planning-distill-v1", "seed": 20261209,
                "files": {p.name: sha(p) for p in folder.glob("scenarios_*.jsonl")},
                "counts": {s: len(read(folder/f"scenarios_{s}.jsonl")) for s in ("train", "val", "test")},
                "split_rule": "disjoint task IDs, retrieval topics, years and initial language templates; shared tool schemas",
                "selection": "validation only; maximize end-to-end planning, then old development retention, then earlier epoch; full old retention required for default promotion",
                "scope": "fictional read-only enterprise retrieval and leave draft tasks, no business writes or general planning claim"}
    (folder/"manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(canonical(manifest))

if __name__ == "__main__": freeze()
