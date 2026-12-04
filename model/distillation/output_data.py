"""Build, label and verify a small output-distillation experiment.

Teacher credentials stay on the local machine. Gold labels and all splits are
frozen before requesting teacher outputs. No teacher-generated reasoning is used.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, timedelta
import hashlib
import json
from pathlib import Path
import random
import re
import time

ROOT = Path(__file__).resolve().parents[2]
DEFAULT = ROOT / "runs/distill_glm53_pilot/data"
REFUSAL = "现有企业资料未覆盖该问题，建议联系对应业务部门确认。"
TEACHER_RULES = """你正在为企业助手生成可校验的训练示范。遵守用户消息中的输出契约。
明确提出请假但没有类型、日期、原因，仍是 submit_leave，缺少字段省略，由业务节点收集。
clarify 只用于意图或操作对象不明确，不用于明确请假目标的缺字段情况。
只输出最终结果，不输出思考过程。资料问答的每个事实句必须有引用，严格依据资料。
"""


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for part in iter(lambda: stream.read(8 * 1024**2), b""):
            h.update(part)
    return h.hexdigest()


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def write_rows(path, rows):
    Path(path).write_text("".join(canonical(row) + "\n" for row in rows), encoding="utf-8")


# Different wording templates are assigned to each split before sampling.
# Parameter variants of one wording template always stay in the same split.
FORMS = {
    "short_leave": [["我要办理一次休假", "我想发起请假流程"], ["准备申请休假"], ["我要请假", "我想请假"]],
    "full_leave": [["请申请{kind}，{start}到{end}，原因为{reason}", "提交休假：{kind}；{start}至{end}；{reason}"], ["替我准备{start}至{end}的{kind}申请，事由{reason}"], ["因{reason}，我打算从{start}休{kind}到{end}"]],
    "relative_leave": [["我明天请一天{kind}，原因{reason}", "明天需要休一天{kind}，用于{reason}"], ["请帮我登记明天的{kind}，只请一天，事由{reason}"], ["明日有{reason}，需要一天{kind}"]],
    "fill_type": [["类型是{kind}", "这次按{kind}办理"], ["假别填{kind}"], ["{kind}"]],
    "fill_dates": [["日期填{start}至{end}", "休假时间改为{start}到{end}"], ["开始{start}，结束{end}"], ["{start}到{end}"]],
    "fill_reason": [["事由填写{reason}", "请假原因就是{reason}"], ["这次主要为了{reason}"], ["{reason}"]],
    "modify_draft": [["现有请假草稿的原因改成{reason}", "保留类型日期，把草稿事由换为{reason}"], ["把未提交休假预案的理由调整为{reason}"], ["原定休假起止不变，只修改原因：{reason}"]],
    "confirm": [["同意执行当前这份草稿", "现有预览已核对，请正式办理"], ["我确认你当前准备的这一项"], ["确认"]],
    "abandon": [["放弃眼前这份未执行预案", "当前草稿不办了"], ["我不打算执行现在的草稿"], ["取消"]],
    "withdraw": [["撤销已提交的申请{app}", "把编号{app}的请假记录撤回"], ["我要取消已提交的{app}"], ["申请{app}不再需要，办理撤回"]],
    "approve": [["通过{app}，审批意见：{comment}", "批准编号{app}，意见填写{comment}"], ["对{app}给出通过决定，意见为{comment}"], ["{app}这份申请我同意，审批意见：{comment}"]],
    "mine": [["查一下我已经提交的休假记录", "列出本人请假单的状态"], ["我的请假单目前处理到哪一步了"], ["查询我的请假申请"]],
    "pending": [["列出等待我处理的审批单", "我现在还有哪些请假需要审批"], ["展示分配给我的待审批清单"], ["查看待审批申请"]],
    "policy": [["企业休假制度里有哪些假别", "病假办理要准备哪些材料"], ["公司年假申请遵循什么流程"], ["公司的年假制度是什么样子的"]],
    "identity": [["请说明你的身份和业务范围", "你是干什么的助手"], ["介绍你的名字和职责"], ["你叫什么名字"]],
    "ambiguous": [["帮我办一下那个", "处理一下那一项"], ["就做前面说的事情"], ["帮我操作那个东西"]],
    "no_pending": [["按当前方案执行吧", "我批准现在这个操作"], ["确认办理当前预览"], ["确认"]],
}


def intent_problem(split, family, template, template_index, variant):
    split_index = {"train": 0, "val": 1, "test": 2}[split]
    number = 1000 + split_index * 100 + template_index * 10 + variant
    today = date(2027, 3, 8) + timedelta(days=split_index * 31 + variant * 3)
    start = today + timedelta(days=14)
    values = dict(kind=["事假", "病假", "年假", "婚假"][variant % 4],
                  start=start.isoformat(), end=(start + timedelta(days=1)).isoformat(),
                  reason=["办理个人证件", "安排门诊复查", "处理家庭事务", "回乡探亲"][variant % 4],
                  app=f"leave_dst_{number}", comment="已完成工作交接")
    fields = {k: values[v] for k, v in [("leave_type", "kind"), ("start_date", "start"), ("end_date", "end"), ("reason", "reason")]}
    history, pending, accumulated = [], None, {}
    intent, info = "submit_leave", {}
    if family == "full_leave": info = fields
    elif family == "relative_leave":
        info = {**fields, "start_date": (today + timedelta(days=1)).isoformat(), "end_date": (today + timedelta(days=1)).isoformat()}
    elif family.startswith("fill_"):
        history = [{"role": "user", "content": "我要请假"}, {"role": "assistant", "content": "请提供请假类型、开始结束日期和原因。"}]
        if family == "fill_type": info = {"leave_type": values["kind"]}
        elif family == "fill_dates":
            accumulated = {"leave_type": values["kind"]}
            history += [{"role": "user", "content": values["kind"]}, {"role": "assistant", "content": "请提供日期和原因。"}]
            info = {k: v for k, v in fields.items() if k != "reason"}
        else:
            accumulated = {k: v for k, v in fields.items() if k != "reason"}
            history += [{"role": "user", "content": f"{values['kind']}，{values['start']}到{values['end']}"}, {"role": "assistant", "content": "请补充原因。"}]
            info = fields
    elif family in {"modify_draft", "confirm", "abandon"}:
        pending = {"action_type": "submit_leave", "draft": {**fields, "reason": "原始事由"}}
        if family == "modify_draft": info = fields
        else: intent = "confirm_action" if family == "confirm" else "cancel_action"
    elif family == "withdraw": intent, info = "delete_application", {"app_id": values["app"]}
    elif family == "approve": intent, info = "approve", {"app_id": values["app"], "decision": "通过", "comments": values["comment"]}
    elif family in {"mine", "pending", "policy", "identity", "ambiguous", "no_pending"}:
        intent = {"mine": "query_status", "pending": "query_pending", "policy": "policy_qa", "identity": "general_chat", "ambiguous": "clarify", "no_pending": "clarify"}[family]
    context = {"current_date": today.isoformat(), "history": history, "pending_action": pending}
    if accumulated: context["accumulated_extracted_info"] = accumulated
    prompt = (ROOT / "agent/app/workflows/intent_prompt.txt").read_text(encoding="utf-8")
    prompt += "\n给定上下文：\n" + json.dumps(context, ensure_ascii=False) + "\n用户输入：\n" + template.format(**values)
    group = f"distill/{split}/{family}/template-{template_index}"
    return {"id": f"{group}/{variant}", "group_id": group, "family": family, "mode": "intent_parse",
            "prompt": prompt, "gold": {"intent": intent, "extracted_info": info}, "split": split}


def rag_problem(split, family, variant):
    from agent.app.capabilities.retrieval.answer import build_prompt
    seed = {"train": 400, "val": 700, "test": 900}[split] + variant
    code, value, other = f"DST-{seed}", 20 + variant * 3, 61 + variant * 2
    fact = f"设备{code}的额定负载为{value}kg。"
    chunks = [{"chunk_id": f"{split}_{seed}#1", "doc_id": f"{split}_{seed}", "title": f"{code}参数表", "section": "额定负载", "version": "2027", "text": fact}]
    question = {"train": f"请按资料核实{code}的额定负载。", "val": f"{code}按参数表可承重多少？", "test": f"型号{code}规定的载重上限是多少？"}[split]
    gold = fact + "[1]"
    if family == "rag_time":
        fact = f"2024年，设备{code}的额定负载为{value}kg。"
        chunks[0].update(text=fact, version="2024")
        chunks.append({**chunks[0], "chunk_id": f"{split}_{seed}#2", "text": f"2025年，设备{code}的额定负载为{other}kg。", "version": "2025"})
        question = {"train": f"请只回答{code}在2024年的额定负载，不使用2025年的数值。",
                    "val": f"回填{code}的2024年载重标准，排除之后年份。",
                    "test": f"我要查{code}在2024年时能承重多少，不要拿新版代替。"}[split]
        gold = fact + "[1]"
    elif family == "rag_missing":
        question = {"train": f"{code}未来十年的实际维修支出总额是多少？",
                    "val": f"请核实{code}今后十年已经发生的维修费用合计。",
                    "test": f"能提供{code}未来十年的实际维修花费精确总数吗？"}[split]
        gold = REFUSAL
    return {"id": f"distill/{split}/{family}/{variant}", "group_id": f"distill/{split}/document-{seed}",
            "family": family, "mode": "oa_rag", "prompt": build_prompt(question, chunks),
            "gold": gold, "chunks": chunks, "fact": fact, "value": f"{value}kg", "split": split}


def validate(problem, output):
    output = output.strip()
    if problem["mode"] == "intent_parse":
        try: payload = json.loads(output)
        except (ValueError, TypeError): return False
        return type(payload) is dict and set(payload) == {"intent", "extracted_info"} and payload == problem["gold"]
    if problem["family"] == "rag_missing": return output == REFUSAL
    refs = {int(n) for n in re.findall(r"\[(\d+)\]", output)}
    if not refs or any(not 1 <= n <= len(problem["chunks"]) for n in refs): return False
    if problem["value"] not in output.replace(" ", ""): return False
    # Reject extra or wrong-year quantities, not just reward a keyword hit.
    content = re.sub(r"\[\d+\]", "", output)
    allowed_numbers = set(re.findall(r"\d+(?:\.\d+)?", problem["fact"]))
    if set(re.findall(r"\d+(?:\.\d+)?", content)) - allowed_numbers: return False
    if problem["family"] == "rag_time" and refs != {1}: return False
    def normalized(text):
        text = re.sub(r"[\s，,。；;：:、！？!?]", "", text)
        text = text.replace("设备", "")
        if problem["family"] == "rag_time":
            # The only admissible year was already checked above. Allow a
            # subject-before-year paraphrase of the exact same proposition.
            text = text.replace("在2024年", "").replace("2024年", "")
        for old in ["的额定负载为", "额定负载为", "的载重上限为", "的额定负载是", "的负载为"]:
            text = text.replace(old, "负载")
        return text
    # Conservative equivalence, not an unrestricted keyword-based accuracy metric.
    return normalized(content) in {normalized(problem["fact"]), normalized(problem["value"])}


def build(folder):
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "frozen_manifest.json").exists():
        raise FileExistsError("Dataset already frozen; use collect to resume labeling")
    splits = {}
    for index, split in enumerate(["train", "val", "test"]):
        rows = [intent_problem(split, family, template, t, v)
                for family, forms in FORMS.items() for t, template in enumerate(forms[index])
                for v in range(4 if split == "train" else 2)]
        rows += [rag_problem(split, family, v) for family in ["rag_lookup", "rag_time", "rag_missing"]
                 for v in range(12 if split == "train" else 6)]
        # Identical prompts with different intended states are never permitted.
        prompts = [row["prompt"] for row in rows]
        assert len(set(prompts)) == len(prompts), f"Duplicate prompts in {split}"
        write_rows(folder / f"problems_{split}.jsonl", rows)
        splits[split] = rows
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        assert not ({r["prompt"] for r in splits[a]} & {r["prompt"] for r in splits[b]}), "Prompt leakage"
        assert not ({r["group_id"] for r in splits[a]} & {r["group_id"] for r in splits[b]}), "Group leakage"
    # Replays only come from the old training split, never its validation/test.
    old = ROOT / "model/dataset/datasets/trainpilot_agent/v6"
    replay = read_rows(old / "train.jsonl")
    random.Random(20261204).shuffle(replay)
    replay = replay[:64]
    write_rows(folder / "replay_train.jsonl", replay)
    # Old regression panel remains untouched; exact JSON tasks have reliable gold.
    regression = [r for r in read_rows(old / "test.jsonl") if r["mode"] == "intent_parse"]
    write_rows(folder / "regression_test.jsonl", [{"id": r["id"], "group_id": r["group_id"], "family": "old_"+r["category"],
                "mode": "intent_parse", "prompt": r["messages"][0]["content"], "gold": r["expected"], "split": "regression"} for r in regression])
    manifest = {"seed": 20261204, "teacher_model": "glm-5.3", "scope": "output_distillation_without_tools",
                "split_frozen_before_teacher_calls": True, "counts": {s: len(r) for s, r in splits.items()},
                "replay_train": len(replay), "regression_test": len(regression),
                "checks": "wording templates grouped; synthetic document identities and exact prompts disjoint; old test excluded from training",
                "intent_prompt_sha256": digest(ROOT / "agent/app/workflows/intent_prompt.txt"),
                "files": {p.name: digest(p) for p in folder.glob("*.jsonl")}}
    (folder / "frozen_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False), flush=True)


def collect(folder, workers):
    import httpx
    from dotenv import dotenv_values
    values = dotenv_values(ROOT / "agent/.env.local")
    if values.get("OPENAI_MODEL") != "glm-5.3": raise ValueError("Teacher must be the verified GLM-5.3 configuration")
    endpoint, key = values["OPENAI_API_BASE"].rstrip("/") + "/chat/completions", values["OPENAI_API_KEY"]
    manifest = json.loads((folder / "frozen_manifest.json").read_text(encoding="utf-8"))
    for name, sha in manifest["files"].items():
        if digest(folder / name) != sha: raise ValueError("Frozen source changed: "+name)
    target = folder / "teacher_outputs.jsonl"
    saved = {r["id"]: r for r in read_rows(target)} if target.exists() else {}
    problems = [r for split in ["train", "val", "test"] for r in read_rows(folder / f"problems_{split}.jsonl")]
    for row in problems:
        if row["id"] in saved and "output" in saved[row["id"]]:
            item = saved[row["id"]]
            item["accepted"] = item.get("finish_reason") == "stop" and validate(row, item["output"])
    if target.exists(): write_rows(target, saved.values())

    def label(row):
        started = time.monotonic()
        try:
            with httpx.Client(trust_env=False, timeout=90) as client:
                response = client.post(endpoint, headers={"Authorization": "Bearer "+key}, json={
                    "model": "glm-5.3", "temperature": 0, "max_tokens": 2048,
                    "thinking": {"type": "enabled"}, "reasoning_effort": "low",
                    "messages": [{"role": "system", "content": TEACHER_RULES}, {"role": "user", "content": row["prompt"]}]})
                if response.status_code != 200:
                    return {"id": row["id"], "accepted": False, "error": f"http_{response.status_code}"}
                data = response.json(); choice = data["choices"][0]
                text = (choice["message"].get("content") or "").strip()
                if key in text: raise ValueError("credential_in_output")
                return {"id": row["id"], "split": row["split"], "model": data.get("model"), "output": text,
                        "finish_reason": choice.get("finish_reason"), "accepted": choice.get("finish_reason") == "stop" and validate(row, text),
                        "usage": data.get("usage", {}), "seconds": round(time.monotonic()-started, 2)}
        except Exception as exc:
            return {"id": row["id"], "accepted": False, "error": type(exc).__name__}

    pending = [r for r in problems if r["id"] not in saved]
    with target.open("a", encoding="utf-8") as stream, ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(label, r) for r in pending]
        for future in as_completed(futures):
            result = future.result(); saved[result["id"]] = result
            stream.write(canonical(result)+"\n"); stream.flush()
            if len(saved) % 20 == 0 or len(saved) == len(problems):
                print(json.dumps({"labeled": len(saved), "total": len(problems), "accepted": sum(r["accepted"] for r in saved.values())}), flush=True)
    for split in ["train", "val"]:
        accepted = [{"id": r["id"], "group_id": r["group_id"], "mode": r["mode"], "origin": "glm53_verified_output",
                     "messages": [{"role": "user", "content": r["prompt"]}, {"role": "assistant", "content": saved[r["id"]]["output"]}]}
                    for r in problems if r["split"] == split and saved[r["id"]]["accepted"]]
        if split == "train": accepted += read_rows(folder / "replay_train.jsonl")
        write_rows(folder / f"{split}.jsonl", accepted)
    # Heldout gold stays intact even when the teacher fails it.
    summary = {"teacher": "glm-5.3", "total_calls": len(saved), "token_usage": sum(r.get("usage", {}).get("total_tokens", 0) for r in saved.values()),
               "by_split": {split: {"total": sum(r["split"] == split for r in problems),
                           "passed": sum(r["split"] == split and saved[r["id"]]["accepted"] for r in problems)} for split in ["train", "val", "test"]},
               "training_rows": len(read_rows(folder / "train.jsonl")), "validation_rows": len(read_rows(folder / "val.jsonl")),
               "limitations": "Synthetic pilot; fact checks are programmatic, not a general semantic or end-to-end success metric.",
               "validator_source_sha256": digest(Path(__file__)),
               "outputs": {name: digest(folder/name) for name in ["train.jsonl", "val.jsonl", "teacher_outputs.jsonl"]}}
    (folder / "teacher_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["build", "collect"])
    parser.add_argument("--data-dir", type=Path, default=DEFAULT)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.action == "build": build(args.data_dir)
    else: collect(args.data_dir, args.workers)


if __name__ == "__main__":
    main()
