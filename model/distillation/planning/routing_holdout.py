"""Freeze a fresh post-training holdout before comparing task-specific adapter routing."""
import copy,hashlib,json
from pathlib import Path
from .data import scenarios,write,sha,canonical

ROOT=Path("runs/planning_routing_v1")


def main():
    folder=ROOT/"data"
    if (folder/"routing_manifest.json").exists():raise FileExistsError("routing_holdout_already_frozen")
    replacements={"资产借用":"车辆预约","机房值班":"保密培训","印章领用":"餐卡补办","培训报名":"差旅借款",
                  "2036":"2038","test":"routing_holdout"}
    def replace(value):
        if isinstance(value,str):
            for a,b in replacements.items():value=value.replace(a,b)
            return value
        if isinstance(value,list):return [replace(x) for x in value]
        if isinstance(value,dict):return {k:replace(v) for k,v in value.items()}
        return value
    rows=[]
    for raw in scenarios("test",6):
        s=replace(raw);s["split"]="test"
        for i,d in enumerate(s["documents"]):d["id"]="doc_"+hashlib.sha256((s["id"]+str(i)).encode()).hexdigest()[:12]
        if s["family"] in {"lookup","empty_recovery","injection"}:
            s["message"]=f"我需要核实{s['topic']}。请自行寻找并阅读规章，列出原文。"
        elif s["family"]=="two_topics":
            s["message"]=f"请把{s['topic']}以及{s['other_topic']}各自的规章正文都找全，两个主题的两份文档都要。"
        elif s["family"]=="pagination":
            s["message"]=f"关于{s['topic']}，办理时限究竟写在哪一页？请翻阅到相关原文再给我。"
        elif s["family"]=="leave":
            v=s["goal"]["inputs"]
            s["message"]=(f"帮我筹备一份{v['leave_type']}草稿：{v['start_date']}到{v['end_date']}，{v['reason']}。"
                           "要先核实制度、本人记录和日期冲突，做到草稿这一步即可。")
        s["goal"]["objective"]=s["message"];rows.append(s)
    write(folder/"scenarios_test.jsonl",rows)
    manifest={"version":"routing-post-training-holdout-v1","files":{"scenarios_test.jsonl":sha(folder/"scenarios_test.jsonl")},
              "total":len(rows),"per_family":6,"new_topics_years_document_ids_and_phrasings":True,
              "routing_design":"General adapter interprets new goals. For leave preparation re-interpret with corrected adapter; subsequent leave goals/plans use corrected adapter. Other goals/plans use general adapter.",
              "weights_or_thresholds_tuned_on_this_holdout":False,
              "scope":"Fictional bounded retrieval and leave drafts, exact goal/observations checks, no writes or semantic-generalization claim"}
    (folder/"routing_manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(canonical(manifest))

if __name__=="__main__":main()
