"""Audit counts and limitations without treating synthetic prompts as independent users."""
import hashlib
import json

from agent.app.capabilities.policy_engine import blocking_failures,validate_leave_draft
from agent.app.semantics.schema import SemanticDecision
from .data import ROOT,canonical,write


def main():
    manifest=json.loads((ROOT/"data/manifest.json").read_text(encoding="utf-8"))
    split_rows={};prompts={};utterances={};groups={};contexts={}
    for split in ("train","val","test"):
        path=ROOT/f"data/{split}.jsonl"
        assert hashlib.sha256(path.read_bytes()).hexdigest()==manifest["sha256"][split]
        rows=[json.loads(s) for s in path.read_text(encoding="utf-8").splitlines()]
        for row in rows:SemanticDecision.model_validate(row["gold"])
        split_rows[split]=rows;groups[split]={r["group_id"] for r in rows}
        prompts[split]={canonical(r["context"]) for r in rows}
        utterances[split]={r["context"]["message"] for r in rows}
        prepared=[r for r in rows if r["context"]["active_task"] and r["context"]["active_task"].get("confirmation")]
        impossible=[r["id"] for r in prepared if blocking_failures(validate_leave_draft(r["context"]["active_task"]["slots"])[0])]
        contexts[split]={"rows":len(rows),"unique_full_contexts":len(prompts[split]),"unique_user_utterances":len(utterances[split]),
                         "prepared_contexts":len(prepared),"prepared_contexts_incompatible_with_current_business_policy":len(impossible)}
    assert not groups["train"]&groups["val"] and not groups["train"]&groups["test"] and not groups["val"]&groups["test"]
    assert not prompts["train"]&prompts["val"] and not prompts["train"]&prompts["test"] and not prompts["val"]&prompts["test"]
    accepted=[json.loads(s) for s in (ROOT/"data/teacher_accepted.jsonl").read_text(encoding="utf-8").splitlines()]
    assert all(r["group_id"] in groups["train"] for r in accepted)
    report={"splits":contexts,"group_and_full_prompt_overlap":0,
            "train_test_shared_user_utterance_count":len(utterances["train"]&utterances["test"]),
            "teacher_augmented_train_rows":len(accepted),"effective_training_rows":len(split_rows["train"])+len(accepted),
            "teacher_rows_all_from_training_groups":True,
            "limitations":["Synthetic templates and contextual variants are correlated; row count is not a count of independent real user conversations.",
                          "Some supplied prepared-task snapshots include unsupported leave types or weekend-only dates. They are semantic-context tests, not valid production DB states.",
                          "Integration selection independently excludes impossible already-prepared snapshots using program policy; whole 1280 semantic test remains unchanged.",
                          "Teacher verifies paraphrase consistency with provided gold; it is not independent human semantic annotation.",
                          "Shared short utterances such as confirm/cancel are intentional: their interpretation depends on active task and prior question."]}
    (ROOT/"data_audit.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False))


if __name__=="__main__":main()
