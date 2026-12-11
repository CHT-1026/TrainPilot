"""Goal checks inspect executed observations, not model-written completion claims."""
from agent.app.capabilities.policy_engine import blocking_failures, validate_leave_draft


def evidence(state):
    rows = {}
    for record in state.completed.values():
        if record.step.tool == "read":
            for segment in record.data.get("segments", []):
                rows[(segment["doc_id"], segment["locator"])] = segment
    return list(rows.values())


def assess(state):
    rows = evidence(state)
    normalize = lambda text: "".join(text.lower().lstrip("#* ").split())
    titles={}
    for record in state.completed.values():
        for key in ("hits","documents","segments"):
            for item in record.data.get(key,[]):
                if item.get("title"):titles.setdefault(item["doc_id"],set()).add(normalize(item["title"]))
    # A read of a heading is real execution but is not evidence from the body.
    # Keep the original segments for citations/checkpoints; only acceptance excludes pure titles.
    rows=[s for s in rows if normalize(s["text"]) not in titles.get(s["doc_id"],set())]
    checks = {
        f"evidence_requirement_{i}": any(all(normalize(term) in normalize(s["text"])
                                            for term in terms) for s in rows)
        for i, terms in enumerate(state.goal.evidence_requirements)
    }
    checks["distinct_documents"] = len({s["doc_id"] for s in rows}) >= state.goal.min_documents
    if state.goal.kind == "leave_preparation":
        inputs = state.goal.inputs.model_dump()
        records = list(state.completed.values())
        checks["own_records_queried"] = any(r.step.tool == "my_leave_applications" for r in records)
        checks["dates_checked_without_conflict"] = any(
            r.step.tool == "check_leave_conflicts" and r.data.get("clear") is True
            and r.arguments == {k: inputs[k] for k in ("start_date", "end_date")}
            for r in records)
        checks["draft_fields_verified"] = False
        for r in records:
            if r.step.tool != "prepare_leave_draft":
                continue
            pending = r.data.get("pending_action") or {}; draft = pending.get("draft") or {}
            policy_checks, normalized = validate_leave_draft(draft)
            expected_days = normalized.get("working_days")
            checks["draft_fields_verified"] |= (
                pending.get("action_type") == "submit_leave" and bool(pending.get("action_id"))
                and pending.get("draft_version") == state.input_revision + 1
                and all(draft.get(k) == v for k, v in inputs.items())
                and not blocking_failures(policy_checks) and draft.get("working_days") == expected_days)
    # Check each compiled semantic obligation as well as the execution goal.
    # This catches dropped tasks at conversion/controller boundaries. It cannot
    # prove that the semantic model understood every implicit human request.
    for index, task in enumerate(state.provenance.get("semantic_contract", {}).get("tasks", [])):
        if task["kind"] == "leave":
            ok = state.goal.kind == "leave_preparation" and checks.get("draft_fields_verified", False)
        elif task["kind"] == "mine":
            ok = any(r.step.tool == "my_leave_applications" for r in state.completed.values())
        elif task["kind"] == "lookup":
            ok = all(any(all(normalize(term) in normalize(s["text"]) for term in terms) for s in rows)
                     for terms in task["topics"])
        else:
            ok = False
        checks[f"requested_task_{index}_{task['kind']}"] = ok
    return checks


def prepare_prerequisites(state):
    return all(value for name, value in assess(state).items() if name != "draft_fields_verified" and not name.endswith("_leave"))
