"""Natural goals and user edits over the same persistent, owner-bound controller."""
from .natural import NaturalGoalInterpreter,meter_goal_requests
from .schema import Budget
from .verification import evidence
import time


FIELD_LABELS = {"leave_type": "假别", "start_date": "开始日期", "end_date": "结束日期", "reason": "请假原因"}
RESUME_COMMANDS={"继续","请继续","重试","继续执行","继续刚才的任务","继续刚才的计划","恢复计划","恢复执行","断点继续","核验提交结果"}


def present(state):
    rows = evidence(state)
    drafts = [r.data for r in state.completed.values() if r.step.tool == "prepare_leave_draft"]
    summary = {"run_id": state.run_id, "status": state.status, "goal": state.goal.model_dump(),
               "checks": state.checks, "counters": state.counters.model_dump(),
               "input_revision": state.input_revision, "planner": state.provenance.get("planner", {}),
               "goal_interpretation_trace": state.provenance.get("goal_interpretations", []),
               "goal_contract_audit":state.provenance.get("compiled_user_contract"),
               "input_grounding_audit":state.provenance.get("input_grounding",[]),
               "steps": [{"id": r.step.id, "tool": r.step.tool, "status": "completed"}
                         for r in state.completed.values()],
               "plans": [{"revision": e["revision"], **e["proposal"]}
                         for e in state.events if e["kind"] == "plan_accepted"],
               "tool_results": [{"id": e["step"]["id"], "tool": e["step"]["tool"],
                                  "ok": e["observation"]["ok"], "code": e["observation"]["code"]}
                                 for e in state.events if e["kind"] == "tool_result"],
               "events": [{k: e[k] for k in ("seq", "kind", "revision", "code") if k in e}
                          for e in state.events],
               "draft": drafts[-1].get("pending_action", {}).get("draft") if drafts else None}
    summary["steps"]=[{**r.step.model_dump(),"status":"completed"} for r in state.completed.values()]
    if state.submission.phase=="prepared":
        summary["status"]="awaiting_confirmation"
        summary["confirmation"]={"token":state.submission.token,"draft_version":state.submission.draft_revision}
    if state.submission.phase=="verified":
        app=state.submission.receipt.get("data",{}).get("application",{})
        summary["database_terminal"]={k:app.get(k) for k in ["app_id","status","version","start_date","end_date"]}
        summary["submission_verified"]=True
    citations = [{"doc_id": r["doc_id"], "locator": r["locator"], "quote": r["text"]} for r in rows]
    if state.status == "completed":
        text = "已按计划完成资料读取" + ("和草稿准备。" if drafts else "。")
    elif state.status == "waiting_input":
        text = (state.feedback.get("question") if state.feedback.get("code") in {"DATE_CONFLICT", "NEEDS_USER_INPUT"}
                else "请补充：" + "、".join(FIELD_LABELS.get(k, k) for k in state.missing_inputs))
    else:
        text = "计划尚未完成，已保留执行记录。" + {
            "budget_exhausted": "本次执行已达到预算上限，请缩小目标后重新开始。",
            "blocked": "当前步骤未通过校验，请调整目标。"}.get(state.status, "")
        if state.feedback.get("code")=="INVALID_INPUT":
            failed=next((e.get("observation",{}) for e in reversed(state.events)
                         if e.get("kind")=="tool_result" and e.get("observation",{}).get("code")=="INVALID_INPUT"),{})
            if failed.get("message"):text="草稿未通过业务校验，尚未提交。\n"+failed["message"]
    if rows:
        text += "\n\n已读取的资料原文：\n" + "\n\n".join(
            f"[{i}] {r['doc_id']} · {r['locator']}\n{r['text'][:1400]}" for i, r in enumerate(rows[:6], 1))
    if drafts:
        text += "\n\n" + drafts[-1]["draft_text"]
    if rows:
        text += "\n\n以上为实际读取的片段；关键词检查通过不代表制度适用性已经核实。"
    if state.submission.phase=="prepared":text+="\n\n请核对当前草稿，点击下方“确认提交”。修改字段后需要确认新版本。"
    if state.submission.phase=="verified":text=state.submission.receipt.get("message") or "申请已提交并经数据库核验。"
    return {"planning_run_id": state.run_id, "planning_summary": summary,
            "task_result": text, "citations": citations, "grounded": bool(rows)}


class PlanningConversation:
    def __init__(self, engine, *, interpreter=None, budget=None):
        self.engine = engine
        self.interpreter = interpreter or NaturalGoalInterpreter(engine.planner,max_attempts=2)
        self.budget = budget or Budget()

    def turn(self, message, actor, run_id=None, *, today=None,confirmation=None,trace_id="",interpretation=None):
        self.engine._check_data_scope()
        state = self.engine.store.load(run_id, actor.user_id) if run_id else None
        if confirmation:
            if state is None:raise ValueError("NO_PENDING_PLAN")
            from .confirmation import ConfirmationCoordinator
            try:
                state=ConfirmationCoordinator(self.engine).confirm(state.run_id,actor,token=confirmation["token"],
                    expected_revision=confirmation["draft_version"],trace_id=trace_id)
            except ValueError as exc:
                if str(exc) not in {"STALE_CONFIRMATION","STALE_DRAFT"}:raise
                result=present(self.engine.store.load(state.run_id,actor.user_id))
                result["task_result"]="草稿已经更新，旧确认已失效。未执行此次提交，请核对最新草稿后确认。"
                return result
            if state.status=="ready":state=self.engine.advance(state.run_id,actor)
            return present(state)
        if state and state.submission.phase=="executing" and message.strip() in RESUME_COMMANDS:
            from .confirmation import ConfirmationCoordinator
            return present(ConfirmationCoordinator(self.engine).confirm(state.run_id,actor,token=state.submission.token,
                expected_revision=state.submission.draft_revision,trace_id=trace_id,resume=True))
        if state and state.submission.phase=="executing":
            if message.strip() in {"取消","取消计划","停止","不继续了"}:
                from .confirmation import ConfirmationCoordinator
                saved=ConfirmationCoordinator(self.engine).cancel(state.run_id,actor)
                result=present(saved)
                result["task_result"]=("已核验：申请此前已提交，停止后续计划；申请仍保留。" if saved.submission.phase=="verified"
                    else "已停止后续执行，数据库未查到已提交回执，不会重试此次提交。")
                result["planning_run_id"]="";return result
            result=present(state);result["task_result"]="上次确认的提交结果尚待核验。请发送“核验提交结果”或“取消”，再开始新的任务。";return result
        from agent.app.semantics.routing import explicit_confirmation
        if state and state.submission.phase=="prepared" and (message.strip()=="提交" or explicit_confirmation(message)):
            result=present(state);result["task_result"]="请核对当前草稿并点击下方“确认提交”，确认将绑定此草稿版本。";return result
        if state and interpretation is None and message.strip() in RESUME_COMMANDS:
            # A continuation is an explicit operation on an owner-bound run, not a new semantic goal.
            return present(self.engine.advance(state.run_id,actor))
        if state and interpretation is None and state.goal.kind=="leave_preparation":
            from .input_grounding import is_field_continuation,ground_leave_inputs,literal_slots
            literals,_=literal_slots(message,today=today,previous=state.goal.inputs.model_dump())
            if is_field_continuation(message) and literals:
                inputs,audit=ground_leave_inputs({},message,previous=state.goal.inputs.model_dump(),today=today)
                changes={k:v for k,v in inputs.items() if state.goal.inputs.model_dump()[k]!=v}
                if changes:
                    state=self.engine.update_inputs(state.run_id,actor,changes,expected_revision=state.input_revision)
                    with self.engine.store.lock(state.run_id):
                        state=self.engine.store.load(state.run_id,actor.user_id)
                        from .contracts import compile_user_goal
                        previous_contract=state.provenance.get('compiled_user_contract',{})
                        if previous_contract:
                            old_policy=previous_contract.get('compiled_evidence_requirements',[[""]])[0]
                            state.goal.evidence_requirements=[g for g in state.goal.evidence_requirements if g!=old_policy] or [[state.goal.inputs.leave_type or '请假']]
                        state.goal,contract_audit=compile_user_goal(state.goal,message,literal_repairs=False)
                        from .contracts import retain_semantic_documents
                        state.goal=retain_semantic_documents(state.goal,state.provenance)
                        state.missing_inputs=state.goal.missing_inputs();state.status="waiting_input" if state.missing_inputs else "ready"
                        state.provenance['compiled_user_contract']=contract_audit
                        state.provenance.setdefault('input_grounding',[]).append(audit)
                        self.engine.store.save(state)
                return present(self.engine.advance(state.run_id,actor))
        started = time.monotonic()
        if state:
            self.engine.check_compatibility(state)
            with self.engine.store.lock(state.run_id):
                state = self.engine.store.load(state.run_id, actor.user_id)
                if (state.counters.goal_calls >= state.budget.max_goal_calls
                        or state.counters.model_calls >= state.budget.max_model_calls
                        or state.counters.reported_tokens >= state.budget.max_reported_tokens
                        or state.counters.active_seconds >= state.budget.max_active_seconds):
                    raise ValueError("NATURAL_GOAL_BUDGET_EXHAUSTED_START_NEW_SESSION")
                state.counters.goal_calls += 1
                self.engine.store.save(state)
        goal_requests=0
        def debit():
            nonlocal goal_requests
            from .planner import PlannerFailure
            if state:
                with self.engine.store.lock(state.run_id):
                    saved=self.engine.store.load(state.run_id,actor.user_id)
                    if saved.counters.model_calls>=saved.budget.max_model_calls:
                        raise PlannerFailure("GLOBAL_MODEL_BUDGET",retryable=False)
                    saved.counters.model_calls+=1;saved.counters.goal_model_calls+=1
                    self.engine.store.save(saved)
            elif goal_requests>=self.budget.max_model_calls:
                raise PlannerFailure("GLOBAL_MODEL_BUDGET",retryable=False)
            goal_requests+=1
        try:
            if interpretation is not None:
                from .natural import GoalDecision
                decision=GoalDecision.model_validate(interpretation["decision"])
                usage=interpretation["usage"]
                requests=int(usage["requests"])
                if requests not in {1,2}:raise ValueError("INVALID_SEMANTIC_REQUEST_COUNT")
                for _ in range(requests):debit()
                used=int(usage["reported_tokens"])
                if used<0:raise ValueError("INVALID_SEMANTIC_TOKEN_COUNT")
                if decision.action in {"update","continue"} and state is None:raise ValueError("NO_ACTIVE_GOAL")
                if decision.goal:decision.goal.objective=message
            else:
                with meter_goal_requests(getattr(self.interpreter,"client",None),debit):
                    decision, used = self.interpreter.interpret(message, state.goal if state else None, today=today)
        except Exception as exc:
            if state:
                with self.engine.store.lock(state.run_id):
                    saved = self.engine.store.load(state.run_id, actor.user_id)
                    saved.counters.active_seconds += time.monotonic() - started
                    saved.counters.reported_tokens += getattr(exc, "reported_tokens", 0)
                    self.engine.store.save(saved)
            raise
        if state and decision.action != "start":
            with self.engine.store.lock(state.run_id):
                state = self.engine.store.load(state.run_id, actor.user_id)
                state.counters.reported_tokens += used
                state.counters.active_seconds += time.monotonic() - started
                self.engine.store.save(state)
        if decision.action == "cancel":
            if state:
                from .confirmation import ConfirmationCoordinator
                state=ConfirmationCoordinator(self.engine).cancel(state.run_id,actor)
            return {"planning_run_id": "", "planning_summary": {"status": "cancelled"},
                    "task_result": "已停止当前计划。"+("已提交的申请仍保留。" if state and state.submission.phase=="verified" else "未执行新的申请提交。"), "citations": [], "grounded": False}
        if decision.action == "unsupported":
            return {"planning_run_id": run_id or "", "planning_summary": {"status": "unsupported"},
                    "task_result": decision.question or "规划目前支持资料读取和本人请假草稿准备。",
                    "citations": [], "grounded": False}
        if decision.action == "start":
            from .contracts import compile_user_goal
            if decision.goal.kind=="leave_preparation":
                from .input_grounding import ground_leave_inputs
                from .schema import LeaveInputs
                fields,grounding_audit=ground_leave_inputs(decision.goal.inputs.model_dump(),message,today=today)
                decision.goal.inputs=LeaveInputs.model_validate(fields)
            else:grounding_audit=None
            goal,contract_audit=compile_user_goal(decision.goal,message,literal_repairs=False)
            state = self.engine.create(goal, actor, self.budget.model_copy(deep=True))
        elif decision.action == "update":
            from .input_grounding import ground_leave_inputs
            fields,grounding_audit=ground_leave_inputs(decision.changes,message,previous=state.goal.inputs.model_dump(),today=today)
            changes={k:v for k,v in fields.items() if state.goal.inputs.model_dump()[k]!=v}
            if not changes:return present(state)
            state = self.engine.update_inputs(state.run_id, actor, changes,
                                              expected_revision=state.input_revision)
            from .contracts import compile_user_goal
            # Rebind a changed leave type to its policy requirement without treating dates/reason as documents.
            with self.engine.store.lock(state.run_id):
                state=self.engine.store.load(state.run_id,actor.user_id)
                previous=state.provenance.get("compiled_user_contract",{})
                if previous:
                    old_policy=previous.get("compiled_evidence_requirements",[[""]])[0]
                    state.goal.evidence_requirements=[g for g in state.goal.evidence_requirements if g!=old_policy] or [[state.goal.inputs.leave_type or "请假"]]
                state.goal,contract_audit=compile_user_goal(state.goal,message,literal_repairs=False)
                from .contracts import retain_semantic_documents
                state.goal=retain_semantic_documents(state.goal,state.provenance)
                state.missing_inputs=state.goal.missing_inputs()
                state.status="waiting_input" if state.missing_inputs else "ready"
                state.provenance["compiled_user_contract"]=contract_audit
                if interpretation is not None and set(changes)=={"reason"}:
                    from .verification import prepare_prerequisites
                    if prepare_prerequisites(state):
                        from .schema import Proposal,Step
                        from .validation import validate_proposal
                        dependencies=[key for key,row in state.completed.items() if row.step.tool in {"read","my_leave_applications","check_leave_conflicts"}]
                        step=Step(id=f"refresh_draft_r{state.input_revision}",tool="prepare_leave_draft",
                            arguments={key:{"$input":key} for key in ("leave_type","start_date","end_date","reason")},depends_on=dependencies)
                        proposal=Proposal(steps=[step]);validate_proposal(proposal,state)
                        state.pending=proposal.steps
                        self.engine._event(state,"controller_reason_refresh",proposal=proposal.model_dump(),
                            basis="Only reason changed; existing policy, own-record and date checks remain valid. No model proposal or submission.")
                self.engine.store.save(state)
        # New goals get their own budget. Updates and continuations retain the existing counters.
        if decision.action == "start":
            with self.engine.store.lock(state.run_id):
                state = self.engine.store.load(state.run_id, actor.user_id)
                state.counters.reported_tokens += used
                state.counters.active_seconds += time.monotonic() - started
                state.counters.goal_calls = 1
                state.counters.model_calls=goal_requests
                state.counters.goal_model_calls=goal_requests
                state.provenance["natural_goal_policy"]={"max_attempts":2 if interpretation is not None else getattr(self.interpreter,"max_attempts",1)}
                state.provenance["goal_interpretations"]=[interpretation["usage"].get("attempts",[]) if interpretation is not None else getattr(self.interpreter,"last_trace",[])]
                if interpretation is not None:
                    import hashlib
                    from agent.app.semantics.protocol import SEMANTIC_SYSTEM
                    state.provenance["semantic_contract"]={"tasks":interpretation["tasks"],
                        "original_message_sha256":hashlib.sha256(message.encode()).hexdigest(),
                        "protocol_sha256":hashlib.sha256(SEMANTIC_SYSTEM.encode()).hexdigest(),
                        "interpretation_source":interpretation["usage"].get("source","model"),
                        "attempts":interpretation["usage"].get("attempts",[])}
                if contract_audit:state.provenance["compiled_user_contract"]=contract_audit
                if grounding_audit:state.provenance.setdefault('input_grounding',[]).append(grounding_audit)
                self.engine.store.save(state)
        elif interpretation is not None or hasattr(self.interpreter,"last_trace"):
            with self.engine.store.lock(state.run_id):
                state=self.engine.store.load(state.run_id,actor.user_id)
                state.provenance.setdefault("goal_interpretations",[]).append(interpretation["usage"].get("attempts",[]) if interpretation is not None else self.interpreter.last_trace)
                self.engine.store.save(state)
        state = self.engine.advance(state.run_id, actor)
        return present(state)

