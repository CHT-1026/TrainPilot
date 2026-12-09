"""A bounded controller: model proposes, programs execute and verify real observations."""
import json
import hashlib
from pathlib import Path
import time
from uuid import uuid4
from jsonschema import ValidationError as JSONValidationError

from agent.app.domain.common.results import ToolResult
from .backend import validate_observation
from .catalog import available, validate_arguments
from .schema import Budget, Completed, Goal, Proposal, RunState
from .validation import resolve, validate_proposal
from .verification import assess, evidence, prepare_prerequisites


def source_hashes():
    folder = Path(__file__).resolve().parent
    project = folder.parents[2]
    shared = ["agent/app/services/leave_service.py", "agent/app/domain/leave/repository.py",
              "agent/app/capabilities/policy_engine.py", "agent/app/workflows/chat_nodes/leave.py",
              "agent/app/capabilities/retrieval/index_tools.py", "agent/app/capabilities/retrieval/corpus_tools.py"]
    paths = [*folder.glob("*.py"), *folder.glob("fixtures/*"), *(project / n for n in shared)]
    return {p.relative_to(project).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths if p.is_file()}


class PlanningEngine:
    def __init__(self, planner, backend, checkpoints, *, backend_label="runtime", private_endpoint_sha256=None, on_event=None):
        self.planner, self.backend, self.store = planner, backend, checkpoints
        self.backend_label = backend_label
        self.private_endpoint_sha256 = private_endpoint_sha256
        self.on_event = on_event

    def _check_data_scope(self):
        if self.planner.identity.get("mode") == "api" and self.backend.data_scope != "public_synthetic":
            endpoint = self.planner.identity.get("endpoint_sha256")
            if not endpoint or not self.private_endpoint_sha256 or endpoint != self.private_endpoint_sha256:
                raise PermissionError("M1_API_PLANNING_ONLY_ALLOWS_PUBLIC_SYNTHETIC_DATA_UNLESS_ENDPOINT_AUTHORIZED")

    def create(self, goal, actor, budget=None):
        self._check_data_scope()
        state = RunState(run_id=uuid4().hex, owner_id=actor.user_id, goal=goal,
                         budget=budget or Budget())
        state.feedback["backend"] = self.backend_label
        state.provenance = {"backend": self.backend_label, "data_scope": self.backend.data_scope,
            "planner": self.planner.identity,
            "authorized_private_endpoint_sha256": self.private_endpoint_sha256,
            "source_sha256": source_hashes()}
        state.missing_inputs = goal.missing_inputs()
        if state.missing_inputs:
            state.status = "waiting_input"
            state.feedback["question"] = "请补充：" + "、".join(state.missing_inputs)
        with self.store.lock(state.run_id):
            self.store.save(state)
        return state

    def update_inputs(self, run_id, actor, changes, *, expected_revision):
        with self.store.lock(run_id):
            state = self.store.load(run_id, actor.user_id)
            if state.goal.kind != "leave_preparation":
                raise ValueError("input_updates_only_supported_for_leave_preparation")
            if state.input_revision != expected_revision:
                raise ValueError("stale_input_revision")
            if not changes or set(changes) - set(type(state.goal.inputs).model_fields):
                raise ValueError("unknown_or_empty_input_update")
            payload = state.goal.model_dump()
            payload["inputs"].update(changes)
            state.goal = Goal.model_validate(payload)
            state.input_revision += 1
            # M1 tools cannot write. Recompute every artifact on user edits, retaining global budgets.
            state.completed.clear(); state.pending.clear(); state.in_flight = None; state.checks.clear()
            state.missing_inputs = state.goal.missing_inputs()
            state.status = "waiting_input" if state.missing_inputs else "ready"
            state.feedback = {"backend": self.backend_label, "code": "USER_INPUT_CHANGED"}
            self._event(state, "inputs_updated", input_revision=state.input_revision, fields=sorted(changes))
            self.store.save(state)
            return state

    def _event(self, state, kind, **data):
        event = {"seq": len(state.events) + 1, "kind": kind, "revision": state.revision, **data}
        state.events.append(event)
        if self.on_event:
            # Observability is best effort and cannot make a business tool fail or retry.
            try:
                public = {k: event[k] for k in ("seq", "kind", "revision", "code", "proposal") if k in event}
                if "step" in event:
                    public["step"] = {k: event["step"][k] for k in ("id", "tool")}
                if "observation" in event:
                    public["outcome"] = {k: event["observation"][k] for k in ("ok", "code")}
                self.on_event(public)
            except Exception:
                pass

    def _preconditions(self, state, step, arguments, actor):
        if step.tool == "read":
            known = {row["doc_id"] for r in state.completed.values()
                     for key in ("hits", "documents") for row in r.data.get(key, [])
                     if r.step.tool in {"search", "list"}}
            if arguments["doc_id"] not in known:
                raise ValueError("document_must_be_discovered_before_read")
        if step.tool in {"check_leave_conflicts", "prepare_leave_draft"}:
            values = state.goal.inputs.model_dump()
            if any(arguments[k] != values[k] for k in arguments):
                raise ValueError("arguments_must_match_user_inputs")
        if step.tool == "prepare_leave_draft":
            if not prepare_prerequisites(state):
                raise ValueError("draft_prerequisites_not_satisfied")
            if not self.backend.evidence_current(actor=actor, goal=state.goal, segments=evidence(state)):
                raise PermissionError("EVIDENCE_SCOPE_CHANGED")

    def check_compatibility(self, state):
        """Check before sending even the previous natural-language goal to a model."""
        self._check_data_scope()
        if state.provenance.get("backend") != self.backend_label:
            raise ValueError("checkpoint_backend_mismatch")
        if state.provenance.get("data_scope") != self.backend.data_scope:
            raise ValueError("checkpoint_data_scope_mismatch")
        if state.provenance.get("authorized_private_endpoint_sha256") != self.private_endpoint_sha256:
            raise ValueError("checkpoint_authorized_endpoint_mismatch")
        if state.provenance.get("planner") != self.planner.identity:
            raise ValueError("checkpoint_planner_mismatch")
        if state.provenance.get("source_sha256") != source_hashes():
            raise ValueError("checkpoint_code_changed_start_a_new_run")

    def advance(self, run_id, actor):
        self._check_data_scope()
        with self.store.lock(run_id):
            state = self.store.load(run_id, actor.user_id)
            self.check_compatibility(state)
            if state.status in {"waiting_input", "blocked", "budget_exhausted"}:
                return state
            if state.in_flight:
                self._event(state, "interrupted_read_only_step", step=state.in_flight.model_dump())
                state.in_flight = None
            last_tick = time.monotonic()

            def save():
                nonlocal last_tick
                now = time.monotonic()
                state.counters.active_seconds += now - last_tick
                last_tick = now
                self.store.save(state)

            def stop(status, code):
                state.status = status
                state.feedback = {"backend": self.backend_label, "code": code}
                self._event(state, status, code=code)
                save()

                return state

            state.status = "running"
            while True:
                save()
                if (state.counters.active_seconds > state.budget.max_active_seconds
                        or state.counters.reported_tokens > state.budget.max_reported_tokens):
                    return stop("budget_exhausted", "TIME_OR_TOKEN_BUDGET")
                state.checks = assess(state)
                if all(state.checks.values()):
                    if not self.backend.evidence_current(actor, state.goal, evidence(state)):
                        return stop("blocked", "EVIDENCE_SCOPE_CHANGED")
                    skipped = [s.id for s in state.pending]
                    state.pending.clear(); state.status = "completed"
                    state.feedback = {"backend": self.backend_label, "code": "GOAL_VERIFIED"}
                    self._event(state, "goal_verified", checks=state.checks, skipped_unneeded_steps=skipped)
                    save(); return state

                if not state.pending:
                    if state.counters.tool_calls >= state.budget.max_tool_calls:
                        return stop("budget_exhausted", "TOOL_BUDGET")
                    if (state.counters.planner_calls >= state.budget.max_planner_calls
                            or (state.counters.planner_calls and state.counters.replans >= state.budget.max_replans)):
                        return stop("budget_exhausted", "PLANNING_BUDGET")
                    if state.counters.planner_calls:
                        state.counters.replans += 1
                    state.counters.planner_calls += 1
                    save()  # Charge API attempts before sending, including interrupted attempts.
                    try:
                        reply = self.planner.propose(state.model_copy(deep=True), available(state.goal.kind),
                            timeout=max(0.1, state.budget.max_active_seconds - state.counters.active_seconds))
                        state.counters.reported_tokens += reply.reported_tokens
                        proposal = Proposal.model_validate(reply.proposal)
                        validate_proposal(proposal, state)
                    except Exception as exc:
                        state.counters.reported_tokens += getattr(exc, "reported_tokens", 0)
                        code = getattr(exc, "code", "INVALID_PLAN")
                        state.feedback = {"backend": self.backend_label, "code": code,
                                          "detail": str(exc)[:300] if code == "INVALID_PLAN" else type(exc).__name__}
                        self._event(state, "plan_rejected", feedback=state.feedback)
                        if not getattr(exc, "retryable", True):
                            state.status = "blocked"; save(); return state
                        continue
                    state.revision += 1
                    self._event(state, "plan_accepted", proposal=proposal.model_dump())
                    if proposal.needs_input:
                        state.status = "waiting_input"; state.missing_inputs = proposal.needs_input
                        state.feedback = {"backend": self.backend_label, "code": "NEEDS_USER_INPUT", "question": proposal.question}
                        save(); return state
                    state.pending = proposal.steps
                    save()
                    continue

                ready = next((s for s in state.pending if set(s.depends_on) <= set(state.completed)), None)
                if ready is None:
                    return stop("blocked", "NO_EXECUTABLE_STEP")
                try:
                    arguments = resolve(ready.arguments, state)
                    validate_arguments(ready.tool, arguments)
                    self._preconditions(state, ready, arguments, actor)
                except PermissionError:
                    return stop("blocked", "EVIDENCE_SCOPE_CHANGED")
                except (KeyError, IndexError, TypeError, ValueError, JSONValidationError) as exc:
                    state.feedback = {"backend": self.backend_label, "code": "STEP_PRECONDITION",
                                      "step": ready.model_dump(), "detail": str(exc)[:300]}
                    self._event(state, "step_rejected", feedback=state.feedback)
                    state.pending.clear()
                    continue
                if state.counters.tool_calls >= state.budget.max_tool_calls:
                    return stop("budget_exhausted", "TOOL_BUDGET")
                state.in_flight = ready
                state.counters.tool_calls += 1
                save()
                try:
                    result = self.backend.execute(ready.tool, arguments, actor, state.goal, state.input_revision)
                    if result.ok:
                        validate_observation(ready.tool, result.data, arguments, actor)
                except Exception as exc:
                    result = ToolResult.failure("INVALID_OBSERVATION", type(exc).__name__, retryable=True)
                state.in_flight = None
                self._event(state, "tool_result", step=ready.model_dump(), arguments=arguments,
                            observation=result.to_dict())
                if result.ok:
                    state.completed[ready.id] = Completed(step=ready, arguments=arguments, data=result.data)
                    state.pending = [s for s in state.pending if s.id != ready.id]
                    if ready.tool == "check_leave_conflicts" and result.data["clear"] is False:
                        state.status = "waiting_input"; state.missing_inputs = ["start_date", "end_date"]
                        state.pending.clear()
                        state.feedback = {"backend": self.backend_label, "code": "DATE_CONFLICT",
                                          "question": "当前日期与已有申请冲突，请提供新的开始和结束日期。"}
                        save(); return state
                else:
                    state.feedback = {"backend": self.backend_label, "code": result.code,
                                      "step": ready.model_dump(), "observation": result.to_dict()}
                    state.pending.clear()
                    if result.code == "DATE_CONFLICT":
                        state.status = "waiting_input"; state.missing_inputs = ["start_date", "end_date"]
                        state.feedback["question"] = "草稿生成前重新校验发现日期冲突，请修改日期。"
                        save(); return state
                    if not result.retryable:
                        state.status = "blocked"; save(); return state
                save()
