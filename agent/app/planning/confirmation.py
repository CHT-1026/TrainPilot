"""Durable user confirmation, idempotent business execution and independent SQL readback."""
from datetime import datetime,timezone
import hashlib,json,secrets

from .schema import Submission
from .verification import assess,evidence
from .invalidation import invalidate


def draft_digest(owner,fields):
    return hashlib.sha256(json.dumps([owner,fields],sort_keys=True,ensure_ascii=False,separators=(",",":"),default=str).encode()).hexdigest()


class ConfirmationCoordinator:
    def __init__(self,engine):self.engine=engine

    def cancel(self,run_id,actor):
        """Reconcile an already committed write by reading; never retry a cancelled write."""
        engine=self.engine
        with engine.store.lock(run_id):
            state=engine.store.load(run_id,actor.user_id);engine.check_compatibility(state)
            action=state.submission
            if action.phase in {"executing","verified"}:
                cached=engine.backend.submission_receipt(actor,action.action_id)
                if cached and engine.backend.verify_submission(actor,cached,action.fields,action.action_id):
                    action.receipt=cached;action.phase="verified";state.status="completed"
                    engine._event(state,"cancel_reconciled_committed_submission")
                    engine.store.save(state);return state
                if action.phase=="verified":raise ValueError("VERIFIED_RECEIPT_MISSING")
            action.phase="cancelled";action.token="";state.pending=[];state.in_flight=None;state.status="cancelled"
            state.feedback={"code":"USER_CANCELLED"};engine._event(state,"user_cancelled")
            engine.store.save(state);return state

    def issue(self,state):
        records=[r for r in state.completed.values() if r.step.tool=="prepare_leave_draft"]
        if not records:return
        fields=records[-1].data["pending_action"]["draft"]
        digest=draft_digest(state.owner_id,fields);revision=state.input_revision+1
        old=state.submission
        if old.phase=="prepared" and old.draft_sha256==digest and old.draft_revision==revision:return
        token=secrets.token_hex(24)
        state.submission=Submission(phase="prepared",token=token,draft_revision=revision,
            draft_sha256=digest,action_id=f"plan_{state.run_id}_{revision}_{token[:12]}",fields=fields)
        self.engine._event(state,"confirmation_required",draft_revision=revision,draft_sha256=digest)

    def confirm(self,run_id,actor,*,token,expected_revision,trace_id="",resume=False):
        engine=self.engine
        with engine.store.lock(run_id):
            state=engine.store.load(run_id,actor.user_id);engine.check_compatibility(state)
            if not engine.enable_submission or not state.provenance.get("submission_enabled"):
                raise PermissionError("SUBMISSION_DISABLED")
            action=state.submission
            if not secrets.compare_digest(action.token,token or "") or not action.token or action.draft_revision!=expected_revision:
                raise ValueError("STALE_CONFIRMATION")
            if action.draft_revision!=state.input_revision+1 or action.draft_sha256!=draft_digest(actor.user_id,action.fields):
                raise ValueError("STALE_DRAFT")
            if any(action.fields.get(k)!=v for k,v in state.goal.inputs.model_dump().items()):raise ValueError("DRAFT_INPUT_MISMATCH")
            # Recover a committed transaction without issuing another write after process interruption.
            cached=engine.backend.submission_receipt(actor,action.action_id)
            if cached:
                recovered=action.phase=="executing"
                if not engine.backend.verify_submission(actor,cached,action.fields,action.action_id):
                    state.status="blocked";state.feedback={"code":"DATABASE_RECEIPT_MISMATCH"}
                else:
                    action.receipt=cached;action.phase="verified";state.status="completed"
                    state.feedback={"code":"SUBMISSION_VERIFIED"}
                    engine._event(state,"database_terminal_verified",recovered=recovered)
                engine.store.save(state);return state
            if action.phase=="verified":raise ValueError("VERIFIED_RECEIPT_MISSING")
            if resume and (action.phase!="executing" or not action.confirmed_at):raise ValueError("NO_DURABLE_CONFIRMATION")
            if not all(assess(state).values()) or not engine.backend.evidence_current(actor,state.goal,evidence(state)):
                state.status="blocked";state.feedback={"code":"CONFIRMATION_PRECONDITIONS_CHANGED"}
                state.submission=Submission();engine.store.save(state);return state
            fingerprint=engine.backend.business_fingerprint(actor)
            if fingerprint!=state.provenance.get("business_fingerprint"):
                removed=invalidate(state,business=True);state.status="ready"
                state.provenance["business_fingerprint"]=fingerprint
                state.feedback={"code":"BUSINESS_CHANGED_RECONFIRM"}
                engine._event(state,"business_artifacts_invalidated",removed=removed)
                engine.store.save(state);return state
            action.phase="executing";action.confirmed_at=action.confirmed_at or datetime.now(timezone.utc).isoformat()
            engine._event(state,"user_confirmation_accepted",draft_revision=expected_revision)
            engine.store.save(state)  # Durable authorization precedes the idempotent transaction.
            result=engine.backend.submit_confirmed(actor,action.fields,action.action_id,trace_id=trace_id)
            if result.ok and engine.backend.verify_submission(actor,result.to_dict(),action.fields,action.action_id):
                action.receipt=result.to_dict();action.phase="verified";state.status="completed"
                state.feedback={"code":"SUBMISSION_VERIFIED"}
                engine._event(state,"database_terminal_verified",recovered=False)
            elif result.code=="CONFLICT":
                removed=invalidate(state,business=True);state.status="waiting_input"
                state.missing_inputs=["start_date","end_date"]
                state.feedback={"code":"DATE_CONFLICT","question":"确认时发现日期冲突，请提供新的日期并重新确认。"}
                engine._event(state,"confirmation_conflict",removed=removed)
            else:
                action.receipt=result.to_dict()
                action.phase="executing" if result.retryable or result.ok else "failed"
                state.status="blocked";state.feedback={"code":"SUBMISSION_UNVERIFIED" if result.ok else result.code}
                engine._event(state,"submission_not_verified",code=state.feedback["code"])
            engine.store.save(state);return state
