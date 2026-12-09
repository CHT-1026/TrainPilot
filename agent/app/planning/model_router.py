"""Task-dependent adapters on one student base; no teacher or scripted-plan fallback."""
from .natural import GOAL_SYSTEM
from .planner import PlannerReply
import time
import hashlib


class TaskRoutedPlanner:
    def __init__(self, general, business):
        self.general,self.business=general,business
        self.records=[]

    @property
    def identity(self):
        return {"mode":self.general.identity["mode"],"model":"student-task-routed-planner",
                "endpoint_sha256":self.general.identity.get("endpoint_sha256"),
                "routing":"goal-kind-adapters-v1",
                "members":{"general":self.general.identity,"leave":self.business.identity}}

    def _call(self, client, method, *args, **kwargs):
        if hasattr(client,"records"):client.records=[]
        try:
            return getattr(client,method)(*args,**kwargs)
        finally:
            for record in getattr(client,"records",[]):
                self.records.append({"selected_model":client.identity,**record})

    def request_json(self, system, context, **kwargs):
        if system!=GOAL_SYSTEM:raise ValueError("router_only_interprets_goal_requests")
        active=context.get("active_goal") or {}
        if active.get("kind")=="leave_preparation":
            return self._call(self.business,"request_json",system,context,**kwargs)
        started=time.monotonic()
        first=self._call(self.general,"request_json",system,context,**kwargs)
        proposed=first.proposal.get("goal") or {}
        if first.proposal.get("action")=="start" and proposed.get("kind")=="leave_preparation":
            try:
                remaining=kwargs.get("timeout",90)-(time.monotonic()-started)
                if remaining<=0:
                    from .planner import PlannerFailure
                    raise PlannerFailure("GOAL_DEADLINE",reported_tokens=0,retryable=False)
                reply=self._call(self.business,"request_json",system,context,**{**kwargs,"timeout":remaining})
            except Exception as exc:
                if hasattr(exc,"reported_tokens"):exc.reported_tokens+=first.reported_tokens
                raise
            return PlannerReply(reply.proposal,first.reported_tokens+reply.reported_tokens)
        return first

    def propose(self, state, catalog, *, timeout):
        client=self.business if state.goal.kind=="leave_preparation" else self.general
        return self._call(client,"propose",state,catalog,timeout=timeout)


class GoalRoutedPlanner:
    """One student base with separate user-contract and fixed execution-plan adapters."""
    def __init__(self,goal,planning):self.goal,self.planning=goal,planning

    @property
    def identity(self):
        from .goal_protocol import GOAL_SYSTEM_V2
        return {"mode":self.planning.identity["mode"],"endpoint_sha256":self.planning.identity.get("endpoint_sha256"),
            "routing":"goal-contract-then-planning-v2","goal_protocol_sha256":hashlib.sha256(GOAL_SYSTEM_V2.encode()).hexdigest(),
            "members":{"goal":self.goal.identity,"planning":self.planning.identity}}

    def request_json(self,system,context,**kwargs):
        if system!=GOAL_SYSTEM:raise ValueError("goal_router_only_interprets_user_contracts")
        from .goal_protocol import GOAL_SYSTEM_V2
        return self.goal.request_json(GOAL_SYSTEM_V2,context,**kwargs)

    def propose(self,state,catalog,*,timeout):return self.planning.propose(state,catalog,timeout=timeout)

