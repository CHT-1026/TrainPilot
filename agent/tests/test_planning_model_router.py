"""Adapter routing selects learned clients and charges both natural-goal requests."""
import unittest
from types import SimpleNamespace
from agent.app.planning.model_router import TaskRoutedPlanner,GoalRoutedPlanner
from agent.app.planning.natural import GOAL_SYSTEM
from agent.app.planning.planner import PlannerReply,PlannerFailure


class Client:
    def __init__(self,name,kind):self.name=name;self.kind=kind;self.calls=[];self.records=[]
    @property
    def identity(self):return {"mode":"local_student","model":self.name}
    def request_json(self,system,context,**kwargs):
        self.calls.append("goal");return PlannerReply({"action":"start","goal":{"kind":self.kind}},7)
    def propose(self,state,catalog,**kwargs):
        self.calls.append("plan");return PlannerReply({"steps":[]},11)


class PlanningModelRouterTests(unittest.TestCase):
    def test_goal_contract_and_plan_use_different_fixed_student_roles(self):
        from agent.app.planning.goal_protocol import GOAL_SYSTEM_V2
        goal=Client("goal","leave_preparation");planning=Client("planning","evidence_lookup")
        def interpret(system,context,**kwargs):
            self.assertEqual(system,GOAL_SYSTEM_V2);goal.calls.append("goal")
            return PlannerReply({"action":"continue"},5)
        goal.request_json=interpret;router=GoalRoutedPlanner(goal,planning)
        self.assertEqual(router.request_json(GOAL_SYSTEM,{},timeout=1).reported_tokens,5)
        self.assertEqual(router.propose(None,{},timeout=1).reported_tokens,11)
        self.assertEqual(goal.calls,["goal"]);self.assertEqual(planning.calls,["plan"])
        with self.assertRaises(ValueError):router.request_json("unrecognized",{},timeout=1)
    def test_failed_goal_role_never_falls_back_to_the_planning_role(self):
        goal=Client("goal","leave_preparation");planning=Client("planning","evidence_lookup")
        def fail(*a,**k):raise PlannerFailure("PLANNER_INVALID_JSON",reported_tokens=9)
        goal.request_json=fail;router=GoalRoutedPlanner(goal,planning)
        with self.assertRaises(PlannerFailure) as cm:router.request_json(GOAL_SYSTEM,{},timeout=1)
        self.assertEqual(cm.exception.reported_tokens,9);self.assertEqual(planning.calls,[])
    def test_new_leave_goal_is_reinterpreted_and_both_requests_are_charged(self):
        general=Client("general","leave_preparation");business=Client("business","leave_preparation")
        router=TaskRoutedPlanner(general,business)
        result=router.request_json(GOAL_SYSTEM,{"active_goal":None},timeout=1)
        self.assertEqual(result.reported_tokens,14)
        self.assertEqual(general.calls,["goal"]);self.assertEqual(business.calls,["goal"])
        router.propose(SimpleNamespace(goal=SimpleNamespace(kind="leave_preparation")),{},timeout=1)
        self.assertEqual(business.calls,["goal","plan"])

    def test_retrieval_stays_on_general_and_existing_leave_goes_directly_to_business(self):
        general=Client("general","evidence_lookup");business=Client("business","leave_preparation")
        router=TaskRoutedPlanner(general,business)
        router.request_json(GOAL_SYSTEM,{"active_goal":None},timeout=1)
        self.assertEqual(business.calls,[])
        router.request_json(GOAL_SYSTEM,{"active_goal":{"kind":"leave_preparation"}},timeout=1)
        self.assertEqual(general.calls,["goal"]);self.assertEqual(business.calls,["goal"])

    def test_business_failure_does_not_fall_back_or_erase_first_request_cost(self):
        general=Client("general","leave_preparation");business=Client("business","leave_preparation")
        def failed(*a,**k):raise PlannerFailure("PLANNER_INVALID_JSON",reported_tokens=5)
        business.request_json=failed;router=TaskRoutedPlanner(general,business)
        with self.assertRaises(PlannerFailure) as cm:router.request_json(GOAL_SYSTEM,{"active_goal":None},timeout=1)
        self.assertEqual(cm.exception.reported_tokens,12)
        self.assertEqual(general.calls,["goal"])
