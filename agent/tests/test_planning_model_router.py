"""Adapter routing selects learned clients and charges both natural-goal requests."""
import unittest
from types import SimpleNamespace
from agent.app.planning.model_router import TaskRoutedPlanner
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
