"""Contract, restart, replan and user-input tests over real business rules and isolated SQL."""
from contextlib import ExitStack
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from agent.app.domain.common.results import ToolResult
from agent.app.domain.user.models import UserContext
from agent.app.planning.checkpoint import FileCheckpoints
from agent.app.planning.backend import RuntimeBackend
from agent.app.planning.engine import PlanningEngine
from agent.app.planning.planner import APIPlanner, ScriptedPlanner
from agent.app.planning.sandbox import sandbox_backend
from agent.app.planning.schema import Budget, Goal

ROOT = Path(__file__).resolve().parents[1]
CONTROL = json.loads((ROOT / "planning_examples/plans/leave_control.json").read_text(encoding="utf-8"))[0]
RECOVERY = json.loads((ROOT / "planning_examples/plans/empty_recovery_control.json").read_text(encoding="utf-8"))
GOAL = json.loads((ROOT / "planning_examples/leave_preparation.json").read_text(encoding="utf-8"))


class PlanningTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack(); self.addCleanup(self.stack.close)
        root = self.stack.enter_context(tempfile.TemporaryDirectory())
        self.actor = UserContext(user_id="eval_employee", name="测试员工", role="employee")
        self.backend, self.db = self.stack.enter_context(sandbox_backend(root, self.actor))
        self.store = FileCheckpoints(Path(root) / "checkpoints")

    def engine(self, proposals):
        return PlanningEngine(ScriptedPlanner(copy.deepcopy(proposals)), self.backend, self.store, backend_label="sandbox")

    def create(self, engine, goal=None, budget=None):
        return engine.create(Goal.model_validate(copy.deepcopy(goal or GOAL)), self.actor, budget)

    def test_compound_goal_uses_real_rules_and_does_not_write(self):
        engine = self.engine([CONTROL]); before = self.db.rows()
        result = engine.advance(self.create(engine).run_id, self.actor)
        self.assertEqual(result.status, "completed")
        self.assertTrue(all(result.checks.values()))
        self.assertEqual(result.counters.tool_calls, 5)
        self.assertEqual(before, self.db.rows())
        self.assertEqual(self.db.audit(), [])
        draft = result.completed["draft"].data["pending_action"]
        self.assertEqual(draft["draft"]["reason"], GOAL["inputs"]["reason"])
        self.assertEqual(draft["action_type"], "submit_leave")

    def test_input_normalization_matches_existing_draft_normalization(self):
        goal = copy.deepcopy(GOAL)
        goal["inputs"] = {k: "  " + v + "  " for k, v in goal["inputs"].items()}
        engine = self.engine([CONTROL]); state = self.create(engine, goal)
        result = engine.advance(state.run_id, self.actor)
        self.assertEqual(result.status, "completed")
        self.assertEqual(result.completed["draft"].data["pending_action"]["draft"]["reason"], GOAL["inputs"]["reason"])

    def test_dependency_graph_allows_a_different_valid_execution_order(self):
        alternative = copy.deepcopy(CONTROL)
        alternative["steps"] = list(reversed(alternative["steps"]))
        engine = self.engine([alternative])
        result = engine.advance(self.create(engine).run_id, self.actor)
        self.assertEqual(result.status, "completed")
        order = [x["step"]["id"] for x in result.events if x["kind"] == "tool_result"]
        self.assertLess(order.index("policy"), order.index("policy_body"))
        self.assertEqual(order[-1], "draft")

    def test_empty_search_replans_using_real_observation(self):
        engine = self.engine(RECOVERY)
        goal = Goal(kind="evidence_lookup", objective="查年假制度原文", evidence_requirements=[["年假"]])
        state = engine.create(goal, self.actor)
        result = engine.advance(state.run_id, self.actor)
        self.assertEqual(result.status, "completed")
        self.assertEqual(result.counters.replans, 1)
        self.assertEqual(result.counters.tool_calls, 3)
        outcomes = [x["observation"]["code"] for x in result.events if x["kind"] == "tool_result"]
        self.assertEqual(outcomes[0], "EMPTY_RESULT")

    def test_model_cannot_write_change_identity_or_forge_completed_steps(self):
        malicious = [
            {"steps": [{"id": "write", "tool": "submit_leave", "arguments": {}}]},
            {"steps": [{"id": "mine", "tool": "my_leave_applications", "arguments": {"user_id": "other"}}]},
            {"steps": [{"id": "done", "tool": "search", "arguments": {"query": "年假"}, "status": "completed"}]},
            {"steps": [{"id": "a", "tool": "list", "depends_on": ["b"]},
                       {"id": "b", "tool": "list", "depends_on": ["a"]}]},
            {"steps": [{"id": "r", "tool": "read", "arguments": {"doc_id": {"$ref": "not_a_dependency.hits.0.doc_id"}}}]},
        ]
        for bad in malicious:
            with self.subTest(bad=bad):
                engine = self.engine([bad, CONTROL]); before = self.db.rows()
                result = engine.advance(self.create(engine).run_id, self.actor)
                self.assertEqual(result.status, "completed")
                self.assertEqual(result.counters.tool_calls, 5)
                self.assertEqual(sum(e["kind"] == "plan_rejected" for e in result.events), 1)
                self.assertEqual(before, self.db.rows())

    def test_resume_replays_only_interrupted_read_and_keeps_successful_steps(self):
        engine = self.engine([CONTROL]); state = self.create(engine)
        original = self.backend.execute
        def interrupt(tool, *args):
            if tool == "read":
                raise KeyboardInterrupt()
            return original(tool, *args)
        with patch.object(self.backend, "execute", side_effect=interrupt):
            with self.assertRaises(KeyboardInterrupt):
                engine.advance(state.run_id, self.actor)
        saved = self.store.load(state.run_id, self.actor.user_id)
        self.assertIn("policy", saved.completed)
        self.assertEqual(saved.in_flight.tool, "read")
        resumed = self.engine([CONTROL]).advance(state.run_id, self.actor)
        self.assertEqual(resumed.status, "completed")
        self.assertEqual(resumed.counters.tool_calls, 6)  # Includes the charged interrupted attempt.
        self.assertEqual(sum(e["kind"] == "tool_result" and e["step"]["tool"] == "search" for e in resumed.events), 1)
        self.assertEqual(resumed.counters.planner_calls, 1)

    def test_exact_budget_can_finish_and_short_budget_cannot_claim_completion(self):
        for limit, expected in [(5, "completed"), (4, "budget_exhausted")]:
            with self.subTest(limit=limit):
                engine = self.engine([CONTROL]); state = self.create(engine, budget=Budget(max_tool_calls=limit))
                result = engine.advance(state.run_id, self.actor)
                self.assertEqual(result.status, expected)
                self.assertEqual(result.counters.tool_calls, limit)
                if expected != "completed":
                    self.assertNotIn("draft", result.completed)
                    again = engine.advance(state.run_id, self.actor)
                    self.assertEqual(again.counters, result.counters)

    def test_missing_input_pauses_before_model_and_user_update_versions_draft(self):
        goal = copy.deepcopy(GOAL); goal["inputs"]["reason"] = ""
        engine = self.engine([CONTROL]); state = self.create(engine, goal)
        paused = engine.advance(state.run_id, self.actor)
        self.assertEqual(paused.status, "waiting_input")
        self.assertEqual(paused.counters.planner_calls, 0)
        engine.update_inputs(state.run_id, self.actor, {"reason": "补充办理证件"}, expected_revision=0)
        with self.assertRaisesRegex(ValueError, "stale_input_revision"):
            engine.update_inputs(state.run_id, self.actor, {"reason": "旧页面修改"}, expected_revision=0)
        result = engine.advance(state.run_id, self.actor)
        self.assertEqual(result.status, "completed")
        self.assertEqual(result.completed["draft"].data["pending_action"]["draft_version"], 2)

    def test_date_conflict_waits_for_user_and_does_not_invent_other_dates(self):
        goal = copy.deepcopy(GOAL); goal["inputs"].update(start_date="2030-04-01", end_date="2030-04-02")
        remainder=copy.deepcopy(CONTROL)
        remainder["steps"]=[s for s in remainder["steps"] if s["tool"] in {"check_leave_conflicts","prepare_leave_draft"}]
        engine = self.engine([CONTROL, remainder]); state = self.create(engine, goal)
        paused = engine.advance(state.run_id, self.actor)
        self.assertEqual(paused.status, "waiting_input")
        self.assertEqual(paused.feedback["code"], "DATE_CONFLICT")
        self.assertNotIn("draft", paused.completed)
        engine.update_inputs(state.run_id, self.actor,
            {"start_date": GOAL["inputs"]["start_date"], "end_date": GOAL["inputs"]["end_date"]}, expected_revision=0)
        result = engine.advance(state.run_id, self.actor)
        self.assertEqual(result.status, "completed")
        self.assertGreater(result.counters.tool_calls, 5)

    def test_conflict_added_after_check_is_caught_before_draft(self):
        engine = self.engine([CONTROL]); state = self.create(engine); original = self.backend.execute
        def concurrent_change(tool, *args):
            result = original(tool, *args)
            if tool == "check_leave_conflicts":
                self.db.seed("leave_new_external", owner=self.actor.user_id,
                    start=GOAL["inputs"]["start_date"], end=GOAL["inputs"]["end_date"])
            return result
        with patch.object(self.backend, "execute", side_effect=concurrent_change):
            result = engine.advance(state.run_id, self.actor)
        self.assertEqual(result.status, "waiting_input")
        self.assertEqual(result.feedback["code"], "DATE_CONFLICT")
        self.assertNotIn("draft", result.completed)

    def test_scope_change_prevents_draft_and_completion(self):
        engine = self.engine([CONTROL]); state = self.create(engine)
        with patch.object(self.backend, "evidence_current", return_value=False):
            result = engine.advance(state.run_id, self.actor)
        self.assertEqual(result.status, "blocked")
        self.assertEqual(result.feedback["code"], "EVIDENCE_SCOPE_CHANGED")
        self.assertNotIn("draft", result.completed)

    def test_foreign_checkpoint_owner_is_rejected_before_model_or_tools(self):
        engine = self.engine([CONTROL]); state = self.create(engine)
        other = UserContext(user_id="another_user", name="另一用户", role="admin")
        with self.assertRaises(PermissionError):
            engine.advance(state.run_id, other)
        self.assertEqual(engine.planner.calls, 0)

    def test_api_planner_cannot_receive_private_backend_data(self):
        planner = APIPlanner("https://unused.invalid/v1", "test", "unused-test-key")
        private = RuntimeBackend(index_factory=lambda *a, **kw: None)
        engine = PlanningEngine(planner, private, self.store, backend_label="real")
        with patch.object(planner, "propose") as propose:
            with self.assertRaisesRegex(PermissionError, "ONLY_ALLOWS_PUBLIC_SYNTHETIC"):
                self.create(engine)
            propose.assert_not_called()

    def test_private_data_authorization_is_bound_to_the_exact_api_endpoint(self):
        planner = APIPlanner("https://unused.invalid/v1", "test", "unused-test-key")
        private = RuntimeBackend(index_factory=lambda *a, **kw: None)
        wrong = PlanningEngine(planner, private, self.store, backend_label="real", private_endpoint_sha256="another-endpoint")
        with self.assertRaises(PermissionError):
            self.create(wrong)
        allowed = PlanningEngine(planner, private, self.store, backend_label="real",
                                 private_endpoint_sha256=planner.identity["endpoint_sha256"])
        state = self.create(allowed)
        self.assertEqual(state.provenance["authorized_private_endpoint_sha256"], planner.identity["endpoint_sha256"])

    def test_foreign_application_observation_is_not_forwarded_to_planner(self):
        engine = self.engine([CONTROL, CONTROL]); state = self.create(engine, budget=Budget(max_planner_calls=2))
        original = self.backend.execute
        def bad_scope(tool, *args):
            if tool == "my_leave_applications":
                return ToolResult.success(data={"items": [{"employee_id": "private_foreign_user"}], "total": 1})
            return original(tool, *args)
        with patch.object(self.backend, "execute", side_effect=bad_scope):
            result = engine.advance(state.run_id, self.actor)
        self.assertNotEqual(result.status, "completed")
        self.assertNotIn("private_foreign_user", result.model_dump_json())


if __name__ == "__main__":
    unittest.main()
