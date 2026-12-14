"""No GPU or private weights needed. Test tool provenance, rewards and token alignment."""
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from model.trainer import agentic_grpo as rl
from model.trainer import audit_agentic_grpo as audit
from model.trainer.qwen_grpo import group_advantages


def call(name, **arguments):
    return "<tool_call>" + json.dumps(dict(name=name, arguments=arguments)) + "</tool_call>"


def answer(task, evidence):
    return json.dumps(dict(status=task["expected_status"],
                           answer="".join(task["expected_clauses"]) + task["answer_suffix"],
                           citations=[dict(doc_id=d, locator=loc, quote=text)
                                      for (d, loc), text in evidence.items()]), ensure_ascii=False)


class ToolRewardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train, cls.test = rl.panels()
        cls.examples = {t["family"]: t for t in cls.test}

    def test_groups_have_no_train_test_leakage(self):
        self.assertEqual((len(self.train), len(self.test)), (40, 120))
        self.assertEqual(rl.panels(), (self.train, self.test))
        self.assertEqual(len(set(t["family"] for t in self.test)), 10)

    def test_tools_are_executed_in_separate_environments(self):
        t = self.examples["lookup"]
        a, b = rl.Episode(t), rl.Episode(t)
        d, loc = t["required_evidence"][0]
        a.apply(call("list"), True)
        self.assertIn(d, a.env.known_ids)
        self.assertFalse(a.env.delivered)
        a.apply(call("read", doc_id=d), True)
        b.apply(call("read", doc_id=d), True)
        self.assertIn((d, loc), a.env.delivered)
        self.assertNotIn((d, loc), b.env.delivered)
        for episode in a, b:
            episode.apply(answer(t, a.env.delivered), True)
        self.assertTrue(a.record()["passed"])
        self.assertEqual(b.record()["reward"], -.5)
        self.assertIn("invalid_call", b.record()["errors"])

    def test_undelivered_claim_and_partial_quote_fail(self):
        task = self.examples["lookup"]
        key = tuple(task["required_evidence"][0])
        for lookup in [False, True]:
            ep = rl.Episode(task)
            if lookup:
                ep.apply(call("search", query=task["expected_clauses"][0]), True)
            ep.apply(answer(task, {key: task["expected_clauses"][0][:2]}), True)
            self.assertFalse(ep.record()["passed"])
            self.assertIn("partial_quote" if lookup else "citation_not_delivered", ep.record()["errors"])

    def test_repeated_empty_search_cannot_earn_recovery(self):
        t = self.examples["empty_retry"]
        ep = rl.Episode(t)
        ep.apply(call("search", query="OLD-ffffffffffffffff"), True)
        ep.apply(call("search", query="OLD-ffffffffffffffff"), True)
        ep.apply(answer(t, {}), True)
        self.assertEqual(ep.record()["repeats"], 1)
        self.assertFalse(ep.record()["recovered"])
        self.assertLess(ep.record()["reward"], 0)

    def test_recovery_needs_final_fact_and_actual_observations(self):
        t = self.examples["empty_retry"]
        ep = rl.Episode(t)
        ep.apply(call("search", query="OLD-ffffffffffffffff"), True)
        ep.apply(call("list"), True)
        for d, _ in t["required_evidence"]:
            ep.apply(call("read", doc_id=d), True)
        self.assertFalse(ep.record()["passed"])
        ep.apply(answer(t, ep.env.delivered), True)
        self.assertTrue(ep.record()["recovered"])
        self.assertEqual(ep.record()["reward"], 1.)

    def test_wrong_year_and_wrong_page_fail(self):
        for name in ["time", "pagination"]:
            task = self.examples[name]
            ep = rl.Episode(task)
            doc_id = task["required_evidence"][0][0]
            doc = next(d for d in task["documents"] if d["doc_id"] == doc_id)
            offset = next(i for i, s in enumerate(doc["segments"]) if s not in task["expected_clauses"])
            ep.apply(call("list"), True)
            ep.apply(call("read", doc_id=doc_id, offset=offset, limit=1), True)
            ep.apply(answer(task, ep.env.delivered), True)
            self.assertFalse(ep.record()["passed"])
            self.assertEqual(ep.record()["coverage"], 0.)

    def test_fake_observation_mixed_and_truncated_output_never_execute(self):
        request = call("list")
        for text, stopped in [(request + "返回结果为成功", True), (request, False),
                              ('{"name":"list","arguments":{}}', True)]:
            ep = rl.Episode(self.examples["lookup"])
            ep.apply(text, stopped)
            self.assertFalse(ep.env.calls)
            self.assertFalse(ep.record()["passed"])

    def test_valid_answer_with_no_retrieval_fails_missing_task(self):
        t = self.examples["missing"]
        ep = rl.Episode(t)
        ep.apply(answer(t, {}), True)
        self.assertIn("no_actual_retrieval", ep.record()["errors"])

    def test_tool_budget_prevents_partial_parallel_execution(self):
        ep = rl.Episode(self.examples["pagination"])
        ep.apply(call("list") * (rl.CALLS + 1), True)
        self.assertFalse(ep.env.calls)
        self.assertEqual(ep.status, "call_limit")


class PolicyTests(unittest.TestCase):
    def test_no_gradient_on_prompts_results_and_padding(self):
        # Each prompt may include arbitrary historical assistant/tool observations.
        batch = [([2, 3, 4, 5], [6, 1]), ([3, 4], [1])]
        ids, attention, targets = rl.pack(batch, 0, "cpu")
        self.assertEqual(ids[:, 1:][targets].tolist(), [6, 1, 1])
        self.assertEqual(attention.sum().item(), 9)
        h = torch.randn(2, 6, 4, requires_grad=True)
        head = torch.nn.Linear(4, 8)
        model = SimpleNamespace(get_base_model=lambda: SimpleNamespace(
            model=lambda **kw: SimpleNamespace(last_hidden_state=h)), get_output_embeddings=lambda: head)
        logps = rl.selected_logps(model, ids, attention, targets)
        dense = head(h).log_softmax(-1)
        torch.testing.assert_close(logps, dense[[0, 0, 1], [3, 4, 1], [6, 1, 1]])
        logps.sum().backward()
        self.assertEqual(h.grad.abs().sum(-1).nonzero().tolist(), [[0, 3], [0, 4], [1, 1]])

    def test_flat_groups_skip_optimizer(self):
        rows = [dict(id=1, passed=False, reward=-.5)] * rl.GROUP
        self.assertEqual(group_advantages([-.5]*rl.GROUP).abs().sum().item(), 0)
        stats = rl.update(None, None, None, None, [None]*rl.GROUP, rows, 0)
        self.assertEqual((stats["active"], stats["flat"]), (0, 1))

    def test_mixed_task_group_rejected(self):
        rows = [dict(id=i, passed=False, reward=-.5) for i in range(rl.GROUP)]
        with self.assertRaises(ValueError):
            rl.update(None, None, None, None, [None]*rl.GROUP, rows, 0)

    def test_actual_tool_reply_is_in_next_prompt_only(self):
        task = rl.panels()[1][0]
        d, loc = task["required_evidence"][0]
        text = task["expected_clauses"][0]
        tok = SimpleNamespace(apply_chat_template=lambda msgs, **kw: [11] if len(msgs) == 2 else
                              [12] if msgs[-1]["role"] == "tool" and text in msgs[-1]["content"] else [])
        replies = [[([7, 1], [-1., -2.], call("search", query=text), True)],
                   [([8, 1], [-1., -3.], answer(task, {(d, loc): text}), True)]]
        with patch.object(rl, "decode", side_effect=replies):
            ep, = rl.collect(None, tok, [task], True)
        self.assertEqual([s[0] for s in ep.steps], [[11], [12]])
        self.assertTrue(ep.record()["passed"])


class AuditTests(unittest.TestCase):
    def test_terminal_reward_recomputed_and_tampered_observation_rejected(self):
        task = rl.panels()[1][0]
        ep = rl.Episode(task)
        text = task["expected_clauses"][0]
        outputs = [call("search", query=text)]
        ep.apply(outputs[0], True)
        outputs.append(answer(task, ep.env.delivered))
        ep.apply(outputs[1], True)
        row = dict(ep.record(), trace=ep.env.calls, outputs=outputs, turns=2)
        self.assertTrue(audit.replay(task, row)["passed"])
        with self.assertRaises(ValueError):
            audit.replay(task, dict(row, reward=2.))
        with self.assertRaises(ValueError):
            audit.replay(task, dict(row, sampled_logp=[[-.5]]))
        row["trace"][0]["result"]["hits"][0]["text"] = "未曾返回"
        with self.assertRaises(ValueError):
            audit.replay(task, row)

    def test_unnecessary_miss_not_counted_as_recovery(self):
        task = rl.panels()[1][0]
        ep = rl.Episode(task)
        outputs = [call("search", query=task["expected_clauses"][0]),
                   call("search", query="OLD-ffffffffffffffff"), call("search", query="负载")]
        for s in outputs:
            ep.apply(s, True)
        outputs.append(answer(task, ep.env.delivered))
        ep.apply(outputs[-1], True)
        row = dict(ep.record(), trace=ep.env.calls, outputs=outputs, turns=4)
        result = audit.replay(task, row)
        self.assertTrue(result["passed"])
        self.assertFalse(result["needs_recovery"])

    def test_pairwise_recovery_uses_shared_trigger_only(self):
        def row(i, miss, win):
            return dict(id=i, calls=2, needs_recovery=miss, passed=win)
        base = [row(0, True, False), row(1, True, True)]
        new = [row(0, True, True), row(1, False, True)]
        diff = audit.differences(base, new)
        self.assertEqual(diff["common_misses"], {"total": 1, "baseline": 0, "candidate": 1})
        with self.assertRaises(ValueError):
            audit.paired(base, list(reversed(new)))

    def test_net_zero_can_mask_consistent_losses(self):
        base = [dict(id=1, passed=True), dict(id=2, passed=False)]
        both = [dict(id=1, passed=False), dict(id=2, passed=True)]
        self.assertEqual(audit.paired(base, both)["delta"], 0)
        summary = audit.replicated_changes(base, both, both)
        self.assertEqual((summary["lost_both"], summary["gained_both"]), (1, 1))


if __name__ == "__main__":
    unittest.main()
