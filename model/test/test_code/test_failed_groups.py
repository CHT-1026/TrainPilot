"""Regression tests for all-failed GRPO and verified teacher supervision."""
from collections import Counter
from copy import deepcopy
import json
import unittest

from model.trainer import agentic_grpo as rl
from model.trainer import audit_agentic_grpo as audit
from model.trainer import failure_sft, failure_teacher
from model.trainer.compare_failed_groups import change_stage, verify_updates
from model.trainer.qwen_grpo import group_advantages


def call(name, **args):
    return "<tool_call>" + json.dumps(dict(name=name, arguments=args)) + "</tool_call>"


def sample():
    task = rl.panels()[0][0]
    all_docs = [call("list")] + [call("read", doc_id=d) for d, _ in task["required_evidence"]]
    outputs = [all_docs + ["{}"], ["bad"], ["bad"], ["bad"]]
    rows = []
    for turns in outputs:
        ep = rl.Episode(task)
        for turn in turns:
            ep.apply(turn, True)
        rows.append(dict(ep.record(), outputs=turns, trace=ep.env.calls))
    return task, rows


class FailedGroupTests(unittest.TestCase):
    def test_only_positive_bad_last_turn_in_a_failed_group_is_capped(self):
        original = [1., -.25, .4]
        out = rl.control_failed_group(original, [1, 0, -1], True, "cap_last")
        self.assertEqual(out, [1., -.25, 0.])
        self.assertEqual(original[-1], .4)
        for args in [(False, -1, "cap_last"), (True, 1, "cap_last"), (True, 0, "cap_last"), (True, -1, "step")]:
            failed, signal, mode = args
            self.assertEqual(rl.control_failed_group(original, [1, 0, signal], failed, mode), original)
        self.assertEqual(rl.control_failed_group([-.1], [-1], True, "cap_last"), [-.1])

    def test_skipping_keeps_flat_and_nonflat_diagnostics_separate(self):
        task, rows = sample()
        self.assertEqual(len(set(r["reward"] for r in rows)), 2)
        info = rl.update(None, None, None, None, [None]*4, rows, 0, "skip_failed")
        self.assertEqual((info["active"], info["flat"], info["skipped_nonflat"]), (0, 0, 1))
        stats = Counter()
        audit.verify_credit(task, rows, "skip_failed", stats)
        self.assertEqual(stats["skipped_nonflat"], 1)
        audit.verify_credit(task, [rows[-1]]*4, "skip_failed", stats)
        self.assertEqual(stats["flat_failed_groups"], 1)
        self.assertEqual(stats["skipped_nonflat"], 1)

    def test_cap_verified_without_forcing_conservation(self):
        task, rows = sample()
        for r, adv in zip(rows, group_advantages([r["reward"] for r in rows]).tolist()):
            signals = rl.local_signals(task, r["outputs"], r["status"], False)
            lengths = [1]*len(signals)
            adjusted = rl.control_failed_group(rl.distribute(adv, signals, lengths), signals, True, "cap_last")
            r.update(signals=signals, sampled_logp=[[-.5]]*len(signals),
                     turn_lengths=lengths, advantages=adjusted)
        stats = Counter()
        audit.verify_credit(task, rows, "cap_last", stats)
        self.assertEqual(stats["capped_turns"], 1)
        self.assertEqual(stats["positive_last_after"], 0)
        self.assertGreater(stats["removed_advantage_mass"], 0)
        rows[0]["advantages"][-1] = .1
        with self.assertRaises(ValueError):
            audit.verify_credit(task, rows, "cap_last", Counter())

    def test_wrong_mode_or_changed_signal_is_not_accepted(self):
        task, rows = sample()
        rows[0]["advantages"] = [1]
        with self.assertRaises(ValueError):
            audit.verify_credit(task, rows, "skip_failed", Counter())
        with self.assertRaises(ValueError):
            rl.update(None, None, None, None, [], [], 0, "cap")

    def test_original_step_actions_not_relabelled_on_invalid_mixed_group(self):
        self.assertEqual(rl.control_failed_group([.5], [-1], False, "cap_last"), [.5])


class ContinuationTests(unittest.TestCase):
    def setUp(self):
        self.task, self.rows = sample()
        self.prefix = failure_teacher.choose_prefix(self.task, self.rows)
        target = self.task
        self.answer = json.dumps(dict(status=target["expected_status"], answer="".join(target["expected_clauses"]),
                citations=[dict(doc_id=d, locator=loc, quote=text)
                           for (d, loc), text in zip(target["required_evidence"], target["expected_clauses"])]))

    def episode(self):
        def complete(messages, tools):
            return {"message": {"role": "assistant", "content": self.answer}, "stop_reason": "stop"}
        return failure_teacher.run(self.task, complete, seed_calls=self.prefix)

    def test_verified_teacher_only_after_prefix(self):
        self.assertEqual(len(self.prefix), 3)
        result = self.episode()
        rows = failure_teacher.verified_rows(self.task, self.prefix, result)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["messages"][-1]["content"], self.answer)
        self.assertTrue(rows[0]["supervise_last_assistant"])

    def test_teacher_sample_must_not_include_test_tasks(self):
        with self.assertRaises(ValueError):
            failure_teacher.verified_rows(dict(self.task, split="test"), self.prefix, self.episode())

    def test_reject_forged_observation(self):
        corrupted = deepcopy(self.rows)
        corrupted[0]["trace"][0]["result"]["documents"].clear()
        with self.assertRaises(ValueError):
            failure_teacher.choose_prefix(self.task, corrupted)
        result = self.episode()
        result["messages"][3]["content"] = "{}"
        with self.assertRaises(ValueError):
            failure_teacher.verified_rows(self.task, self.prefix, result)

    def test_final_answer_must_pass_strict_quote_check(self):
        answer = json.loads(self.answer)
        answer["citations"][0]["quote"] = answer["citations"][0]["quote"][:2]
        self.answer = json.dumps(answer)
        self.assertEqual(failure_teacher.verified_rows(self.task, self.prefix, self.episode()), [])

    def test_reject_repeated_or_invalid_seed(self):
        first = self.prefix[0]
        repeated = [{"trace": [first, first, self.prefix[1]]}]
        self.assertEqual(failure_teacher.choose_prefix(self.task, repeated), [first])
        self.assertEqual(failure_teacher.choose_prefix(self.task, [dict(trace=[dict(result={"error": "bad"},
            name="bad", arguments={})])]), [])

    def test_sft_masks_prefix_and_rejects_cross_split(self):
        row, = failure_teacher.verified_rows(self.task, self.prefix, self.episode())
        allowed = {self.task["id"]: self.task["group_id"]}
        encoder = lambda r: dict(input_ids=[1, 2, 3, 4, 5], labels=[-100, -100, 3, 4, -100])
        groups = failure_sft.prepare([row], encoder, allowed)
        self.assertEqual(groups[self.task["id"]], [([1, 2], [3, 4])])
        for rows, ids in [([row], {}), ([row, row], allowed), ([dict(row, supervise_last_assistant=False)], allowed)]:
            with self.assertRaises(ValueError):
                failure_sft.prepare(rows, encoder, ids)


class ReportTests(unittest.TestCase):
    def test_update_order_counts_and_finiteness(self):
        rows = [dict(source_episode_id=i) for i in ("a", "a", "b")]
        updates = [dict(id=k, decisions=n, tokens=42, ce=.25, grad_norm=.4)
                   for k, n in (("a", 2), ("b", 1))]
        verify_updates(rows, updates)
        for invalid in (updates[::-1], updates[:1], [dict(updates[0], decisions=1), updates[1]],
                        [updates[0], dict(updates[1], ce=float("nan"))]):
            with self.assertRaises(ValueError):
                verify_updates(rows, invalid)

    def test_tool_trace_changes_are_paired(self):
        a = [dict(id=0, passed=True, trace=[]), dict(id=1, passed=False, trace=[1])]
        b = [dict(id=0, passed=False, trace=[]), dict(id=1, passed=True, trace=[2])]
        self.assertEqual(change_stage(a, b), {"lost_same_trace": 1, "gained_changed_trace": 1})
        with self.assertRaises(ValueError):
            change_stage(a, b[::-1])


if __name__ == "__main__":
    unittest.main()
