"""Check local reward provenance, credit conservation and paired denominators."""
from collections import Counter
from copy import deepcopy
import json
import unittest

from model.trainer import agentic_grpo as rl
from model.trainer import audit_agentic_grpo as audit
from model.trainer import compare_agentic_credit as compare
from model.trainer.qwen_grpo import group_advantages


def tool(name, **args):
    return "<tool_call>"+json.dumps({"name": name, "arguments": args}, ensure_ascii=False)+"</tool_call>"


def fixture():
    task = rl.panels()[0][0]
    d = task["required_evidence"][0][0]
    final = json.dumps({"status": task["expected_status"], "answer": "".join(task["expected_clauses"]),
                        "citations": [dict(doc_id=k, locator=l, quote=v) for (k, l), v in
                                      zip(task["required_evidence"], task["expected_clauses"])]})
    return task, [tool("list"), tool("read", doc_id=d), tool("read", doc_id=task["required_evidence"][1][0]), final]


class CreditTest(unittest.TestCase):
    def test_each_required_passage_earns_credit_once(self):
        task, turns = fixture()
        duplicate = turns[:2] + [turns[1]] + turns[2:]
        self.assertEqual(rl.local_signals(task, duplicate, "final", True), [0, 1, -1, 1, 1])
        # Changing arguments cannot earn duplicate evidence credit.
        alt = tool("read", doc_id=task["required_evidence"][0][0], offset=0, limit=1)
        self.assertEqual(rl.local_signals(task, turns[:2]+[alt]+turns[2:], "final", True), [0, 1, 0, 1, 1])

    def test_wrong_final_does_not_relabel_correct_retrieval(self):
        task, turns = fixture()
        self.assertEqual(rl.local_signals(task, turns[:-1]+["{}"], "final", False), [0, 1, 1, -1])
        self.assertEqual(rl.local_signals(task, turns[:-1]+["{"], "truncated", False), [0, 1, 1, -1])
        self.assertEqual(rl.local_signals(task, turns[:-1]+["garbled"], "protocol", False), [0, 1, 1, -1])

    def test_invalid_parallel_action_overrides_evidence_bonus(self):
        task, turns = fixture()
        mixed = turns[1] + tool("read", doc_id="unknown")
        self.assertEqual(rl.local_signals(task, [turns[0], mixed, "{}"], "final", False), [0, -1, -1])

    def test_premature_guess_and_missing_evidence_do_not_pass(self):
        task, turns = fixture()
        self.assertEqual(rl.local_signals(task, [turns[-1]], "final", False), [-1])
        with self.assertRaises(ValueError):
            rl.local_signals(task, [turns[-1]], "final", True)
        with self.assertRaises(ValueError):
            rl.local_signals(task, turns + [turns[0]], "final", True)

    def test_direction_and_conservation_with_unequal_lengths(self):
        for adv in (-1., -.1, 0., 1.25):
            for lengths in ([9, 23, 208], [320, 70, 1], [20, 20, 20]):
                credit = rl.distribute(adv, [0, 1, -1], lengths)
                self.assertGreater(credit[1], credit[0])
                self.assertGreater(credit[0], credit[2])
                self.assertAlmostEqual(sum(v*n for v, n in zip(credit, lengths))/sum(lengths), adv)
        self.assertEqual(rl.distribute(-.2, [-1], [18]), [-.2])
        self.assertEqual(rl.distribute(.4, [1, 1], [20, 300]), [.4, .4])

    def test_reject_bad_length_metadata(self):
        for signals, lengths in (([], []), ([1], []), ([1, 0], [1, 0]), ([1], [-1])):
            with self.assertRaises(ValueError):
                rl.distribute(1., signals, lengths)

    def test_binary_reward_skips_groups_even_when_process_scores_differ(self):
        records = [dict(id="a", passed=False, reward=i/10.) for i in range(rl.GROUP)]
        stats = rl.update(None, None, None, None, [None]*rl.GROUP, records, 0, "binary")
        self.assertEqual(stats["active"], 0)
        with self.assertRaises(ValueError):
            rl.update(None, None, None, None, [None]*rl.GROUP, records, 0, "unknown")

    def test_replay_verifies_each_turn_not_just_total(self):
        task, turns = fixture()
        rewards = [1., -.05, -.05, -.05]
        records = []
        lengths = [1, 1, 1, 3]
        for i, a in enumerate(group_advantages(rewards).tolist()):
            outputs = turns if i == 0 else turns[:-1] + ["{}"]
            signals = [0, 1, 1, 1 if i == 0 else -1]
            records.append(dict(outputs=outputs, signals=signals, status="final", passed=i == 0,
                                reward=rewards[i], sampled_logp=[[-.5]*n for n in lengths], turn_lengths=lengths,
                                advantages=rl.distribute(a, signals, lengths)))
        counts = Counter()
        audit.verify_credit(task, records, "step", counts)
        self.assertEqual(counts["active_turns"], 16)
        self.assertEqual(counts["progress_in_failures"], 6)
        corrupted = deepcopy(records)
        corrupted[0]["advantages"][0] += 1
        corrupted[0]["advantages"][1] -= 1
        with self.assertRaises(ValueError):
            audit.verify_credit(task, corrupted, "step", Counter())
        corrupted = deepcopy(records)
        corrupted[1]["signals"][1] = -1
        with self.assertRaises(ValueError):
            audit.verify_credit(task, corrupted, "step", Counter())

    def test_binary_credit_reconstruction(self):
        vals = [0., 0., 0., 1.]
        rows = [dict(passed=bool(v), sampled_logp=[[-.5]], turn_lengths=[1], advantages=[a])
                for v, a in zip(vals, group_advantages(vals).tolist())]
        audit.verify_credit(None, rows, "binary", Counter())
        rows[-1]["advantages"] = [0.]
        with self.assertRaises(ValueError):
            audit.verify_credit(None, rows, "binary", Counter())

    def test_less_bad_terminal_can_be_positive_in_an_all_failure_group(self):
        task, turns = fixture()
        episodes = []
        for outputs in [turns[:-1]+["{}"], ["bad"], ["bad"], ["bad"]]:
            episode = rl.Episode(task)
            for text in outputs:
                episode.apply(text, True)
            episodes.append(dict(episode.record(), outputs=outputs))
        self.assertFalse(any(r["passed"] for r in episodes))
        adv = group_advantages([r["reward"] for r in episodes]).tolist()
        for row, value in zip(episodes, adv):
            signals = rl.local_signals(task, row["outputs"], row["status"], False)
            lengths = [1]*len(signals)
            row.update(signals=signals, turn_lengths=lengths, sampled_logp=[[-.7]]*len(signals),
                       advantages=rl.distribute(value, signals, lengths))
        self.assertEqual(episodes[0]["signals"][-1], -1)
        self.assertGreater(episodes[0]["advantages"][-1], 0)
        counts = Counter()
        audit.verify_credit(task, episodes, "step", counts)
        self.assertEqual(counts["positive_last_failed_group"], 1)
        self.assertEqual(counts["positive_last_after"], 1)


class MatchedEvaluationTest(unittest.TestCase):
    def test_screen_needs_matched_recovery_and_no_lost_old_cases(self):
        baseline = {"tools": {"passed": 10, "retrieval_passed": 7}}
        recovery = {"total": 4, "baseline": 3, "candidate": 3}
        trial = {"tools": {"passed": 11, "retrieval_passed": 8, "versus_v4": {"common_misses": recovery}},
                 "old": {"versus_v4": {"lost": 0}}}
        self.assertEqual(compare.screen(baseline, trial), [])
        trial["old"]["versus_v4"]["lost"] = 1
        recovery.update(total=0, baseline=0, candidate=0)
        self.assertEqual(compare.screen(baseline, trial), ["lost_old_cases", "no_matched_recovery_cases"])
        trial["tools"].update(passed=10, retrieval_passed=6)
        recovery.update(total=2, baseline=2, candidate=1)
        self.assertEqual(compare.screen(baseline, trial), [
            "no_net_gain", "retrieval_regression", "lost_old_cases", "recovery_regression"])

    def test_cost_only_uses_common_retrieval_successes(self):
        def case(i, calls, ok, family="lookup"):
            return dict(id=i, passed=ok, family=family, calls=calls, repeats=0, tokens=1, input_tokens=2)
        a = [case(0, 2, True), case(1, 7, True), case(2, 0, True, "no_tool")]
        b = [case(0, 1, True), case(1, 4, False), case(2, 0, True, "no_tool")]
        result = compare.cost_on_intersection(dict(v4=a, binary=b, step=a, trajectory=a))
        self.assertEqual(result["n"], 1)
        self.assertEqual(result["totals"]["binary"]["calls"], 1)
        self.assertEqual(result["totals"]["v4"]["calls"], 2)

    def test_probe_uses_actual_trajectory_and_likelihood(self):
        a = [dict(id=i, outputs=["x"], trace=[], sampled_logp=[[-.75]]) for i in range(16)]
        b = deepcopy(a)
        b[2]["sampled_logp"][0][0] = -.25
        self.assertEqual(compare.initial_sampling(a, b)["max_abs_logp_difference"], .5)
        b[2]["outputs"] = ["y"]
        self.assertEqual(compare.initial_sampling(a, b)["identical_trajectories"], 15)


if __name__ == "__main__":
    unittest.main()
