"""Paired evidence generation, strict grading, replay and experiment controls."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from model.trainer import agentic_grpo as rl, evidence_panel as panel, evidence_audit as audit, evidence_train


def answer(t):
    return json.dumps(panel.context(t)[1], ensure_ascii=False)


def episode(task, query):
    ep = rl.Episode(panel.free_task(task))
    outputs = ['<tool_call>'+json.dumps(dict(name="search", arguments={"query": query}))+'</tool_call>', answer(task)]
    for text in outputs:
        ep.apply(text, True)
    return dict(ep.record(), outputs=outputs, turns=len(outputs), trace=deepcopy(ep.env.calls))


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.tasks = list(panel.cases("test", 0))

    def test_swap_preserves_observations_and_reference(self):
        from model.trainer.evidence_wording import swapped
        original = list(panel.cases("transfer", 2))
        other = swapped(original)
        self.assertEqual(original, swapped(other))
        for a, b in zip(original, other):
            self.assertNotEqual(a["question"], b["question"])
            m, gold = panel.context(a)
            n, target = panel.context(b)
            self.assertEqual((m[2:], gold), (n[2:], target))
        with self.assertRaises(ValueError):
            swapped(self.tasks)

    def test_no_overlap_and_complete_pairs(self):
        fields = {}
        for split in panel.SIZES:
            tasks = panel.panel(split)
            self.assertEqual(len({t["group"] for t in tasks}), panel.SIZES[split])
            self.assertEqual(len(set(t["id"] for t in tasks)), len(tasks))
            fields[split] = {key: {t[key] for t in tasks} for key in ("group", "question", "code", "field")}
            fields[split]["documents"] = {d["doc_id"] for t in tasks for d in t["documents"]}
        for a, b in (("train", "test"), ("train", "transfer"), ("test", "transfer")):
            for k in fields[a]:
                if k != "field" or b == "transfer":
                    self.assertTrue(fields[a][k].isdisjoint(fields[b][k]))

    def test_variants_change_only_the_observed_facts(self):
        prefixes = []
        for t in self.tasks:
            m, gold = panel.context(t)
            self.assertEqual([x["role"] for x in m], ["system", "user", "assistant", "tool", "assistant", "tool", "tool"])
            self.assertEqual([x["tool_call_id"] for x in m[-2:]], [c["id"] for c in m[-3]["tool_calls"]])
            prefixes.append([x for x in m if x["role"] != "tool"])
            self.assertTrue(panel.score(t, json.dumps(gold), True)["passed"])
        self.assertTrue(all(p == prefixes[0] for p in prefixes))
        self.assertEqual([panel.context(t)[1]["status"] for t in self.tasks],
                         ["answerable", "not_in_corpus", "needs_clarification", "not_in_corpus", "answerable"])

    def test_disallow_changed_and_duplicate_quotes(self):
        t = self.tasks[0]
        for key in ("quote", "doc_id", "locator", "duplicate"):
            _, gold = panel.context(t)
            if key == "duplicate":
                gold["citations"] *= 2
            else:
                gold["citations"][0][key] += "?"
            result = panel.score(t, json.dumps(gold), True)
            self.assertTrue(result["status_ok"])
            self.assertFalse(result["refs_ok"] or result["passed"])

    def test_conflict_either_order_requires_both(self):
        t = self.tasks[2]
        _, gold = panel.context(t)
        gold["citations"].reverse()
        gold["answer"] = "".join(x["quote"] for x in gold["citations"])+panel.CONFLICT
        self.assertTrue(panel.score(t, json.dumps(gold), True)["passed"])
        gold["citations"].pop()
        self.assertFalse(panel.score(t, json.dumps(gold), True)["passed"])

    def test_wrong_year_only_vs_mixed(self):
        missing, mixed = self.tasks[3:]
        self.assertFalse(panel.score(missing, answer(mixed), True)["passed"])
        self.assertFalse(panel.score(mixed, answer(missing), True)["passed"])
        self.assertEqual(panel.metrics([panel.score(mixed, answer(missing), True)])["false_refusal"], 1)
        self.assertEqual(panel.metrics([panel.score(missing, answer(mixed), True)])["false_answer"], 1)

    def test_nonfinal_or_truncated_not_accepted(self):
        t = self.tasks[0]
        for data, stop in [(answer(t), False), ("null", True), ("{}{}", True), ("<tool_call>", True)]:
            self.assertEqual(panel.score(t, data, stop)["label"], "invalid")

    def test_training_boundary(self):
        for split in ["test", "transfer"]:
            with self.assertRaises(ValueError):
                panel.sft_row(next(panel.cases(split, 0)))
        task = next(panel.cases("train", 0))
        sft = panel.sft_row(task)
        self.assertTrue(sft["supervise_last_assistant"])
        self.assertEqual(sft["messages"][:-1], panel.context(task)[0])
        self.assertEqual(json.loads(sft["messages"][-1]["content"]), panel.context(task)[1])

    def test_replay_rejects_modified_observation_or_unsupported_abstention(self):
        t = self.tasks[1]
        self.assertFalse(audit.autonomous(t, episode(t, "EQ-000000000000"))["passed"])
        row = episode(t, t["code"])
        self.assertTrue(audit.autonomous(t, row)["passed"])
        row["trace"][0]["result"]["hits"][0]["text"] = "tampered"
        with self.assertRaises(ValueError):
            audit.autonomous(t, row)

    def test_clustered_contrast_needs_a_whole_bundle(self):
        rows = [panel.score(t, answer(t), True) for t in self.tasks]
        lost = [dict(r, passed=False) for r in rows]
        self.assertEqual(audit.paired_groups(rows, lost)["bootstrap95_pp"], [-100., -100.])
        self.assertEqual(panel.metrics(rows)["all_five"], 1)
        with self.assertRaises(ValueError):
            audit.paired_groups(rows[:-1], lost[:-1])
        with self.assertRaises(ValueError):
            audit.paired_groups(rows+rows, lost+lost)

    def test_recompute_fixed_scores(self):
        rows = [dict(panel.score(t, answer(t), True), output=answer(t), tokens=1, stopped=True) for t in self.tasks]
        audit.verify_fixed(self.tasks, rows)
        rows[1]["output"] = "{}"
        with self.assertRaises(ValueError):
            audit.verify_fixed(self.tasks, rows)

    def test_extra_metadata_is_never_a_strict_pass(self):
        t = self.tasks[1]
        content = json.dumps(dict(panel.context(t)[1], next_offset=None))
        row = dict(panel.score(t, content, True), output=content, stopped=True)
        diag = audit.diagnose([row])
        self.assertFalse(row["passed"])
        self.assertEqual(diag["bad_envelope"], 1)
        self.assertEqual(diag["extra_tool_fields"], 1)
        self.assertEqual(diag["raw_status_ok"], 1)

    def test_kd_requires_nonzero_signal(self):
        with tempfile.TemporaryDirectory() as directory:
            d = Path(directory)
            (d/"adapter").mkdir()
            model = d/"adapter/adapter_model.safetensors"
            model.write_bytes(b"fixture")
            meta = dict(candidate=rl.sha(model), train_seconds=1, inputs={}, peak_bytes=1)
            updates = [dict(step=i+1, vocab=151936, new_tokens=1, replay_tokens=1, kl=0., norm=1.)
                       for i in range(panel.SIZES["train"])]
            rl.write(d/"updates.json", updates)
            with self.assertRaises(ValueError):
                audit.verify_training(d, meta, "kd")
            updates[-1]["kl"] = .01
            rl.write(d/"updates.json", updates)
            self.assertGreater(audit.verify_training(d, meta, "kd")["mean_step_kl"], 0)
            with self.assertRaises(ValueError):
                audit.verify_training(d, meta, "replay")

    def test_project_only_predicts_supervised_next_tokens(self):
        import torch
        from model.trainer.retention_kl import token_kl_sum
        h = torch.randn(2, 5, 3, requires_grad=True)
        layer = torch.nn.Linear(3, 7)
        core = SimpleNamespace(model=lambda **_: SimpleNamespace(last_hidden_state=h))
        model = SimpleNamespace(get_base_model=lambda: core, get_output_embeddings=lambda: layer)
        labels = torch.tensor([[-100, -100, 4, 3, -100], [-100, -100, -100, 5, 6]])
        selected = evidence_train.project(model, labels.clamp_min(0), torch.ones_like(labels), labels[:, 1:] != -100)
        expected = layer(h)[[0, 0, 1, 1], [1, 2, 2, 3]]
        torch.testing.assert_close(selected, expected)
        teacher = torch.randn_like(selected, requires_grad=True)
        grad, teacher_grad = torch.autograd.grad(token_kl_sum(selected, teacher), (h, teacher), allow_unused=True)
        self.assertIsNone(teacher_grad)
        self.assertEqual(float(grad[:, 0].abs().sum()), 0.)
        torch.testing.assert_close(grad, torch.autograd.grad(token_kl_sum(expected, teacher), h)[0])


if __name__ == "__main__":
    unittest.main()
