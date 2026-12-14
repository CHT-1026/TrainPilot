"""Run in the semantic training environment. No model or private data needed."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from model.distillation.semantics import retention_kd as kd
from model.distillation.semantics.retention_audit import paired


class ExperimentTests(unittest.TestCase):
    def test_split_and_negation(self):
        train, test = [list(kd.contrasts(flag)) for flag in (False, True)]
        self.assertEqual((len(train), len(test)), (384, 192))
        for key in ("id", "group_id"):
            self.assertTrue({x[key] for x in train}.isdisjoint(x[key] for x in test))
        messages = [x["context"]["message"] for x in train + test]
        self.assertEqual(len(set(messages)), len(messages))
        for row in train + test:
            kinds = {t["kind"] for t in row["gold"]["tasks"]}
            self.assertEqual(kinds, {"leave", "lookup", "mine"} if row["family"] == "all"
                             else set(row["family"].split("_")))
            self.assertIn("请一天", row["context"]["message"])

    def test_paired_analysis_respects_scenarios_and_rejects_reordering(self):
        cases = list(kd.contrasts(True))[:12]
        win = [dict(id=x["id"], passed=True) for x in cases]
        fail = [dict(id=x["id"], passed=False) for x in cases]
        result = paired(cases, fail, win, draws=100)
        self.assertEqual(result["scenario_bootstrap_95_pp"], [100, 100])
        self.assertEqual(result["groups"], 2)
        self.assertEqual(result["gained"], 12)
        with self.assertRaises(ValueError):
            paired(cases, fail, win[::-1])

    def test_replay_route_and_same_batches(self):
        cases = list(kd.contrasts(False))
        replay = [dict(kd.as_sft(x), id=prefix + str(i)) for prefix in ("sem1_", "progressive2_")
                  for i, x in enumerate(cases)]
        panel = list(kd.contrasts(True))
        with patch.object(kd, "read", side_effect=[replay, panel, panel] * 2):
            batches, _ = kd.prepare()
            self.assertEqual(kd.prepare()[0], batches)
        self.assertEqual(len(batches), 96)
        for b in batches:
            self.assertEqual([r["id"].split("_")[0] for r in b],
                             ["contrast"] * 4 + ["sem1"] * 2 + ["progressive2"] * 2)

    def test_selected_projection_matches_dense_logits_and_gradients(self):
        import torch
        from model.trainer.retention_kl import token_kl_sum

        torch.manual_seed(7)
        hidden = torch.randn(2, 5, 3, requires_grad=True)
        head = torch.nn.Linear(3, 7, bias=False)
        fake = SimpleNamespace(
            get_base_model=lambda: SimpleNamespace(model=lambda **kw: SimpleNamespace(last_hidden_state=hidden)),
            get_output_embeddings=lambda: head)
        ids = torch.arange(10).view(2, 5)
        labels = torch.tensor([[-100, -100, 3, 4, -100], [-100, -100, -100, 5, 6]])
        actual = kd.selected_logits(fake, ids, torch.ones_like(ids), labels)
        dense = head(hidden)[[0, 0, 1, 1], [1, 2, 2, 3]]
        torch.testing.assert_close(actual, dense)
        ref = torch.randn_like(actual, requires_grad=True)
        loss = token_kl_sum(actual[2:], ref[2:], kd.TEMP)
        grad = torch.autograd.grad(loss, (hidden, ref), allow_unused=True)
        self.assertIsNone(grad[1])
        dense_loss = token_kl_sum(dense[2:], ref[2:], kd.TEMP)
        torch.testing.assert_close(grad[0], torch.autograd.grad(dense_loss, hidden)[0])
        self.assertEqual(grad[0][0].abs().sum(), 0)
        self.assertGreater(grad[0][1].abs().sum(), 0)


if __name__ == "__main__":
    unittest.main()
