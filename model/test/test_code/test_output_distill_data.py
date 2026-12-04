import unittest

from model.distillation.output_data import intent_problem, rag_problem, validate


class OutputDistillationDataTest(unittest.TestCase):
    def test_short_leave_keeps_known_intent_without_inventing_slots(self):
        p = intent_problem("train", "short_leave", "我要办理休假", 0, 0)
        self.assertTrue(validate(p, '{"intent":"submit_leave","extracted_info":{}}'))
        self.assertFalse(validate(p, '{"intent":"clarify","extracted_info":{}}'))
        self.assertFalse(validate(p, '{"intent":"submit_leave","extracted_info":{},"extra":1}'))
        self.assertFalse(validate(p, '{"intent":"submit_leave","extracted_info":{}}{}'))

    def test_wrong_year_quantity_and_negation_are_not_rewarded(self):
        p = rag_problem("test", "rag_time", 0)
        self.assertTrue(validate(p, p["gold"]))
        self.assertTrue(validate(p, 'DST-900在2024年的额定负载为20kg [1]。'))
        self.assertFalse(validate(p, p["gold"].replace("20kg", "61kg")))
        self.assertFalse(validate(p, p["gold"].replace("[1]", "[2]")))
        self.assertFalse(validate(p, p["gold"].replace("为20kg", "不为20kg")))

    def test_incomplete_multi_turn_keeps_accumulated_fields(self):
        p = intent_problem("val", "fill_dates", "时间为{start}至{end}", 0, 0)
        self.assertIn('accumulated_extracted_info', p["prompt"])
        self.assertEqual(set(p["gold"]["extracted_info"]), {"leave_type", "start_date", "end_date"})

    def test_scoring_audit_accepts_temporal_particle_without_loosening_facts(self):
        from model.distillation.audit_scores import audit_validate
        p = rag_problem("test", "rag_time", 0)
        answer = 'DST-900在2024年时的额定负载为20kg [1]。'
        self.assertTrue(audit_validate(p, answer))
        self.assertFalse(audit_validate(p, answer.replace('20kg', '61kg')))
        self.assertFalse(audit_validate(p, answer.replace('2024', '2025')))
        self.assertFalse(audit_validate(p, answer.replace('为20kg', '不为20kg')))
        self.assertFalse(audit_validate(p, answer.replace('[1]', '[2]')))


if __name__ == "__main__":
    unittest.main()
