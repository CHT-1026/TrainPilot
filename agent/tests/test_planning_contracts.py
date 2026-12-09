"""Business acceptance compilation preserves user facts and independent document requests."""
import unittest
from agent.app.planning.contracts import compile_user_goal
from agent.app.planning.schema import Goal


class PlanningContractTests(unittest.TestCase):
    def test_explicit_identifier_cannot_be_dropped_from_acceptance(self):
        original=Goal(kind='evidence_lookup',objective='找到设备制度编号A1029对应的办理时限原文',evidence_requirements=[['设备','办理时限']])
        goal,audit=compile_user_goal(original,original.objective)
        self.assertIn('编号A1029',goal.evidence_requirements[0]);self.assertEqual(audit['literal_identifiers'],['编号A1029'])
    def test_explicit_separate_subjects_are_not_required_in_the_same_paragraph(self):
        original=Goal(kind='evidence_lookup',objective='分别查阅公司简介和年假制度两份资料，把原文给我。',evidence_requirements=[['公司简介','年假制度']],min_documents=2)
        goal,audit=compile_user_goal(original,original.objective)
        self.assertEqual(goal.evidence_requirements,[['公司简介'],['年假']]);self.assertEqual(goal.min_documents,2)
        self.assertEqual(audit['compiler'],'explicit-document-subjects-v2')
    def test_generic_delivery_words_and_unrequested_duration_do_not_become_content_facts(self):
        original=Goal(kind='evidence_lookup',objective='查年假制度原文',evidence_requirements=[['年假','请假规定','正文','办理时限']])
        goal,audit=compile_user_goal(original,original.objective)
        self.assertEqual(goal.evidence_requirements,[['年假']])
    def test_quoted_terms_years_and_duration_requests_are_preserved(self):
        original=Goal(kind='evidence_lookup',objective='查两份2024年年假资料中“正文”字样及办理时限',evidence_requirements=[['年假','2024','正文','办理时限']],min_documents=2)
        goal,audit=compile_user_goal(original,original.objective)
        self.assertIs(goal,original);self.assertIsNone(audit)
    def test_minimum_two_documents_does_not_split_one_year_topic_requirement(self):
        original=Goal(kind='evidence_lookup',objective='查两份2024年年假资料',evidence_requirements=[['2024','年假']],min_documents=2)
        goal,audit=compile_user_goal(original,original.objective)
        self.assertIs(goal,original)
    def test_explicit_type_can_fill_missing_slot_without_inventing_dates_or_reason(self):
        original=Goal(kind="leave_preparation",objective="准备年假草稿",evidence_requirements=[["制度和本人申请"]])
        goal,audit=compile_user_goal(original,"先准备年假草稿，日期和原因稍后告诉你")
        self.assertEqual(goal.inputs.leave_type,"年假")
        self.assertEqual(goal.evidence_requirements,[["年假"]])
        self.assertEqual(goal.missing_inputs(),["start_date","end_date","reason"])
        self.assertEqual(audit["literal_user_fields_filled"],["leave_type"])
        self.assertEqual(original.inputs.leave_type,"")

    def test_independent_document_subject_is_preserved(self):
        original=Goal(kind="leave_preparation",objective="准备草稿并查公司简介",inputs={"leave_type":"年假"},
                      evidence_requirements=[["年假"],["本人申请"],["公司简介"]],min_documents=2)
        goal,audit=compile_user_goal(original,original.objective)
        self.assertEqual(goal.evidence_requirements,[["年假"],["公司简介"]])
        self.assertEqual(goal.min_documents,2)

    def test_ambiguous_or_negated_type_is_not_filled(self):
        original=Goal(kind="leave_preparation",objective="准备草稿",evidence_requirements=[["请假制度"]])
        for text in ("年假草稿还是病假草稿？","不要请年假，先准备草稿"):
            with self.subTest(text=text):
                goal,audit=compile_user_goal(original,text)
                self.assertEqual(goal.inputs.leave_type,"")
                self.assertEqual(audit["literal_user_fields_filled"],[])

    def test_evidence_lookup_is_not_rewritten_as_a_business_contract(self):
        original=Goal(kind="evidence_lookup",objective="查年假审批流程",evidence_requirements=[["年假","审批流程"]])
        goal,audit=compile_user_goal(original,original.objective)
        self.assertIs(goal,original);self.assertIsNone(audit)

    def test_explicit_reason_label_repairs_only_an_empty_slot(self):
        original=Goal(kind="leave_preparation",objective="准备草稿",inputs={"leave_type":"年假"},evidence_requirements=[["年假"]])
        goal,audit=compile_user_goal(original,"开始2030-03-04，结束2030-03-05，原因为办理家庭事务，还是年假。")
        self.assertEqual(goal.inputs.reason,"办理家庭事务")
        self.assertEqual(audit["literal_user_fields_filled"],["reason"])
        self.assertEqual(goal.inputs.start_date,"")

    def test_ambiguous_multiclause_or_negated_reason_is_not_truncated(self):
        original=Goal(kind="leave_preparation",objective="准备草稿",evidence_requirements=[["年假"]])
        for message in ("原因为参加活动，处理后续事宜。","不要把原因改为办理家庭事务"):
            goal,audit=compile_user_goal(original,message)
            self.assertEqual(goal.inputs.reason,"")
