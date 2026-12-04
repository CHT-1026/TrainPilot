import unittest

from agent.app.workflows.chat_nodes.routing import create_routing_nodes


class OaQuestionRoutingTests(unittest.TestCase):
    def setUp(self):
        self.route = create_routing_nodes()['task_router']

    def test_policy_questions_recover_from_chat_misclassification(self):
        for question in ('年假有几天？', '公司食堂几点开门？', '请假制度是什么？', '怎么申请年假？'):
            with self.subTest(question=question):
                result = self.route({'intent': 'general_chat', 'user_message': question})
                self.assertEqual(result['current_task'], 'policy_qa')

    def test_write_requests_and_quoted_text_are_not_policy_fallbacks(self):
        for question in ('我要请假', '我想请假', '帮我提交请假申请，可以吗？',
                         '请撤销我的申请', '请把“年假有几天”翻译成英文'):
            with self.subTest(question=question):
                result = self.route({'intent': 'general_chat', 'user_message': question})
                self.assertNotEqual(result['current_task'], 'policy_qa')

    def test_explicit_write_intent_is_preserved(self):
        result = self.route({'intent': 'submit_leave', 'user_message': '我要请假'})
        self.assertEqual(result['current_task'], 'submit_application')

    def test_explicit_catalog_question_recovers_from_chat_misclassification(self):
        result = self.route({'intent': 'general_chat', 'user_message': '知识库有哪些资料？'})
        self.assertEqual(result['current_task'], 'policy_qa')

    def test_personal_records_still_use_business_sources(self):
        result = self.route({'intent': 'general_chat', 'user_message': '我的年假还有几天？'})
        self.assertEqual(result['current_task'], 'record_unsupported')


if __name__ == '__main__':
    unittest.main()
