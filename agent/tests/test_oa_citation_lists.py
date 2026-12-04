import unittest

from agent.app.capabilities.retrieval.answer import verify_answer, retrieved_excerpt


class OaCitationListTests(unittest.TestCase):
    evidence = [{'text': '澜图智能年假按司龄累计:\n- 入职满 1 年,享有 5 天年假\n- 入职满 3 年,享有 10 天年假\n- 入职满 5 年,享有 15 天年假\n- 入职满 10 年,享有 20 天年假', 'doc_id': 'handbook'}]

    def test_actual_annual_leave_output_keeps_all_source_backed_items(self):
        raw = '澜图智能年假按司龄累计:入职满 1 年,享有 5 天年假;入职满 3 年,享有 10 天年假;入职满 5 年,享有 15 天年假;入职满 10 年,享有 20 天年假。[1]'
        answer, citations, grounded = verify_answer(raw, self.evidence)
        self.assertTrue(grounded)
        self.assertEqual(answer.count('[1]'), 4)
        self.assertEqual(citations[0]['doc_id'], 'handbook')

    def test_invented_clause_cannot_borrow_end_of_paragraph_citation(self):
        for raw in ('入职满 1 年,享有 5 天年假;另有99天病假。[1]',
                    '入职满 1 年,享有 5 天年假;当前资料未提供采购价格。[1]',
                    '入职满 1 年,享有 5 天年假。另有99天病假。[1]'):
            with self.subTest(raw=raw):
                self.assertFalse(verify_answer(raw, self.evidence)[2])

    def test_invalid_source_number_still_fails(self):
        self.assertFalse(verify_answer('入职满1年,享有5天年假;入职满3年,享有10天年假。[2]', self.evidence)[2])

    def test_matching_does_not_erase_decimal_or_negation(self):
        for source, raw in (
            ('额度为2.5元。余额为1元。', '额度为25元;余额为1元。[1]'),
            ('年假不可以折现。余额为1元。', '可以折现;余额为1元。[1]'),
            ('额度为-5元。余额为1元。', '5元;余额为1元。[1]'),
            ('不得将年假折现。余额为1元。', '年假折现;余额为1元。[1]'),
            ('速度为10 Mb。余额为1元。', '速度为10 MB;余额为1元。[1]'),
        ):
            with self.subTest(source=source):
                self.assertFalse(verify_answer(raw, [{'text':source}])[2])

    def test_excerpt_preserves_source_and_labels_incomplete_summary(self):
        source={'text':'入职满 1 年，享有 5 天年假。','doc_id':'handbook','chunk_id':'handbook#c1','title':'员工手册'}
        text, chunks = retrieved_excerpt([source])
        self.assertIn('尚未形成可靠总结', text)
        self.assertIn('> '+source['text'], text)
        self.assertEqual(chunks[0]['text'], source['text'])
        self.assertNotIn('citation_index', source)
        self.assertEqual(chunks[0]['citation_index'],1)

    def test_excerpt_does_not_invent_sources_and_marks_truncation(self):
        self.assertEqual(retrieved_excerpt([{'text':'没有可定位来源'}]), ('', []))
        source={'text':'资料'*1000,'doc_id':'doc','chunk_id':'doc#c1'}
        text, _ = retrieved_excerpt([source])
        self.assertIn('片段已截断', text)
