import json
import unittest
from model.distillation.round2_data import intent_case, rag_case, validate, normalize_fact


class ExpandedDistillDataTest(unittest.TestCase):
    def test_bare_reason_is_a_continuation_not_a_new_unknown_task(self):
        p=intent_case('test','reason','{reason}',0,0)
        self.assertTrue(validate(p,p['gold_text']))
        self.assertEqual(p['gold']['intent'],'submit_leave')
        self.assertEqual(set(p['gold']['extracted_info']),{'leave_type','start_date','end_date','reason'})

    def test_approval_enum_is_not_translated_to_english(self):
        p=intent_case('test','approve','通过{app}，意见：{comment}',0,0)
        self.assertTrue(validate(p,p['gold_text']))
        bad=json.loads(p['gold_text']);bad['extracted_info']['decision']='approved'
        self.assertFalse(validate(p,json.dumps(bad)))

    def test_year_and_reference_checks_survive_equivalent_grammar(self):
        p=rag_case('test','year',0)
        self.assertTrue(validate(p,p['gold_text']))
        payload=json.loads(p['gold_text']);claim=payload['claims'][0]
        import re
        match=re.match(r'(\d{4})年，(.*)',claim['text'])
        year,rest=match.groups();subject,tail=rest.split('的',1)
        claim['text']=subject+'在'+year+'年时的'+tail
        self.assertTrue(validate(p,json.dumps(payload,ensure_ascii=False)))
        claim['text']=claim['text'].replace(year+'年',str(int(year)+1)+'年')
        self.assertFalse(validate(p,json.dumps(payload,ensure_ascii=False)))

    def test_all_evidence_is_present_in_both_runtime_formats(self):
        for family in ['two_facts','multi_source','table','negation']:
            for variant in [0,1]:
                p=rag_case('val',family,variant)
                self.assertTrue(validate(p,p['gold_text']),(family,variant))
                prompt='\n'.join(m['content'] for m in p['messages'])
                for chunk in p['chunks']:
                    self.assertIn(chunk['text'].split('\n',1)[1],prompt)

    def test_wrong_entity_wrong_citations_and_dropped_negation_fail(self):
        p=rag_case('test','entity',0)
        a=json.loads(p['gold_text']);a['claims'][0]['sources']=[1]
        self.assertFalse(validate(p,json.dumps(a)))
        p=rag_case('test','negation',0);self.assertTrue(validate(p,p['gold_text']))
        self.assertFalse(validate(p,p['gold_text'].replace('不支持','支持')))


if __name__=='__main__':unittest.main()
