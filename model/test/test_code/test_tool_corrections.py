import copy,json,unittest
from model.distillation.tool_learning.environment import Environment
from model.distillation.tool_learning.round3_data import make
from model.distillation.tool_learning.rollout import run

class CorrectionTests(unittest.TestCase):
    def test_corrected_time_questions_and_index_use_the_same_equipment_id(self):
        from model.distillation.tool_learning.round3_year_audit import make_checked
        import re
        for split in ['train','val','test']:
            for i in range(20):
                t=make_checked(split,'time',i)
                code=re.search(r'EQ-[a-f0-9]{8}(?![a-f0-9])',t['expected_clauses'][0]).group()
                self.assertEqual(re.findall(r'EQ-[a-f0-9]+',t['question']),[code])
                self.assertIn(code,next(d for d in t['documents'] if '历年' in d['title'])['keys'])

    def test_year_repair_preserves_gold_and_leaves_other_families_unchanged(self):
        from model.distillation.tool_learning.round3_year_audit import repair_time_identifier
        t=make('test','time',0);fixed=repair_time_identifier(t)
        self.assertNotEqual(t['question'],fixed['question'])
        for field in ['id','group_id','expected_clauses','required_evidence','expected_status']:
            self.assertEqual(t[field],fixed[field])
        self.assertEqual(repair_time_identifier(fixed),fixed)
        self.assertEqual(repair_time_identifier(make('test','lookup',0)),make('test','lookup',0))

    def test_invalid_teacher_action_is_context_but_never_a_label(self):
        from model.distillation.tool_learning.round3_teacher import training_rows
        t=make('train','lookup',0)
        import re
        code=re.search(r'EQ-[a-f0-9]+',t['question']).group()
        replies=iter([
            {'tool_calls':[{'id':'bad','type':'function','function':{'name':'read','arguments':json.dumps({'doc_id':'not-discovered','offset':0})}}]},
            {'tool_calls':[{'id':'good','type':'function','function':{'name':'search','arguments':json.dumps({'query':code})}}]},
        ])
        def complete(messages,tools):
            try:message=next(replies)
            except StopIteration:
                hit=json.loads(messages[-1]['content'])['hits'][0]
                message={'content':json.dumps({'status':'answerable','answer':hit['text'],
                    'citations':[{'doc_id':hit['doc_id'],'locator':hit['locator'],'quote':hit['text']}]})}
            return {'message':message,'stop_reason':'stop'}
        result=run(t,complete)
        self.assertTrue(result['passed'])
        rows=training_rows(t,result,'demonstrations')
        self.assertEqual(len(rows),2)
        self.assertIn('error',json.loads(rows[0]['messages'][3]['content']))
        self.assertEqual(json.loads(rows[0]['messages'][-1]['tool_calls'])[0]['id'],'good')
        self.assertTrue(all(row['supervise_last_assistant'] for row in rows))

    def test_student_seed_is_reexecuted_and_cannot_forge_observations(self):
        t=make('train','lookup',0);env=Environment(t)
        import re
        code=re.search(r'EQ-[a-f0-9]+',t['question']).group()
        result=env.run('search',{'query':code})
        def complete(messages,tools):
            hit=json.loads(messages[-1]['content'])['hits'][0]
            final={'status':'answerable','answer':hit['text'],'citations':[{'doc_id':hit['doc_id'],'locator':hit['locator'],'quote':hit['text']}]}
            return {'message':{'content':json.dumps(final)},'stop_reason':'stop'}
        r=run(t,complete,seed_calls=env.calls)
        self.assertTrue(r['passed']);self.assertEqual(r['teacher_start_message_index'],4)
        from model.distillation.tool_learning.round3_teacher import training_rows
        rows=training_rows(t,r,'corrections')
        self.assertEqual(len(rows),1)
        self.assertTrue(rows[0]['supervise_last_assistant'])
        self.assertEqual(len(rows[0]['messages']),5)
        fake=copy.deepcopy(env.calls);fake[0]['result']['hits'][0]['text']='编造资料'
        with self.assertRaises(ValueError):run(t,complete,seed_calls=fake)

    def test_time_gold_follows_randomized_position_and_requested_year(self):
        for split in ['train','val','test']:
            for i in range(10):
                t=make(split,'time',i);id,loc=t['required_evidence'][0]
                d=next(d for d in t['documents'] if d['doc_id']==id)
                self.assertEqual(d['segments'][int(loc.split(':')[1])-1],t['expected_clauses'][0])
                import re
                year=re.search(r'在(\d{4})年',t['expected_clauses'][0]).group(1)
                self.assertIn(year,t['question'])

    def test_fresh_splits_do_not_share_document_ids(self):
        from model.distillation.tool_learning.environment import FAMILIES
        sets=[]
        for split in ['train','val','test']:
            sets.append({d['doc_id'] for f in FAMILIES for i in range(3) for d in make(split,f,i)['documents']})
        self.assertFalse(sets[0]&sets[1]);self.assertFalse(sets[0]&sets[2]);self.assertFalse(sets[1]&sets[2])

if __name__=='__main__':unittest.main()
