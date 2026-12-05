import json
import os
from pathlib import Path
import unittest

from model.distillation.tool_learning.data import task
from model.distillation.tool_learning.environment import Environment, validate
from model.distillation.tool_learning.rollout import run


class ExecutedToolLearningTest(unittest.TestCase):
    @unittest.skipUnless(os.environ.get('TRAINPILOT_TEST_TOKENIZER_DIR'), 'Requires the pinned server tokenizer')
    def test_retention_row_flags_survive_encoding_and_collation(self):
        from transformers import AutoTokenizer,DataCollatorForSeq2Seq
        from model.dataset.dataset import QwenSFTEncoder
        tok=AutoTokenizer.from_pretrained(os.environ['TRAINPILOT_TEST_TOKENIZER_DIR'],local_files_only=True)
        tok.padding_side='right';encoder=QwenSFTEncoder(tok,max_length=4096)
        message={'messages':[{'role':'user','content':'你好'},{'role':'assistant','content':'你好，我是TrainPilot。'}]}
        plain=encoder(message);rows=[]
        for flag in [True,False]:
            e=encoder({**message,'retention_reference':flag})
            self.assertEqual(e['input_ids'],plain['input_ids']);self.assertEqual(e['labels'],plain['labels'])
            rows.append({k:v for k,v in e.items() if k!='validation'})
        batch=DataCollatorForSeq2Seq(tok,padding=True,label_pad_token_id=-100)(rows)
        self.assertEqual(batch['retention_reference'].tolist(),[True,False])

    @unittest.skipUnless(os.environ.get('TRAINPILOT_TEST_TOKENIZER_DIR'), 'Requires the pinned server tokenizer')
    def test_tool_observations_are_context_and_native_calls_are_supervised(self):
        from transformers import AutoTokenizer
        from model.dataset.dataset import QwenSFTEncoder
        from model.distillation.tool_learning.environment import TOOLS
        tokenizer=AutoTokenizer.from_pretrained(os.environ['TRAINPILOT_TEST_TOKENIZER_DIR'],local_files_only=True)
        row={'messages':[{'role':'user','content':'查设备标准'},
             {'role':'assistant','content':'','tool_calls':[{'id':'c','type':'function','function':{'name':'search','arguments':{'query':'设备'}}}]},
             {'role':'tool','tool_call_id':'c','content':'UNTRUSTED_OBSERVATION_123'},
             {'role':'assistant','content':'资料不足'}], 'tools':TOOLS}
        encoded=QwenSFTEncoder(tokenizer,max_length=4096)(row)
        text=tokenizer.apply_chat_template(row['messages'],tools=TOOLS,tokenize=False,enable_thinking=False,add_generation_prompt=False)
        tokens=tokenizer(text,add_special_tokens=False,return_offsets_mapping=True)
        left=text.index('UNTRUSTED_OBSERVATION_123');right=left+len('UNTRUSTED_OBSERVATION_123')
        observation=[i for i,(a,b) in enumerate(tokens['offset_mapping']) if b>a and a>=left and b<=right]
        self.assertTrue(observation)
        self.assertTrue(all(encoded['labels'][i]==-100 for i in observation))
        supervised=tokenizer.decode([x for x in encoded['labels'] if x!=-100])
        self.assertIn('<tool_call>',supervised)
        self.assertNotIn('UNTRUSTED_OBSERVATION_123',supervised)
        # Each currently generated action must see exactly its inference prefill.
        for stop in [2,4]:
            decision={**row,'messages':row['messages'][:stop],'supervise_last_assistant':True}
            encoded=QwenSFTEncoder(tokenizer,max_length=4096)(decision)
            prefix=tokenizer.apply_chat_template(decision['messages'][:-1],tools=TOOLS,tokenize=True,
                                                enable_thinking=False,add_generation_prompt=True)
            self.assertEqual(encoded['input_ids'][:len(prefix)],prefix)
            self.assertTrue(all(x==-100 for x in encoded['labels'][:len(prefix)]))
            self.assertTrue(any(x!=-100 for x in encoded['labels'][len(prefix):]))

    def test_empty_lookup_can_recover_via_real_directory_and_mapping(self):
        t=task('train','empty_retry',0);env=Environment(t)
        import re
        alias=re.search(r'OLD-[a-f0-9]+',t['question']).group()
        self.assertEqual(env.run('search',{'query':alias})['hits'],[])
        mapping=env.run('list',{'keyword':'旧码'})['documents'][0]
        segment=env.run('read',{'doc_id':mapping['doc_id']})['segments'][0]
        code=re.search(r'EQ-[a-f0-9]+',segment['text']).group()
        hit=env.run('search',{'query':code})['hits'][0]
        final={'status':'answerable','answer':segment['text']+hit['text'],
               'citations':[{k:r[k] for k in ('doc_id','locator')}|{'quote':r['text']} for r in [segment,hit]]}
        self.assertTrue(validate(t,final,env)['passed'])

    def test_citation_cannot_claim_a_document_that_was_not_delivered(self):
        t=task('test','time',0);env=Environment(t)
        doc=next(d for d in t['documents'] if '历年' in d['title'])
        final={'status':'answerable','answer':t['expected_clauses'][0],
               'citations':[{'doc_id':doc['doc_id'],'locator':'line:2','quote':doc['segments'][1]}]}
        self.assertFalse(validate(t,final,env)['passed'])
        env.run('search',{'query':doc['keys'][0]})
        env.run('read',{'doc_id':doc['doc_id']})
        self.assertTrue(validate(t,final,env)['passed'])
        final['answer']=final['answer'].replace('2024','2025')
        self.assertFalse(validate(t,final,env)['passed'])

    def test_read_pagination_really_requires_observing_another_page(self):
        t=task('val','pagination',0);env=Environment(t)
        d=next(d for d in t['documents'] if '操作规范' in d['title'])
        self.assertIn('error',env.run('read',{'doc_id':d['doc_id']}))
        env.run('list',{})
        page=env.run('read',{'doc_id':d['doc_id'],'limit':40})
        self.assertEqual(len(page['segments']),2)
        self.assertEqual(page['next_offset'],2)
        self.assertNotIn((d['doc_id'],'line:5'),env.delivered)

    def test_executor_observations_are_appended_with_matching_call_ids(self):
        t=task('test','lookup',0)
        def complete(messages,tools):
            if len(messages)==2:
                import re
                code=re.search(r'EQ-[a-f0-9]+',t['question']).group()
                return {'message':{'tool_calls':[{'id':'call_real','function':{'name':'search','arguments':json.dumps({'query':code})}}]},'stop_reason':'tool_calls'}
            self.assertEqual(messages[-1]['role'],'tool')
            self.assertEqual(messages[-1]['tool_call_id'],'call_real')
            hit=json.loads(messages[-1]['content'])['hits'][0]
            final={'status':'answerable','answer':hit['text'],'citations':[{'doc_id':hit['doc_id'],'locator':hit['locator'],'quote':hit['text']}]}
            return {'message':{'content':json.dumps(final)},'stop_reason':'stop'}
        result=run(t,complete)
        self.assertTrue(result['passed']);self.assertEqual(len(result['calls']),1)

    def test_textual_simulation_is_not_a_tool_execution(self):
        t=task('train','lookup',2)
        r=run(t,lambda *_:{'message':{'content':'search返回了正确答案，然后read也成功了。'},'stop_reason':'stop'})
        self.assertFalse(r['passed']);self.assertEqual(r['calls'],[])

    def test_headings_are_allowed_only_when_bound_to_the_correct_complete_fact(self):
        from model.distillation.tool_learning.scoring import validate as audited
        t=task('val','pagination',1);env=Environment(t);env.run('list',{})
        d=next(d for d in t['documents'] if '操作规范' in d['title'])
        for offset in [0,2,4]:env.run('read',{'doc_id':d['doc_id'],'offset':offset})
        start,stop=t['expected_clauses']
        final={'status':'answerable','answer':'开机前：'+start+'关机前：'+stop,
               'citations':[{'doc_id':d['doc_id'],'locator':f'line:{i+1}','quote':d['segments'][i]} for i in [0,4]]}
        self.assertFalse(validate(t,final,env)['passed'])
        self.assertTrue(audited(t,final,env)['passed'])
        final['answer']='开机前：'+stop+'关机前：'+start
        self.assertFalse(audited(t,final,env)['passed'])

    def test_split_documents_and_entities_are_disjoint(self):
        groups=[]
        for split in ['train','val','test']:
            rows=[task(split,f,0) for f in ['lookup','two_hop','empty_retry','time']]
            groups.append({d['doc_id'] for r in rows for d in r['documents']})
        self.assertFalse(groups[0]&groups[1]);self.assertFalse(groups[0]&groups[2])


if __name__=='__main__':unittest.main()
