"""Regression for dropped compound requests, accidental cancellation and status reads.

The business examples are fictional; no real conversation, actor or DB is used.
"""
import tempfile,unittest
from pathlib import Path
from unittest.mock import Mock,patch

from langgraph.checkpoint.memory import MemorySaver
from agent.app.domain.user.models import UserContext
from agent.app.planning.checkpoint import FileCheckpoints
from agent.app.planning.conversation import PlanningConversation
from agent.app.planning.engine import PlanningEngine
from agent.app.planning.planner import PlannerReply,ScriptedPlanner
from agent.app.planning.sandbox import sandbox_backend
from agent.app.planning.schema import Goal,LeaveInputs
from agent.app.semantics.context import semantic_context
from agent.app.semantics.interpreter import SemanticInterpreter,validate_context
from agent.app.semantics.routing import planning_decision,explicit_cancellation,draft_status_question
from agent.app.semantics.schema import SemanticDecision
from model.distillation.semantics.data import decision,task


class PlanningFollowupTests(unittest.IsolatedAsyncioTestCase):
    def test_program_control_does_not_wait_for_optional_summary_model(self):
        from agent.app.workflows.chat_nodes.summarize import create_summarize_node
        from agent.app.workflows.retention import retention_plan
        messages=[{'role':'user' if i%2==0 else 'assistant','content':'合成历史消息'} for i in range(40)]
        self.assertTrue(retention_plan(messages,0)['should_summarize'])
        model=Mock();model.invoke.side_effect=AssertionError('program-only control must not request a summary model')
        for source in ['program_owned_draft_status','program_explicit_control','program_labeled_leave_update','program_confirmation_guidance']:
            result=create_summarize_node(model)['summarize']({'messages':messages,'semantic_usage':{'requests':0,'source':source}})
            self.assertEqual(result,{})
        model.invoke.assert_not_called();self.assertEqual(len(messages),40)
    def test_intent_context_omits_repeated_evidence_without_losing_user_or_slots(self):
        from agent.app.semantics.context import semantic_context
        source='请补充假别。\n\n已读取的资料原文：\n'+'制度正文'*500
        ctx=semantic_context('年假',history=[{'role':'user','content':'原因是办理个人证件'},
            {'role':'assistant','content':source}],active_task={'kind':'leave','slots':{'reason':'办理个人证件'},'missing':['leave_type']})
        self.assertLess(len(ctx['history'][-1]['content']),240)
        self.assertIn('请补充假别',ctx['last_question']);self.assertNotIn('制度正文',ctx['last_question'])
        self.assertEqual(ctx['history'][0]['content'],'原因是办理个人证件')
        self.assertEqual(ctx['active_task']['slots']['reason'],'办理个人证件')

    def test_labeled_fields_resolve_all_clauses_and_never_drop_an_extra_task(self):
        from agent.app.semantics.slots import labeled_leave_update
        ctx={'today':'2030-03-03','active_task':{'kind':'leave','slots':{'reason':'家庭事务','start_date':'2030-03-04'},'status':'waiting_input'}}
        self.assertEqual(labeled_leave_update({**ctx,'message':'假别是年假，结束日期：2030-03-05，原因不变'}),{'leave_type':'年假','end_date':'2030-03-05'})
        self.assertEqual(labeled_leave_update({**ctx,'message':'原因改为年假额度不足'}),{'reason':'年假额度不足'})
        self.assertEqual(labeled_leave_update({**ctx,'message':'开始日期改为2030-02-30'}),{'start_date':''})
        for text in ['假别是年假，帮我订酒店','原因是家庭事务，然后查公司简介','假别不是年假','开始日期不要改为2030-03-05',
                     '假别是年假，结束日期也是下个月','请翻译“原因改为家庭事务”']:
            self.assertIsNone(labeled_leave_update({**ctx,'message':text}),text)
    def test_placeholder_is_missing_and_policy_subject_is_not_a_leave_type(self):
        from agent.app.planning.input_grounding import ground_leave_inputs,literal_slots
        from agent.app.semantics.slots import canonicalize_slots
        self.assertEqual(LeaveInputs(leave_type='请假').leave_type,'')
        p=canonicalize_slots(SemanticDecision.model_validate(decision('leave',{'leave_type':'请假'})),semantic_context('我要请假'))
        self.assertEqual(p.tasks[0].slots,{})
        msg='查年假制度，并且明天请一个假，原因是办理个人证件'
        fields,_=ground_leave_inputs({'leave_type':'年假'},msg,today='2030-03-03')
        self.assertEqual(fields['leave_type'],'')
        self.assertEqual(fields['start_date'],'2030-03-04')
        self.assertEqual(fields['reason'],'办理个人证件')
        fields,_=literal_slots('查年假制度，并且明天请一天病假，原因是身体不适',today='2030-03-03')
        self.assertEqual(fields['leave_type'],'病假');self.assertEqual(fields['end_date'],'2030-03-04')

    def test_repeated_partial_interpretations_keep_both_explicit_tasks_and_slots(self):
        msg='我要查询一下公司的年假制度，并且明天请一个假，给我请假模板吗，我请假的理由是办理个人证件'
        client=Mock();client.request_json.side_effect=[PlannerReply(decision('lookup',topics=[['年假']]),3)]*2
        parsed,usage=SemanticInterpreter(client).interpret(semantic_context(msg,today='2030-03-03'))
        self.assertEqual({t.kind for t in parsed.tasks},{'lookup','leave'})
        leave=next(t for t in parsed.tasks if t.kind=='leave')
        self.assertEqual(leave.slots,{'start_date':'2030-03-04','reason':'办理个人证件'})
        self.assertEqual(usage['source'],'program_explicit_compound_after_rejected_model')
        goal=planning_decision(parsed,msg).goal
        self.assertEqual(goal.kind,'leave_preparation');self.assertIn('leave_type',goal.missing_inputs())

    def test_reading_policy_does_not_satisfy_a_compound_request_in_either_direction(self):
        context=semantic_context('查年假制度，并且我明天请一天假，原因是家庭事务',today='2030-03-03')
        for parsed in [decision('lookup',topics=[['年假']]),decision('leave',{'reason':'家庭事务'})]:
            with self.subTest(parsed=parsed),self.assertRaises(ValueError):
                validate_context(SemanticDecision.model_validate(parsed),context)
        from agent.app.semantics.obligations import compound_request_recovery
        for text in ['查年假制度，并且明天请假，然后帮我订酒店','查年假制度并且给同事申请请假','请把“查年假制度，并且明天请假”翻译成英文',
                     '我不想请假，帮我查年假制度','查年假制度，并且明天请假，给我发邮件']:
            self.assertIsNone(compound_request_recovery(semantic_context(text),None))

    def test_cancellation_requires_a_current_explicit_command(self):
        yes=['取消','取消当前草稿','取消当前任务','停止当前任务','不办了，取消这次操作','这份未提交的草稿不要了','先放弃这次准备中的申请','不继续申请了，取消草稿']
        no=['我的请假草稿呢','继续','不要取消当前计划','取消是什么意思','取消已经提交的申请LEAVE_123','请把“取消当前草稿”翻译一下','我说过取消吗？']
        for text in yes:self.assertTrue(explicit_cancellation(text),text)
        for text in no:self.assertFalse(explicit_cancellation(text),text)
        ctx=semantic_context('我的请假草稿呢',active_task={'kind':'lookup','status':'completed'})
        with self.assertRaisesRegex(ValueError,'CANCELLATION_NOT_EXPLICIT'):
            validate_context(SemanticDecision.model_validate(decision(act='cancel')),ctx)
        self.assertTrue(draft_status_question('我的请假草稿呢'))

    async def test_status_question_does_not_call_model_or_cancel_the_saved_plan(self):
        from agent.app.workflows.chat_agent import build_chat_graph
        actor=UserContext(user_id='synthetic_employee',name='合成员工',role='employee')
        with tempfile.TemporaryDirectory() as root,sandbox_backend(root,actor) as (backend,db):
            store=FileCheckpoints(Path(root)/'plans');engine=PlanningEngine(ScriptedPlanner([]),backend,store,backend_label='sandbox')
            saved=engine.create(Goal(kind='leave_preparation',objective='准备请假草稿',evidence_requirements=[['请假']],inputs={'reason':'办理个人证件'}),actor)
            interpreter=Mock();interpreter.interpret.side_effect=AssertionError('status must not invoke a model')
            # Save the original load method so the temporary store can still use it.
            original_load=FileCheckpoints.load
            def load_owned(_self,run_id,owner):return original_load(store,run_id,owner)
            with patch.object(FileCheckpoints,'load',load_owned):
                graph=build_chat_graph(Mock(),MemorySaver(),semantic_enabled=True,semantic_interpreter=interpreter)
                result=await graph.ainvoke({'user':actor.model_dump(),'messages':[],'user_message':'我的请假草稿呢',
                    'planning_mode':True,'planning_run_id':saved.run_id},{'configurable':{'thread_id':'synthetic_status'}})
            self.assertEqual(result['current_task'],'draft_status');self.assertEqual(result['planning_run_id'],saved.run_id)
            self.assertIn('办理个人证件',result['response']);self.assertIn('假别',result['response'])
            self.assertEqual(store.load(saved.run_id,actor.user_id).status,'waiting_input')
            interpreter.interpret.assert_not_called();self.assertEqual(db.audit(),[])

    def test_controller_rejects_cancel_without_a_cancel_request(self):
        actor=UserContext(user_id='synthetic_employee',name='合成员工',role='employee')
        with tempfile.TemporaryDirectory() as root,sandbox_backend(root,actor) as (backend,db):
            store=FileCheckpoints(Path(root)/'plans');engine=PlanningEngine(ScriptedPlanner([]),backend,store,backend_label='sandbox')
            saved=engine.create(Goal(kind='evidence_lookup',objective='查年假制度',evidence_requirements=[['年假']]),actor)
            with self.assertRaisesRegex(ValueError,'CANCELLATION_NOT_EXPLICIT'):
                PlanningConversation(engine).turn('我的请假草稿呢',actor,saved.run_id,interpretation={
                    'decision':{'action':'cancel'},'usage':{'requests':1,'reported_tokens':3},'tasks':[]})
            self.assertNotEqual(store.load(saved.run_id,actor.user_id).status,'cancelled');self.assertEqual(db.audit(),[])

    def test_document_child_reads_while_leave_is_missing_and_is_not_run_twice(self):
        actor=UserContext(user_id='synthetic_employee',name='合成员工',role='employee')
        plan={'steps':[{'id':'s','tool':'search','arguments':{'query':'年假'}},
                       {'id':'r','tool':'read','arguments':{'doc_id':{'$ref':'s.hits.0.doc_id'}},'depends_on':['s']}]}
        msg='查年假制度，并且2030-03-04请假，原因是办理个人证件'
        parsed=SemanticDecision.model_validate(decision(tasks=[task('lookup',topics=[['年假']]),task('leave',{'start_date':'2030-03-04','reason':'办理个人证件'})]))
        with tempfile.TemporaryDirectory() as root,sandbox_backend(root,actor) as (backend,db):
            planner=ScriptedPlanner([plan]);store=FileCheckpoints(Path(root)/'plans');engine=PlanningEngine(planner,backend,store,backend_label='sandbox')
            service=PlanningConversation(engine)
            first=service.turn(msg,actor,interpretation={'decision':planning_decision(parsed,msg).model_dump(),
                'usage':{'requests':1,'reported_tokens':3},'tasks':[t.model_dump() for t in parsed.tasks]})
            self.assertEqual(first['planning_summary']['status'],'waiting_input')
            self.assertEqual(first['planning_summary']['independent_lookup']['status'],'completed')
            self.assertTrue(first['citations']);self.assertIn('办理个人证件',first['task_result'])
            before=first['planning_summary']['counters'].copy()
            again=service.turn('继续',actor,first['planning_run_id'])
            self.assertEqual(again['planning_summary']['counters'],before)
            self.assertEqual(planner.calls,1);self.assertEqual(db.audit(),[])

    def test_unexecuted_empty_collection_can_continue_after_semantic_code_upgrade(self):
        actor=UserContext(user_id='synthetic_employee',name='合成员工',role='employee')
        with tempfile.TemporaryDirectory() as root,sandbox_backend(root,actor) as (backend,db):
            store=FileCheckpoints(Path(root)/'plans');engine=PlanningEngine(ScriptedPlanner([]),backend,store,backend_label='sandbox')
            saved=engine.create(Goal(kind='leave_preparation',objective='我要请假',evidence_requirements=[['请假']],inputs={'leave_type':'请假'}),actor)
            saved.provenance['semantic_contract']={'tasks':[task('leave',{'leave_type':'请假'})]}
            saved.provenance['source_sha256']['agent/app/semantics/interpreter.py']='old-code'
            saved.counters.model_calls=1;saved.counters.goal_model_calls=1;saved.counters.goal_calls=1
            store.save(saved)
            result=PlanningConversation(engine).turn('年假',actor,saved.run_id,interpretation={
                'decision':{'action':'update','changes':{'leave_type':'年假'}},'usage':{'requests':1,'reported_tokens':3},'tasks':[task('leave',{'leave_type':'年假'})]})
            self.assertNotEqual(result['planning_run_id'],saved.run_id)
            self.assertEqual(result['planning_summary']['goal']['inputs']['leave_type'],'年假')
            self.assertEqual(result['planning_summary']['counters']['model_calls'],2)
            self.assertEqual(store.load(saved.run_id,actor.user_id).provenance['source_sha256']['agent/app/semantics/interpreter.py'],'old-code')
            self.assertEqual(db.audit(),[])

    def test_migration_does_not_rebind_existing_factual_fields(self):
        actor=UserContext(user_id='synthetic_employee',name='合成员工',role='employee')
        with tempfile.TemporaryDirectory() as root,sandbox_backend(root,actor) as (backend,db):
            store=FileCheckpoints(Path(root)/'plans');engine=PlanningEngine(ScriptedPlanner([]),backend,store,backend_label='sandbox')
            saved=engine.create(Goal(kind='leave_preparation',objective='我要请假，原因是家庭事务',evidence_requirements=[['请假']],inputs={'reason':'家庭事务'}),actor)
            saved.provenance['semantic_contract']={'tasks':[task('leave',{'reason':'家庭事务'})]}
            saved.provenance['source_sha256']['agent/app/semantics/interpreter.py']='old-code';store.save(saved)
            with self.assertRaisesRegex(ValueError,'checkpoint_code_changed'):
                PlanningConversation(engine).turn('继续',actor,saved.run_id)
            self.assertEqual(db.audit(),[])

    def test_weekend_business_failure_preserves_fields_and_reads_independent_policy(self):
        actor=UserContext(user_id='synthetic_employee',name='合成员工',role='employee')
        plan={'steps':[{'id':'s','tool':'search','arguments':{'query':'年假'}},
                       {'id':'r','tool':'read','arguments':{'doc_id':{'$ref':'s.hits.0.doc_id'}},'depends_on':['s']}]}
        slots={'leave_type':'年假','start_date':'2030-03-03','end_date':'2030-03-03','reason':'办理个人证件'}
        msg='查年假制度，并且2030-03-03当天请年假，原因是办理个人证件'
        parsed=SemanticDecision.model_validate(decision(tasks=[task('lookup',topics=[['年假']]),task('leave',slots)]))
        with tempfile.TemporaryDirectory() as root,sandbox_backend(root,actor) as (backend,db):
            planner=ScriptedPlanner([plan]);engine=PlanningEngine(planner,backend,FileCheckpoints(Path(root)/'plans'),backend_label='sandbox')
            result=PlanningConversation(engine).turn(msg,actor,interpretation={'decision':planning_decision(parsed,msg).model_dump(),
                'usage':{'requests':1,'reported_tokens':3},'tasks':[t.model_dump() for t in parsed.tasks]})
            self.assertEqual(result['planning_summary']['status'],'waiting_input')
            self.assertIn('没有工作日',result['task_result']);self.assertIn('办理个人证件',result['task_result'])
            self.assertTrue(result['citations']);self.assertFalse(result['planning_summary'].get('confirmation'))
            self.assertEqual(planner.calls,1);self.assertEqual(db.audit(),[])


if __name__=='__main__':unittest.main()
