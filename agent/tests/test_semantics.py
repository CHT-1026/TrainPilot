"""Context, meaning-to-execution boundaries and independent task coverage regressions."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from langgraph.checkpoint.memory import MemorySaver

from agent.app.domain.user.models import UserContext
from agent.app.planning.checkpoint import FileCheckpoints
from agent.app.planning.conversation import PlanningConversation
from agent.app.planning.engine import PlanningEngine
from agent.app.planning.planner import PlannerReply, ScriptedPlanner
from agent.app.planning.sandbox import sandbox_backend
from agent.app.planning.schema import Goal
from agent.app.semantics.context import semantic_context
from agent.app.semantics.interpreter import SemanticInterpreter, validate_context
from agent.app.semantics.routing import planning_decision, route
from agent.app.semantics.schema import SemanticDecision
from model.distillation.semantics.data import decision, task, generate
from model.distillation.semantics.metrics import score


class SemanticTests(unittest.IsolatedAsyncioTestCase):
    def test_lookup_cannot_hide_leave_fields_or_forge_actor(self):
        with self.assertRaises(ValueError):
            Goal(kind="evidence_lookup", objective="查制度并准备草稿", evidence_requirements=[["年假"]], inputs={"leave_type":"年假"})
        for payload in [decision("lookup", {"reason":"搬家"}, [["年假"]]),
                        decision("leave", {"user_id":"manager"}), decision("mine", topics=[["年假"]]),
                        {**decision("leave"), "completed": True}, decision("lookup")]:
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                SemanticDecision.model_validate(payload)

    def test_context_preserves_question_and_removes_only_duplicate_current_turn(self):
        question="之前的说明"*45+"请补充请假原因。"
        ctx=semantic_context("陪家人复查",history=[{"role":"assistant","content":question}, {"role":"user","content":"陪家人复查"}],
                             active_task={"kind":"leave","missing":["reason"]},today="2026-12-11")
        self.assertEqual(ctx["last_question"],question)
        self.assertEqual(len(ctx["history"]),1)
        self.assertNotIn("user_id",ctx)
        self.assertEqual(ctx["message"],"陪家人复查")

    def test_original_request_draft_guard_requires_bounded_repair(self):
        msg="查年假制度、我的申请并检查冲突，准备2040年4月2日到4月4日的年假草稿"
        replies=[decision("lookup",topics=[["年假"]]), decision(tasks=[task("lookup",topics=[["年假"]]),task("mine"),task("leave",{"leave_type":"年假","start_date":"2040-04-02","end_date":"2040-04-04"})])]
        client=Mock();client.request_json.side_effect=[PlannerReply(p,3) for p in replies]
        interpreted,usage=SemanticInterpreter(client).interpret(semantic_context(msg))
        self.assertEqual([t.kind for t in interpreted.tasks],["lookup","mine","leave"])
        self.assertEqual(usage["requests"],2)
        self.assertEqual(usage["reported_tokens"],6)
        self.assertEqual(usage["attempts"][0]["code"],"EXPLICIT_DRAFT_OBLIGATION_MISSING")

    def test_question_or_quoted_leave_is_not_forced_into_business(self):
        for msg in ["我不想请年假，只想看规定", "请把“准备年假草稿”翻译成英文", "准备年假申请是什么意思？", "请把“可以帮我办理请假手续吗”改写成书面语"]:
            kind="lookup" if "规定" in msg else "chat"
            parsed=SemanticDecision.model_validate(decision(kind,topics=[["年假"]] if kind=="lookup" else [],act="request" if kind=="lookup" else "chat"))
            validate_context(parsed,semantic_context(msg))

    def test_polite_explicit_leave_request_repairs_chat_without_executing_a_rule_route(self):
        client=Mock();client.request_json.side_effect=[PlannerReply(decision('chat',act='chat'),3),PlannerReply(decision('leave'),5)]
        parsed,usage=SemanticInterpreter(client).interpret(semantic_context('能帮我办理请假手续吗，信息我逐项告诉你'))
        self.assertEqual(parsed.tasks[0].kind,'leave')
        self.assertEqual(usage['requests'],2)
        self.assertEqual(usage['attempts'][0]['code'],'EXPLICIT_DRAFT_OBLIGATION_MISSING')
        self.assertIn('必须保留leave',client.request_json.call_args.args[1]['feedback']['instruction'])
        ctx=semantic_context('能帮我讲讲办理请假手续的流程吗？')
        validate_context(SemanticDecision.model_validate(decision('lookup',topics=[['请假']])),ctx)
        for text in ['麻烦你处理一下我的休假申请，我分几次说','我想把请假申请办一下，可以协助我吗']:
            with self.assertRaisesRegex(ValueError,'EXPLICIT_DRAFT_OBLIGATION_MISSING'):
                validate_context(SemanticDecision.model_validate(decision(act='clarify',question='请说明具体任务')),semantic_context(text))

    def test_rejected_models_can_only_recover_a_pure_type_for_a_missing_field(self):
        client=Mock();client.request_json.side_effect=[PlannerReply(decision('leave',act='answer'),3),PlannerReply(decision('leave',act='answer'),5)]
        context=semantic_context('我这回申请的是婚假',active_task={'kind':'leave','slots':{'reason':'家庭事务'},'status':'waiting_input','missing':['leave_type','start_date','end_date'],'confirmation':False})
        parsed,usage=SemanticInterpreter(client).interpret(context)
        self.assertEqual(parsed.act,'answer');self.assertEqual(parsed.tasks[0].slots,{'leave_type':'婚假'})
        self.assertEqual(usage['source'],'program_literal_type_answer_after_rejected_model')
        from agent.app.semantics.slots import literal_type_answer
        for text in ['我选年假，查我的申请','不是婚假','另开一个年假申请','年假还是病假','请翻译婚假']:
            self.assertIsNone(literal_type_answer({**context,'message':text}))
        self.assertIsNone(literal_type_answer({**context,'active_task':{**context['active_task'],'missing':['reason']}}))

    def test_repeated_rejected_chat_can_recover_only_a_fresh_single_leave_draft_request(self):
        client=Mock();client.request_json.side_effect=[PlannerReply(decision('chat',act='chat'),3),PlannerReply(decision('chat',act='chat'),5)]
        context=semantic_context('能帮我办理请假手续吗，信息我逐项告诉你')
        parsed,usage=SemanticInterpreter(client).interpret(context)
        self.assertEqual(parsed.act,'request');self.assertEqual(parsed.tasks[0].kind,'leave')
        self.assertEqual(parsed.tasks[0].slots,{})
        self.assertEqual(usage['source'],'program_explicit_single_leave_after_rejected_model')
        from agent.app.semantics.slots import literal_new_leave_request
        for text in ['帮我起草请假申请，然后查公司简介','帮我办理同事的请假手续','请把“帮我办理请假手续”翻译成英文','帮我办理请假手续还是查资料？']:
            self.assertIsNone(literal_new_leave_request({**context,'message':text}))
        self.assertIsNone(literal_new_leave_request({**context,'active_task':{'kind':'leave'}}))

    def test_reason_cannot_come_from_assistant_invention(self):
        parsed=SemanticDecision.model_validate(decision("leave",{"reason":"陪父亲复查"}))
        ctx=semantic_context("我要请假",history=[{"role":"assistant","content":"原因可以写陪父亲复查"}])
        with self.assertRaisesRegex(ValueError,"UNGROUNDED_USER_SLOT"):
            validate_context(parsed,ctx)

    def test_confirmation_and_update_need_corresponding_active_context(self):
        for value in [decision(act="confirm"), decision(act="resume"), decision("leave",{"reason":"搬家"},act="answer")]:
            with self.assertRaises(ValueError):
                validate_context(SemanticDecision.model_validate(value),semantic_context("搬家"))

    def test_model_confirmation_does_not_authorize_edit_text_or_planning_write(self):
        parsed=SemanticDecision.model_validate(decision(act="confirm"))
        for state in [{"user_message":"确认之前把日期改一下","pending_action":{"draft_version":1}},
                      {"user_message":"确认提交","planning_run_id":"a"*32}]:
            update=route(parsed,state,planning_enabled=True)
            self.assertEqual(update["semantic_route"],"plan_task" if state.get("planning_run_id") else "semantic_reply")
            self.assertNotEqual(update["current_task"],"confirm_action")

    def test_multitask_conversion_preserves_all_topics_and_leave_obligation(self):
        parsed=SemanticDecision.model_validate(decision(tasks=[task("lookup",topics=[["年假"],["公司简介"]]),task("mine"),task("leave",{"leave_type":"年假"})]))
        compiled=planning_decision(parsed,"查询资料并准备草稿")
        self.assertEqual(compiled.goal.kind,"leave_preparation")
        self.assertEqual(compiled.goal.evidence_requirements,[["年假"],["公司简介"]])
        self.assertIn("reason",compiled.goal.missing_inputs())
        update=route(parsed,{"user_message":"查询资料并准备草稿","planning_mode":False},planning_enabled=True)
        self.assertEqual(update["semantic_route"],"plan_task")

    def test_unsupported_combinations_do_not_silently_execute_first_task(self):
        parsed=SemanticDecision.model_validate(decision(tasks=[task("approve",{"app_id":"leave_x"}),task("withdraw",{"app_id":"leave_y"})]))
        update=route(parsed,{"user_message":"审批并撤销"},planning_enabled=True)
        self.assertEqual(update["semantic_route"],"semantic_reply")

    def test_new_leave_does_not_inherit_old_draft_and_side_lookup_keeps_plan(self):
        state={"user_message":"另外帮我请假","conversation_context":{"accumulated_extracted_info":{"reason":"旧申请原因"}},"planning_mode":False}
        updated=route(SemanticDecision.model_validate(decision("leave")),state,planning_enabled=True)
        self.assertEqual(updated["conversation_context"]["accumulated_extracted_info"],{})
        state.update(user_message="草稿先放着，查一下公司简介",planning_mode=True,planning_run_id="a"*32)
        updated=route(SemanticDecision.model_validate(decision("lookup",topics=[["公司简介"]])),state,
                      planning_enabled=True,active_task={"kind":"leave"})
        self.assertEqual(updated["semantic_route"],"plan_side_lookup")
        self.assertNotIn("planning_run_id",updated)

    def test_new_ordinary_leave_detaches_previous_plan_when_checkbox_is_off(self):
        state={"user_message":"另外帮我新开一份请假申请","planning_mode":False,"planning_run_id":"a"*32,
               "planning_summary":{"status":"awaiting_confirmation"},"conversation_context":{"accumulated_extracted_info":{"reason":"旧事由"}}}
        update=route(SemanticDecision.model_validate(decision("leave")),state,planning_enabled=True,active_task={"kind":"leave"})
        self.assertEqual(update["current_task"],"submit_application")
        self.assertEqual(update["planning_run_id"],"")
        self.assertEqual(update["planning_summary"],{})
        self.assertIsNone(update["pending_action"])
        self.assertEqual(update["conversation_context"]["accumulated_extracted_info"],{})

    def test_field_edits_do_not_revoke_independent_document_obligations(self):
        from agent.app.planning.contracts import retain_semantic_documents
        goal=Goal(kind="leave_preparation",objective="改成病假",evidence_requirements=[["病假"]],inputs={"leave_type":"病假"})
        preserved=retain_semantic_documents(goal,{"semantic_contract":{"tasks":[task("lookup",topics=[["年假"],["公司简介"]])]}})
        self.assertEqual(preserved.evidence_requirements,[["病假"],["年假"],["公司简介"]])

    def test_literal_fields_and_comment_boundaries_are_canonicalized_without_new_intent(self):
        from agent.app.semantics.slots import canonicalize_slots
        parsed=SemanticDecision.model_validate(decision("leave"))
        fixed=canonicalize_slots(parsed,semantic_context("最近打算休年假，具体日期等会告诉你"))
        self.assertEqual(fixed.tasks[0].slots,{"leave_type":"年假"})
        parsed=SemanticDecision.model_validate(decision("approve",{"app_id":"leave_x","decision":"通过","comments":"材料齐全，先显示预览"}))
        fixed=canonicalize_slots(parsed,semantic_context("通过leave_x，审批意见：材料齐全，先显示预览"))
        self.assertEqual(fixed.tasks[0].slots["comments"],"材料齐全")
        parsed=SemanticDecision.model_validate(decision("approve",{"comments":"信息不足，暂时无法批准"}))
        self.assertEqual(canonicalize_slots(parsed,semantic_context("审批意见：信息不足，暂时无法批准")).tasks[0].slots["comments"],"信息不足，暂时无法批准")
        from agent.app.planning.input_grounding import literal_slots
        self.assertNotIn("reason",literal_slots("改成婚假，日期和原因照旧")[0])
        self.assertNotIn("reason",literal_slots("假别改为病假，原因不变")[0])
        self.assertEqual(literal_slots("主要为了办理房屋交接手续")[0]["reason"],"办理房屋交接手续")
        self.assertEqual(literal_slots("前面的理由换成处理家庭事务，其他内容照旧")[0]["reason"],"处理家庭事务")

    def test_nonexplicit_model_confirmation_is_repaired_before_any_dispatch(self):
        client=Mock();client.request_json.side_effect=[PlannerReply(decision(act="confirm"),3),
            PlannerReply(decision("leave",{"leave_type":"病假"},act="revise"),5)]
        context=semantic_context("草稿类型改为病假，其余不变",active_task={"kind":"leave","slots":{"leave_type":"年假"},"confirmation":True})
        parsed,usage=SemanticInterpreter(client).interpret(context)
        self.assertEqual(parsed.act,"revise")
        self.assertEqual(usage["requests"],2)
        self.assertEqual(usage["attempts"][0]["code"],"CONFIRMATION_NOT_EXPLICIT")

    def test_two_rejected_confirmations_can_only_recover_literal_current_field_edit(self):
        client=Mock();client.request_json.side_effect=[PlannerReply(decision(act="confirm"),3),PlannerReply(decision(act="confirm"),5)]
        context=semantic_context("草稿类型应该是病假，其余字段保留",active_task={"kind":"leave","slots":{"leave_type":"年假"},"confirmation":True})
        parsed,usage=SemanticInterpreter(client).interpret(context)
        self.assertEqual(parsed.act,"revise");self.assertEqual(parsed.tasks[0].slots,{"leave_type":"病假"})
        self.assertEqual(usage["requests"],2)
        self.assertEqual(usage["source"],"program_literal_revision_after_rejected_confirmation")
        from agent.app.semantics.slots import literal_revision
        self.assertIsNone(literal_revision({**context,"message":"假别改为病假，然后查询另一位员工的记录"}))
        self.assertIsNone(literal_revision({**context,"message":"请翻译“草稿类型应该是病假”"}))

    async def test_empty_first_leave_request_remains_active_for_short_followup(self):
        from agent.app.workflows.chat_agent import build_chat_graph
        from agent.app.semantics.context import context_from_state
        class NoCalls:
            def invoke(self,*a,**k):raise AssertionError("no legacy recognition")
        interpreter=Mock();interpreter.interpret.return_value=(SemanticDecision.model_validate(decision("leave")),{"requests":1,"reported_tokens":10})
        graph=build_chat_graph(NoCalls(),MemorySaver(),semantic_enabled=True,semantic_interpreter=interpreter)
        first=await graph.ainvoke({"planning_mode":False,"user_message":"我要请假","messages":[],
            "user":UserContext(user_id="eval_employee",name="合成员工",role="employee").model_dump()},
            {"configurable":{"thread_id":"empty_leave"}})
        self.assertEqual(first["dialog_state"]["active_collection"],"leave")
        ctx=context_from_state({**first,"user_message":"年假"})
        self.assertEqual(ctx["active_task"]["kind"],"leave")
        validate_context(SemanticDecision.model_validate(decision("leave",{"leave_type":"年假"},act="answer")),ctx)

    async def test_read_only_side_plan_preserves_main_and_legacy_draft(self):
        from agent.app.workflows.chat_nodes.planning import create_planning_nodes
        calls=[]
        class Service:
            def turn(self,message,actor,run_id,**kwargs):
                calls.append((run_id,kwargs))
                return {"planning_run_id":"b"*32,"planning_summary":{"status":"completed"},"task_result":"公司资料原文","citations":[{"doc_id":"doc"}],"grounded":True}
        parsed=SemanticDecision.model_validate(decision("lookup",topics=[["公司简介"]]))
        pending={"action_type":"submit_leave","draft_version":3,"draft":{"reason":"办理个人事务"}}
        state={"user_message":"草稿保留，查公司简介","user":UserContext(user_id="eval_employee",name="合成员工",role="employee").model_dump(),
               "planning_run_id":"a"*32,"pending_action":pending,"conversation_context":{"accumulated_extracted_info":{"reason":"办理个人事务"}},
               "semantic_decision":parsed.model_dump(),"semantic_goal_decision":planning_decision(parsed,"查公司简介").model_dump(),
               "semantic_usage":{"requests":1,"reported_tokens":10}}
        result=await create_planning_nodes(conversation_factory=Service)["plan_side_lookup"](state)
        self.assertEqual(calls[0][0],None)
        self.assertEqual(result["planning_run_id"],"a"*32)
        self.assertEqual(result["pending_action"],pending)
        self.assertEqual(result["conversation_context"],state["conversation_context"])
        self.assertEqual(result["planning_summary"]["scope"],"read_only_side_lookup")

    async def test_read_batch_keeps_lookup_year_and_executes_each_requested_read(self):
        from agent.app.workflows.chat_nodes.semantic import create_semantic_nodes
        observed=[]
        def retrieve(state):
            observed.append(("lookup",state["semantic_query"]))
            return {"task_result":"旧版制度原文","grounded":True,"citations":[{"doc_id":"synthetic_2024"}]}
        def answer(state):return {}
        def query(state):observed.append(("mine",""));return {"task_result":"本人合成申请列表"}
        parsed=decision(tasks=[task("lookup",topics=[["年假"]],as_of="2024-12-31"),task("mine")])
        result=await create_semantic_nodes({"retrieve":retrieve,"answer":answer,"query":query})["semantic_read_batch"]({"semantic_decision":parsed})
        self.assertEqual(observed,[("lookup","2024年 年假"),("mine","")])
        self.assertIn("旧版制度原文",result["task_result"])
        self.assertIn("本人合成申请列表",result["task_result"])

    def test_legacy_field_answer_does_not_start_an_unbound_plan_when_checkbox_changes(self):
        parsed=SemanticDecision.model_validate(decision("leave",{"reason":"搬家"},act="answer"))
        update=route(parsed,{"user_message":"搬家","planning_mode":True},planning_enabled=True,active_task={"kind":"leave"})
        self.assertEqual(update["current_task"],"submit_application")

    async def test_truncated_rag_recovers_authorized_excerpt_and_preserves_failure_trace(self):
        from agent.app.core.config import Settings
        from agent.app.workflows.chat_nodes.policy_qa import create_policy_nodes
        actor=UserContext(user_id="eval_employee",name="合成员工",role="employee")
        chunk={"doc_id":"fictional_company","chunk_id":"company_1","text":"公司简介：本公司为合成评测企业。","title":"合成公司简介","version":"v1"}
        settings=Settings(_env_file=None,rag_tool_calls=True,openai_api_base="http://127.0.0.1:1/v1",openai_model="test")
        with patch("agent.app.workflows.chat_nodes.policy_qa.get_settings",return_value=settings),\
             patch("agent.app.capabilities.retrieval.index_tools.IndexTools"),\
             patch("agent.app.capabilities.retrieval.tool_chat.run_tool_chat",return_value={"status":"output_truncated","final":None,"trace":[{"raw":"未通过校验的模型内容"}]}),\
             patch("agent.enterprise_rag.retrieval.retrieve",return_value={"chunks":[chunk],"debug":{"top_score":100}}) as retrieve_fixed:
            result=await create_policy_nodes(None)["answer"]({"user_message":"查公司简介","user":actor.model_dump(),"messages":[],
                "knowledge_namespace":"tools","retrieval_meta":{}})
        self.assertTrue(result["grounded"])
        self.assertEqual(result["answer_method"],"fixed_excerpt_after_tool_failure")
        self.assertIn("合成评测企业",result["task_result"])
        self.assertNotIn("未通过校验的模型内容",result["task_result"])
        self.assertEqual(result["knowledge_tool_trace"]["status"],"output_truncated")
        self.assertEqual(retrieve_fixed.call_args.kwargs["user"],actor)

    def test_reason_only_edit_revalidates_and_refreshes_without_second_model_plan(self):
        import json
        actor=UserContext(user_id="eval_employee",name="合成员工",role="employee")
        slots={"leave_type":"年假","start_date":"2030-03-04","end_date":"2030-03-05","reason":"办理家庭事务"}
        parsed=SemanticDecision.model_validate(decision("leave",slots))
        plan=json.loads((Path(__file__).resolve().parents[1]/"planning_examples/plans/leave_control.json").read_text(encoding="utf-8"))[0]
        usage={"requests":1,"reported_tokens":10,"attempts":[]}
        with tempfile.TemporaryDirectory() as root,sandbox_backend(root,actor) as (backend,db):
            planner=ScriptedPlanner([plan]);engine=PlanningEngine(planner,backend,FileCheckpoints(Path(root)/"runs"),backend_label="sandbox",enable_submission=True)
            service=PlanningConversation(engine)
            first=service.turn("我要请年假，开始2030-03-04，结束2030-03-05，原因：办理家庭事务",actor,
                interpretation={"decision":planning_decision(parsed,"请假").model_dump(),"usage":usage,"tasks":[t.model_dump() for t in parsed.tasks]})
            updated=SemanticDecision.model_validate(decision("leave",{"reason":"陪家人复查"},act="revise"))
            second=service.turn("原因改为陪家人复查，其他不变",actor,first["planning_run_id"],interpretation={
                "decision":planning_decision(updated,"修改原因").model_dump(),"usage":usage,"tasks":[t.model_dump() for t in updated.tasks]})
            self.assertEqual(second["planning_summary"]["draft"]["reason"],"陪家人复查")
            self.assertEqual(planner.calls,1)
            self.assertNotEqual(first["planning_summary"]["confirmation"],second["planning_summary"]["confirmation"])
            self.assertEqual(db.audit(),[])

    def test_precomputed_semantics_is_not_reinterpreted_and_missing_reason_cannot_complete(self):
        actor=UserContext(user_id="eval_employee",name="合成员工",role="employee")
        parsed=SemanticDecision.model_validate(decision(tasks=[task("lookup",topics=[["年假"]]),task("mine"),task("leave",{"leave_type":"年假","start_date":"2040-04-02","end_date":"2040-04-04"})]))
        msg="查年假制度、我的申请并检查冲突，准备2040年4月2日到4月4日的年假草稿"
        with tempfile.TemporaryDirectory() as root,sandbox_backend(root,actor) as (backend,db):
            engine=PlanningEngine(ScriptedPlanner([]),backend,FileCheckpoints(Path(root)/"runs"),backend_label="sandbox")
            interpreter=Mock();interpreter.interpret.side_effect=AssertionError("must not reinterpret")
            service=PlanningConversation(engine,interpreter=interpreter)
            result=service.turn(msg,actor,interpretation={"decision":planning_decision(parsed,msg).model_dump(),
                "usage":{"requests":1,"reported_tokens":123,"attempts":[{"accepted":True}]},"tasks":[t.model_dump() for t in parsed.tasks]})
            self.assertEqual(result["planning_summary"]["status"],"waiting_input")
            self.assertIn("请假原因",result["task_result"])
            self.assertEqual(result["planning_summary"]["counters"]["goal_model_calls"],1)
            self.assertEqual(result["planning_summary"]["counters"]["reported_tokens"],123)
            self.assertEqual(db.audit(),[])
            interpreter.interpret.assert_not_called()

    def test_independent_task_check_detects_goal_converter_dropping_mine(self):
        from agent.app.planning.verification import assess
        actor=UserContext(user_id="eval_employee",name="合成员工",role="employee")
        with tempfile.TemporaryDirectory() as root,sandbox_backend(root,actor) as (backend,db):
            engine=PlanningEngine(ScriptedPlanner([]),backend,FileCheckpoints(Path(root)/"runs"),backend_label="sandbox")
            state=engine.create(Goal(kind="evidence_lookup",objective="查制度及我的申请",evidence_requirements=[["年假"]]),actor)
            state.provenance["semantic_contract"]={"tasks":[task("lookup",topics=[["年假"]]),task("mine")]}
            checks=assess(state)
            self.assertFalse(checks["requested_task_1_mine"])
            state.checks=checks
            from agent.app.planning.compact import compact_context
            sent=compact_context(state)["checks"]
            self.assertNotIn("requested_task_1_mine",sent)
            self.assertIn("evidence_requirement_0",sent)
            self.assertFalse(state.checks["requested_task_1_mine"])

    async def test_graph_uses_semantic_entry_for_mine_even_when_planning_checked(self):
        from agent.app.workflows.chat_agent import build_chat_graph
        from agent.app.domain.common.results import ToolResult
        class NoCalls:
            async def ainvoke(self,*a,**k):raise AssertionError("ordinary intent model must not run")
            def invoke(self,*a,**k):raise AssertionError("ordinary intent model must not run")
        interpreter=Mock()
        interpreter.interpret.return_value=(SemanticDecision.model_validate(decision("mine")),{"requests":1,"reported_tokens":100})
        with patch("agent.app.workflows.chat_nodes.query.leave_service.mine",return_value=ToolResult.success(message="合成申请列表")):
            graph=build_chat_graph(NoCalls(),MemorySaver(),semantic_enabled=True,semantic_interpreter=interpreter)
            result=await graph.ainvoke({"planning_mode":True,"user_message":"查看我的申请","messages":[],
                "user":UserContext(user_id="eval_employee",name="合成员工",role="employee").model_dump()},
                {"configurable":{"thread_id":"semantic_mine"}})
        self.assertEqual(result["current_task"],"query")
        self.assertEqual(result["response"],"合成申请列表")
        interpreter.interpret.assert_called_once()

    def test_frozen_synthetic_splits_and_metric_ignore_task_order_not_omissions(self):
        train=generate("train",2); val=generate("val",2)
        self.assertFalse({r["group_id"] for r in train}&{r["group_id"] for r in val})
        gold=decision(tasks=[task("lookup",topics=[["年假"]]),task("mine")])
        self.assertTrue(score({**gold,"tasks":gold["tasks"][::-1]},gold)["passed"])
        self.assertFalse(score(decision("lookup",topics=[["年假"]]),gold)["passed"])


if __name__=="__main__":unittest.main()
