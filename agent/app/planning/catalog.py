"""A deliberately small, read-only tool surface; identities never come from model arguments."""
import json
from jsonschema import Draft202012Validator


def object_schema(properties, required=()):
    return {"type": "object", "properties": properties, "required": list(required), "additionalProperties": False}


STRING = {"type": "string", "minLength": 1}
DATE = {"type": "string", "pattern": r"^\d{4}-\d{2}-\d{2}$"}
SCHEMAS = {
    "search": object_schema({"query": STRING, "top_k": {"type": "integer", "minimum": 1, "maximum": 3}}, ["query"]),
    "read": object_schema({"doc_id": STRING, "offset": {"type": "integer", "minimum": 0},
                           "limit": {"type": "integer", "minimum": 1, "maximum": 2}}, ["doc_id"]),
    "list": object_schema({"keyword": {"type": "string"}, "offset": {"type": "integer", "minimum": 0}}),
    "my_leave_applications": object_schema({"limit": {"type": "integer", "minimum": 1, "maximum": 10},
                                           "offset": {"type": "integer", "minimum": 0}}),
    "check_leave_conflicts": object_schema({"start_date": DATE, "end_date": DATE}, ["start_date", "end_date"]),
    "prepare_leave_draft": object_schema({"leave_type": STRING, "start_date": DATE, "end_date": DATE,
                                          "reason": {"type": "string", "minLength": 2, "maxLength": 512}},
                                         ["leave_type", "start_date", "end_date", "reason"]),
}
DESCRIPTIONS = {
    "search": "在当前用户有权访问的真实资料中搜索；最多3条命中。先发现doc_id，再read。",
    "read": "读取已发现文档；默认及上限均为2段。next_offset非空时还有正文。最终证据必须经过read。",
    "list": "分页列出可访问资料目录；目录标题不作为正文证据。",
    "my_leave_applications": "查询调用者自己的请假申请与分页信息，不能指定其他用户。",
    "check_leave_conflicts": "按目标中的日期检查调用者所有有效申请是否冲突；不依赖列表页是否完整。",
    "prepare_leave_draft": "只生成内存草稿。须依赖read、my_leave_applications、check_leave_conflicts；不提交。",
}
RESULTS = {
    "search": {"hits": [{"doc_id": "string", "title": "string", "locator": "string", "text": "string"}]},
    "read": {"segments": [{"doc_id": "string", "locator": "string", "text": "string"}],
             "total_segments": "integer", "next_offset": "integer or null"},
    "list": {"documents": [{"doc_id": "string", "title": "string"}], "next_offset": "integer or null"},
    "my_leave_applications": {"items": [{"id": "string", "start_date": "date", "end_date": "date", "status": "string"}],
                              "total": "integer", "limit": "integer", "offset": "integer"},
    "check_leave_conflicts": {"clear": "boolean", "start_date": "date", "end_date": "date", "conflict": "object"},
    "prepare_leave_draft": {"pending_action": {"action_id": "string", "draft": "object", "draft_version": "integer"},
                            "draft_text": "string"},
}

# Registry-owned contracts are expanded into every executable step. Models cannot
# weaken these checks or declare an invented result to be a successful tool call.
OUTPUTS={name:list(shape) for name,shape in RESULTS.items()}
DONE_WHEN={
    "search":["nonempty_hits"],"list":["nonempty_documents"],
    "read":["nonempty_segments","discovered_document","valid_source_locators"],
    "my_leave_applications":["actor_owned_items","valid_pagination"],
    "check_leave_conflicts":["current_input_dates","boolean_conflict_result"],
    "prepare_leave_draft":["required_evidence_and_checks","current_input_fields","current_draft_version"],
}


def input_dependencies(step,kind):
    from .validation import walk_references
    fields={path for key,path in walk_references(step.arguments) if key=="$input"}
    if step.tool in {"search","read","list"} and kind=="leave_preparation":fields.add("leave_type")
    if step.tool=="check_leave_conflicts":fields.update(("start_date","end_date"))
    if step.tool=="prepare_leave_draft":fields.update(("leave_type","start_date","end_date","reason"))
    return sorted(fields)


def compile_step_contract(step,kind):
    if step.outputs and set(step.outputs)!=set(OUTPUTS[step.tool]):raise ValueError("invalid_output_contract")
    if step.done_when and set(step.done_when)!=set(DONE_WHEN[step.tool]):raise ValueError("invalid_completion_contract")
    expected=input_dependencies(step,kind)
    if step.input_dependencies and set(step.input_dependencies)!=set(expected):raise ValueError("invalid_input_dependencies")
    step.outputs=list(OUTPUTS[step.tool]);step.done_when=list(DONE_WHEN[step.tool])
    step.input_dependencies=expected;step.contract_source="tool_registry_v2"
    return step


def available(kind):
    names = SCHEMAS if kind == "leave_preparation" else {n: SCHEMAS[n] for n in ("search", "read", "list")}
    return {n: {"description": DESCRIPTIONS[n], "parameters": s, "result_shape": RESULTS[n]} for n, s in names.items()}


def validate_arguments(tool, arguments):
    Draft202012Validator(SCHEMAS[tool]).validate(arguments)
    if len(json.dumps(arguments, ensure_ascii=False)) > 6000:
        raise ValueError("arguments_too_large")


def normalized_arguments(tool,arguments):
    defaults={"search":{"top_k":3},"read":{"offset":0,"limit":2},"list":{"keyword":"","offset":0},
              "my_leave_applications":{"limit":10,"offset":0}}
    return {**defaults.get(tool,{}),**arguments}
