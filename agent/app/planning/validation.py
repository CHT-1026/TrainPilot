"""Validate dependency graphs and resolve data references without evaluating code."""
from .catalog import available, SCHEMAS, validate_arguments


def walk_references(value, depth=0):
    if depth > 12:
        raise ValueError("arguments_too_deep")
    if isinstance(value, dict):
        reserved = {k for k in value if k.startswith("$")}
        if reserved:
            if set(value) not in ({"$ref"}, {"$input"}) or not isinstance(next(iter(value.values())), str):
                raise ValueError("invalid_reference_object")
            yield next(iter(value.items()))
        else:
            for child in value.values():
                yield from walk_references(child, depth + 1)
    elif isinstance(value, list):
        for child in value:
            yield from walk_references(child, depth + 1)


def validate_proposal(proposal, state):
    if proposal.needs_input:
        if state.goal.kind != "leave_preparation":
            raise ValueError("input_request_not_supported_for_this_goal")
        return
    allowed = available(state.goal.kind)
    pending = {s.id: s for s in proposal.steps}
    if len(pending) != len(proposal.steps) or set(pending) & set(state.completed):
        raise ValueError("duplicate_or_completed_step_id")
    visiting, ancestors = set(), {}

    def visit(id):
        if id in ancestors:
            return ancestors[id]
        if id in visiting:
            raise ValueError("cyclic_dependencies")
        if id in state.completed:
            if id in visiting:
                raise ValueError("cyclic_checkpoint_dependencies")
            visiting.add(id)
            record = state.completed[id]
            # Completed dependencies have already been validated; retain their transitive ancestry.
            parents = set(record.step.depends_on)
            for p in record.step.depends_on:
                parents |= visit(p)
            ancestors[id] = parents
            visiting.remove(id)
            return parents
        if id not in pending:
            raise ValueError("unknown_dependency:" + id)
        visiting.add(id); step = pending[id]
        parents = set(step.depends_on)
        for p in step.depends_on:
            parents |= visit(p)
        visiting.remove(id); ancestors[id] = parents
        return parents

    for step in proposal.steps:
        if step.tool not in allowed:
            raise ValueError("tool_not_allowed:" + step.tool)
        spec = SCHEMAS[step.tool]
        if set(step.arguments) - set(spec["properties"]) or set(spec["required"]) - set(step.arguments):
            raise ValueError("argument_keys_do_not_match_tool:" + step.id)
        parents = visit(step.id)
        refs = list(walk_references(step.arguments))
        for kind, path in refs:
            if kind == "$input" and path not in type(state.goal.inputs).model_fields:
                raise ValueError("unknown_input:" + path)
            if kind == "$ref" and path.split(".")[0] not in parents:
                raise ValueError("reference_requires_dependency:" + path)
        if not refs:
            validate_arguments(step.tool, step.arguments)
        if step.tool == "prepare_leave_draft":
            parent_tools = {state.completed[p].step.tool if p in state.completed else pending[p].tool for p in parents}
            if not {"read", "my_leave_applications", "check_leave_conflicts"} <= parent_tools:
                raise ValueError("draft_requires_evidence_records_and_conflict_dependencies")


def resolve(value, state):
    if isinstance(value, dict):
        if set(value) == {"$input"}:
            return getattr(state.goal.inputs, value["$input"])
        if set(value) == {"$ref"}:
            path = value["$ref"].split("."); result = state.completed[path[0]].data
            for key in path[1:]:
                if isinstance(result, list):
                    if not key.isdecimal():
                        raise ValueError("invalid_list_reference")
                    result = result[int(key)]
                else:
                    result = result[key]
            return result
        return {k: resolve(v, state) for k, v in value.items()}
    if isinstance(value, list):
        return [resolve(v, state) for v in value]
    return value
