"""Invalidate only artifacts whose input or business dependencies changed."""
from .catalog import input_dependencies
from .schema import Submission,Step


def invalidate(state,changed=(),*,business=False):
    removed={key for key,r in state.completed.items()
             if set(input_dependencies(r.step,state.goal.kind))&set(changed)
             or (business and r.step.tool in {"my_leave_applications","check_leave_conflicts","prepare_leave_draft"})}
    while True:
        following={key for key,r in state.completed.items() if set(r.step.depends_on)&removed}
        if following<=removed:break
        removed|=following
    for key in removed:del state.completed[key]
    state.pending=[];state.in_flight=None;state.checks={};state.submission=Submission()
    if state.strategy=="plan_once":
        state.pending=[Step.model_validate(s) for s in state.provenance.get("initial_plan",[])
                       if s["id"] not in state.completed]
    return sorted(removed)
