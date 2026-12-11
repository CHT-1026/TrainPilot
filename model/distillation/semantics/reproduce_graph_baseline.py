"""Run the frozen graph comparison before the final program recovery.

The two exact original source files are research fixtures, not live app modules.
Only relative slot imports are rebound to the isolated fixture module. This keeps
the current application's recovery behavior from silently changing old scores.
"""
import importlib.util,sys
from pathlib import Path


def main():
    fixtures=Path(__file__).with_name('fixtures')
    slots_name='agent.app.semantics._research_slots_before_recovery'
    spec=importlib.util.spec_from_file_location(slots_name,fixtures/'slots_before_recovery.py')
    slots=importlib.util.module_from_spec(spec);sys.modules[slots_name]=slots;spec.loader.exec_module(slots)
    name='agent.app.semantics._research_interpreter_before_recovery'
    spec=importlib.util.spec_from_file_location(name,fixtures/'interpreter_before_recovery.py')
    module=importlib.util.module_from_spec(spec);sys.modules[name]=module
    source=(fixtures/'interpreter_before_recovery.py').read_text(encoding='utf-8')
    source=source.replace('from .slots import','from ._research_slots_before_recovery import')
    exec(compile(source,str(fixtures/'interpreter_before_recovery.py'),'exec'),module.__dict__)
    from . import progressive_graph_eval
    progressive_graph_eval.SemanticInterpreter=module.SemanticInterpreter
    progressive_graph_eval.main()


if __name__=='__main__':main()
