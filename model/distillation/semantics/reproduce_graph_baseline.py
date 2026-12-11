"""Run the frozen graph comparison before the final program recovery.

The two exact original source files are research fixtures, not live app modules.
Only relative slot imports are rebound to the isolated fixture module. This keeps
the current application's recovery behavior from silently changing old scores.
"""
import hashlib,importlib.util,json,sys
from pathlib import Path


def main():
    if '--help' not in sys.argv and '-h' not in sys.argv:
        root=Path(__file__).resolve().parents[3]
        recorded=json.loads((Path(__file__).with_name('results')/'public_artifact_hashes.json').read_text(encoding='utf-8'))['sha256']
        changed=[name for name,digest in recorded.items() if name.startswith('agent/app/') and name.endswith('.py') and
                 hashlib.sha256((root/name).read_bytes().replace(b'\r\n',b'\n')).hexdigest()!=digest]
        if changed:raise RuntimeError('Original benchmark runtime changed. Reproduce from an independent checkout of commit 4a4d5d21a63d8e36b0a4a57f89c56707649d4d45; current app fixes are a separate regression.')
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
