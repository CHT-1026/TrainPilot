"""Evaluate actual student execution with strict native Qwen tool serialization."""
import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path
import time

from .data import DATA, read, sha
from .environment import canonical
from .rollout import run
from .scoring import VERSION

def main():
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from model.serving.tool_protocol import parse_tool_output,template_messages
    from model.serving.weights import generate
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base',default='runs/distill_fullsft_base');p.add_argument('--adapter',required=True)
    p.add_argument('--data-dir',type=Path,default=DATA);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--split',choices=['train','val','test'],default='test')
    p.add_argument('--limit',type=int,default=0)
    p.add_argument('--tasks-file',type=Path,help='Explicit frozen task file, including training-only student rollouts')
    a=p.parse_args()
    if a.output.exists():raise FileExistsError('Evaluation already exists')
    a.output.parent.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4)
    tokenizer=AutoTokenizer.from_pretrained(a.base,local_files_only=True)
    base=AutoModelForCausalLM.from_pretrained(a.base,local_files_only=True,dtype=torch.bfloat16,attn_implementation='sdpa').to('cuda')
    model=PeftModel.from_pretrained(base,a.adapter).eval()
    context_limit=4096;max_new=512
    def complete(messages,tools):
        ids=tokenizer.apply_chat_template(template_messages(messages),tools=tools,tokenize=True,
                                          add_generation_prompt=True,enable_thinking=False)
        if len(ids)+max_new>context_limit:
            return {'message':{},'protocol_error':'context_budget_exhausted','input_tokens':len(ids)}
        result=generate(model,tokenizer,ids,'cuda',max_new_tokens=max_new)
        metadata={'stop_reason':result['stop_reason'],'raw':result['text'],
                  'input_tokens':len(ids),'generated_tokens':result['generated_tokens']}
        try:
            message=parse_tool_output(result['text']) # no bare_names compatibility fallback
        except (ValueError,TypeError) as error:
            return {'message':{},'protocol_error':'malformed_native_tool_protocol',**metadata}
        if message.get('tool_calls') and message.get('content'):
            return {'message':{},'protocol_error':'mixed_tool_request_and_final_text',**metadata}
        return {'message':message,**metadata}
    task_file=a.tasks_file or a.data_dir/f'tasks_{a.split}.jsonl'
    rows=read(task_file)
    if a.limit:rows=rows[:a.limit]
    records=[];started=time.monotonic();journal=a.output.with_suffix('.episodes.jsonl')
    for task in rows:
        r=run(task,complete);records.append(r)
        with journal.open('a',encoding='utf-8') as f:f.write(canonical(r)+'\n')
        if len(records)%10==0 or len(records)==len(rows):
            print(canonical({'adapter':Path(a.adapter).parent.name,'split':a.split,'done':len(records),
                             'total':len(rows),'passed':sum(x['passed'] for x in records)}),flush=True)
    groups=defaultdict(lambda:{'passed':0,'total':0,'actual_calls':0})
    for r in records:
        g=groups[r['family']];g['total']+=1;g['passed']+=int(r['passed']);g['actual_calls']+=len(r['calls'])
    report={'adapter_sha256':sha(Path(a.adapter)/'adapter_model.safetensors'),
            'split':a.split,'task_file_sha256':sha(task_file),
            'passed':sum(r['passed'] for r in records),'total':len(records),
            'by_family':dict(groups),'statuses':dict(Counter(r['status'] for r in records)),
            'actual_calls':sum(len(r['calls']) for r in records),
            'tasks_with_actual_calls':sum(bool(r['calls']) for r in records),
            'decode':'greedy_bfloat16_base_fp32_adapter','max_new_tokens':max_new,
            'context_limit':context_limit,'bare_json_fallback':False,
            'scoring_version':VERSION,'strict_passed':sum(r['validation'].get('strict_passed',False) for r in records),
            'seconds':round(time.monotonic()-started,2),'records':records,
            'scope':'Exact extraction from fictional environments and real tool execution; not general semantic or production Agent accuracy.'}
    a.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(canonical({k:v for k,v in report.items() if k!='records'}),flush=True)

if __name__=='__main__':main()
