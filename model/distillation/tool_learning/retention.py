"""Check the frozen old development or historical regression panels."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import time

from .data import ROOT,read,sha
from .environment import canonical

def main():
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from model.serving.weights import generate
    from model.distillation.round2_data import validate
    from model.distillation.audit_scores import audit_validate
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--adapter',required=True)
    p.add_argument('--panel',choices=['development','regression'],required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    source=ROOT/'runs/distill_glm53_round2/data'/('old_development.jsonl' if a.panel=='development' else 'legacy_test.jsonl')
    rows=read(source);torch.set_num_threads(4)
    base_path=ROOT/'runs/distill_fullsft_base'
    tokenizer=AutoTokenizer.from_pretrained(base_path,local_files_only=True)
    base=AutoModelForCausalLM.from_pretrained(base_path,local_files_only=True,dtype=torch.bfloat16,attn_implementation='sdpa').to('cuda')
    model=PeftModel.from_pretrained(base,a.adapter).eval()
    records=[];started=time.monotonic();groups=defaultdict(lambda:{'passed':0,'total':0})
    for r in rows:
        messages=r.get('messages') or [{'role':'user','content':r['prompt']}]
        ids=tokenizer.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,enable_thinking=False)
        output=generate(model,tokenizer,ids,'cuda',max_new_tokens=512)
        ok=output['stop_reason']!='max_new_tokens' and (validate if a.panel=='development' else audit_validate)(r,output['text'])
        panel='old_development' if a.panel=='development' else ('old_business_json' if r['split']=='regression' else 'historical_pilot')
        records.append({'id':r['id'],'panel':panel,'passed':ok,'output':output['text'],'finish_reason':output['stop_reason']})
        groups[panel]['total']+=1;groups[panel]['passed']+=int(ok)
        if len(records)%20==0:print(canonical({'retention':a.panel,'done':len(records),'total':len(rows)}),flush=True)
    report={'adapter_sha256':sha(Path(a.adapter)/'adapter_model.safetensors'),
            'source_sha256':sha(source),'passed':sum(r['passed'] for r in records),'total':len(records),
            'panels':dict(groups),'seconds':round(time.monotonic()-started,2),'records':records}
    a.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(canonical({k:v for k,v in report.items() if k!='records'}),flush=True)

if __name__=='__main__':main()
