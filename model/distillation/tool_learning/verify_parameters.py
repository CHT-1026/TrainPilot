"""Verify that token repair preserved every old LoRA tensor and the frozen base."""
import json
from pathlib import Path

from .data import ROOT,START_SHA,sha

def main():
    import torch
    from safetensors.torch import load_file
    run=ROOT/'runs/tool_distill_v2'
    initial=json.loads((run/'token_initialization.json').read_text(encoding='utf-8'))
    selection=json.loads((run/'evaluation/selection.json').read_text(encoding='utf-8'))
    selected=ROOT/selection['candidate_adapter']
    source=ROOT/initial['source_adapter']
    old=load_file(str(source/'adapter_model.safetensors'))
    new=load_file(str(selected/'adapter_model.safetensors'))
    assert sha(source/'adapter_model.safetensors')==initial['source_sha256']
    for key,value in old.items():assert key in new and torch.equal(value,new[key]),key
    extra={k:v for k,v in new.items() if k not in old}
    assert extra and all('trainable_tokens_delta' in k for k in extra)
    rows=next(iter(extra.values())).float()
    assert tuple(rows.shape)==(4,2048)
    assert not torch.equal(rows[0],rows[1]),'Tool open and close rows still identical'
    assert not torch.equal(rows[0].bfloat16(),rows[1].bfloat16()),'Deployment precision collapses open/close'
    base=ROOT/'runs/distill_fullsft_base'
    manifest=json.loads((base/'export_manifest.json').read_text(encoding='utf-8'))
    for name,h in manifest['weights'].items():assert sha(base/name)==h,name
    frozen=ROOT/'runs/frozen/student-distill-r2-20261204/adapter/adapter_model.safetensors'
    assert sha(frozen)==START_SHA
    report={'selected_adapter_sha256':sha(selected/'adapter_model.safetensors'),
            'source_lora_sha256':initial['source_sha256'],'all_old_lora_tensors_identical':True,
            'new_parameter_scope_only_four_token_rows':True,'base_shards_unchanged':True,
            'original_frozen_student_unchanged':True,
            'tool_open_close_distinct_fp32':True,'tool_open_close_distinct_bf16':True,
            'all_four_rows_distinct_fp32':all(not torch.equal(rows[i],rows[j]) for i in range(4) for j in range(i+1,4)),
            'token_row_parameters':rows.numel()}
    (run/'parameter_verification.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report),flush=True)

if __name__=='__main__':main()
