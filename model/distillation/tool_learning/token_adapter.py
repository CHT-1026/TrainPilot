"""Add four selective trainable token rows to an existing LoRA, preserving its weights."""
import argparse
import json
from pathlib import Path

from .data import ROOT,sha

TOKENS=('<tool_call>','</tool_call>','<tool_response>','</tool_response>')

def extend(model,config,old_weights,token_ids):
    import torch
    from peft import get_peft_model,get_peft_model_state_dict,set_peft_model_state_dict
    config.trainable_token_indices=list(token_ids)
    upgraded=get_peft_model(model,config)
    initialized=get_peft_model_state_dict(upgraded)
    initialized.update(old_weights)
    set_peft_model_state_dict(upgraded,initialized)
    actual=get_peft_model_state_dict(upgraded)
    for name,value in old_weights.items():
        if name not in actual or not torch.equal(actual[name].cpu(),value.cpu()):
            raise ValueError('Existing adapter changed during token upgrade: '+name)
    if not any('trainable_tokens' in k for k in actual):
        raise ValueError('Selective token rows were not attached')
    return upgraded

def main():
    import torch
    from peft import LoraConfig
    from peft.utils.save_and_load import load_peft_weights
    from transformers import AutoModelForCausalLM,AutoTokenizer
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base',type=Path,default=ROOT/'runs/distill_fullsft_base')
    p.add_argument('--source',type=Path)
    p.add_argument('--output',type=Path,default=ROOT/'runs/tool_distill_v2/init_adapter')
    a=p.parse_args()
    if a.output.exists():raise FileExistsError('Token initialization already exists')
    selection=json.loads((ROOT/'runs/tool_distill_v1/evaluation/selection.json').read_text(encoding='utf-8'))
    source=a.source or ROOT/selection['candidate_adapter']
    if source.resolve()!=(ROOT/selection['candidate_adapter']).resolve():
        raise ValueError('Use the validation-selected source adapter')
    if not selection['retention_gate_passed']:raise ValueError('Source failed the old development gate')
    tokenizer=AutoTokenizer.from_pretrained(a.base,local_files_only=True)
    ids=[tokenizer.convert_tokens_to_ids(t) for t in TOKENS]
    if len(set(ids))!=4 or tokenizer.unk_token_id in ids:raise ValueError('Tool token IDs are invalid')
    torch.set_num_threads(4)
    base=AutoModelForCausalLM.from_pretrained(a.base,local_files_only=True,dtype=torch.float32,attn_implementation='sdpa')
    if not base.config.tie_word_embeddings:raise ValueError('Expected the pinned tied-embedding base')
    rows=base.get_input_embeddings().weight.detach()[ids].clone()
    identical=all(torch.equal(rows[0],row) for row in rows[1:])
    if not identical:raise ValueError('The pinned collapsed-token diagnosis does not apply')
    config=LoraConfig.from_pretrained(source)
    config.base_model_name_or_path='runs/distill_fullsft_base'
    weights=load_peft_weights(source,device='cpu')
    if not all('lora_' in name for name in weights):raise ValueError('Unexpected non-LoRA source weights')
    model=extend(base,config,weights,ids)
    model.save_pretrained(a.output,safe_serialization=True,save_embedding_layers=False)
    tokenizer.save_pretrained(a.output)
    record={'source_adapter':str(source.relative_to(ROOT)),'source_sha256':sha(source/'adapter_model.safetensors'),
            'source_selected_using_validation_only':True,'source_old_development_gate_passed':True,
            'tokens':dict(zip(TOKENS,ids)),'original_rows_identical':identical,
            'token_row_parameters':len(ids)*base.config.hidden_size,
            'existing_lora_weights_unchanged':True,'base_weights_modified_on_disk':False,
            'initialized_adapter_sha256':sha(a.output/'adapter_model.safetensors')}
    (a.output.parent/'token_initialization.json').write_text(json.dumps(record,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(record),flush=True)

if __name__=='__main__':main()
