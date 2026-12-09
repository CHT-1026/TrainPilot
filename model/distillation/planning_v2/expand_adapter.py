"""Function-preserving rank expansion of the private tool-v4 adapter (16 -> 32)."""
import argparse,hashlib,json,shutil
from pathlib import Path

def main():
 import torch
 from safetensors.torch import load_file,save_file
 p=argparse.ArgumentParser();p.add_argument('--source',default='runs/frozen/student-tool-distill-v4-20261205/adapter');p.add_argument('--output',default='runs/planning_v2/expanded_tool_v4/adapter');a=p.parse_args()
 source=Path(a.source);output=Path(a.output)
 if output.exists():raise FileExistsError(output)
 digest=hashlib.sha256((source/'adapter_model.safetensors').read_bytes()).hexdigest()
 assert digest=='966939a04d1ceefd5f0f21af48bd6f998c7912e71e790f58f7b7eecdb7039116'
 torch.manual_seed(2026120921);state=load_file(source/'adapter_model.safetensors');expanded={}
 for name,value in state.items():
  if '.lora_A.' in name:
   assert value.shape[0]==16
   extra=torch.empty_like(value).normal_(std=float(value.std()));expanded[name]=torch.cat([value,extra],dim=0)
  elif '.lora_B.' in name:
   assert value.shape[1]==16
   expanded[name]=torch.cat([value,torch.zeros_like(value)],dim=1)
  else:expanded[name]=value.clone()
 max_error=0.0
 for name,value in state.items():
  if '.lora_A.' in name:
   bn=name.replace('.lora_A.','.lora_B.')
   before=state[bn]@value;after=expanded[bn]@expanded[name]
   torch.testing.assert_close(before,after,rtol=1e-5,atol=1e-7)
   max_error=max(max_error,float((before-after).abs().max()))
  elif '.lora_B.' not in name:assert torch.equal(value,expanded[name])
 output.mkdir(parents=True)
 for file in source.iterdir():
  if file.is_file() and file.name!='adapter_model.safetensors':shutil.copy2(file,output/file.name)
 config=json.loads((output/'adapter_config.json').read_text());assert config['r']==16 and config['lora_alpha']==32
 config.update(r=32,lora_alpha=64)
 (output/'adapter_config.json').write_text(json.dumps(config,indent=2)+'\n')
 save_file(expanded,output/'adapter_model.safetensors',metadata={'format':'pt'})
 report={'source_sha256':digest,'expanded_sha256':hashlib.sha256((output/'adapter_model.safetensors').read_bytes()).hexdigest(),
  'rank':32,'alpha':64,'matrix_updates_preserved_within_fp32_tolerance':True,'max_matrix_abs_error':max_error,'new_B_columns':'zero','new_A_rows':'seeded_normal','selective_token_rows_equal':True,
  'trainable_parameters':sum(v.numel() for v in expanded.values())}
 (output.parent/'expansion.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report))
if __name__=='__main__':main()
