"""Export a private, atomic trainer checkpoint without modifying or restarting training."""
import argparse,hashlib,json,shutil
from pathlib import Path

def export(checkpoint,template,output,expected_parameters=12853248):
 import torch
 from safetensors.torch import save_file
 checkpoint=Path(checkpoint);output=Path(output);template=Path(template)
 state=torch.load(checkpoint,map_location='cpu',weights_only=True)
 step=state['progress']['global_step'];directory=output/f'step_{step:04d}'
 if directory.exists():return directory/'adapter'
 folder=directory/'adapter';folder.mkdir(parents=True)
 for file in template.iterdir():
  if file.is_file() and file.name!='adapter_model.safetensors':shutil.copy2(file,folder/file.name)
 save_file({k:v.detach().clone().contiguous() for k,v in state['weights'].items()},folder/'adapter_model.safetensors',metadata={'format':'pt'})
 parameters=sum(v['exp_avg'].numel() for v in state['optimizer']['state'].values())
 assert parameters==expected_parameters,parameters
 report={'progress':state['progress'],'optimizer_parameters':parameters,
  'adapter_sha256':hashlib.sha256((folder/'adapter_model.safetensors').read_bytes()).hexdigest(),
  'checkpoint_signature':state['signature'],'epoch_completed':state['progress']['completed_epochs']}
 (directory/'training_state.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
 print(json.dumps({'step':step,'adapter':str(folder),'sha256':report['adapter_sha256']},ensure_ascii=False),flush=True)
 return folder

def main():
 p=argparse.ArgumentParser();p.add_argument('--checkpoint',default='runs/planning_v2/student/checkpoint.pt');p.add_argument('--template',default='runs/planning_v2/expanded_tool_v4/adapter');p.add_argument('--output',default='runs/planning_v2/candidates');a=p.parse_args();export(a.checkpoint,a.template,a.output)
if __name__=='__main__':main()
