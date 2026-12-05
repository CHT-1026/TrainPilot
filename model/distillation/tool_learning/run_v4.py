"""Run one explicit-GPU stage. API teacher collection stays on the user's machine."""
import argparse,json,os,subprocess,sys,time
from pathlib import Path

def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['train','evaluate','accept']);p.add_argument('--round',type=int,default=1)
    a=p.parse_args();assert 1<=a.round<=3
    gpu=os.environ['TRAINPILOT_GPU_UUID']
    os.environ.update(CUDA_VISIBLE_DEVICES=gpu,HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',
                      OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',PYTHONUNBUFFERED='1')
    import fcntl
    from .round4_data import ROOT,RUN,DATA
    from . import round4_control as control
    os.chdir(ROOT);lock=(RUN/'stage.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    used=int(subprocess.check_output(['nvidia-smi','-i',gpu,'--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True).strip())
    if used>=1000:raise RuntimeError('GPU is not idle; refusing to share an existing allocation')
    control.verify();exit_path=RUN/(f'round_{a.round:02d}/{a.stage}.exit-code' if a.stage!='accept' else 'acceptance.exit-code')
    exit_path.parent.mkdir(exist_ok=True);code=1
    def run(module,args):subprocess.run([sys.executable,'-m',module,*args],check=True)
    def tool(name,adapter,tasks,split):
        return (name,'model.distillation.tool_learning.evaluate',['--adapter',adapter,'--tasks-file',str(tasks),'--split',split])
    def parallel(jobs):
        active=[];pending=list(jobs)
        try:
            while pending or active:
                while pending and len(active)<4:
                    name,module,args=pending.pop(0);output=RUN/'evaluation'/f'{name}.json'
                    if output.exists():control.load(output);continue
                    log=(RUN/(name+'.log')).open('w')
                    child=subprocess.Popen([sys.executable,'-m',module,*args,'--output',str(output)],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                    active.append((name,child,log));print('EVAL_START',name,flush=True)
                for name,child,log in list(active):
                    result=child.poll()
                    if result is None:continue
                    log.close();active.remove((name,child,log))
                    if result:raise RuntimeError('Evaluation failed: '+name)
                    print('EVAL_DONE',name,flush=True)
                if active:time.sleep(3)
        finally:
            for _,child,log in active:
                if child.poll() is None:child.terminate();child.wait(timeout=30)
                log.close()
    try:
        if a.stage=='train':
            control.prepare(a.round)
            folder=RUN/f'round_{a.round:02d}';cfg=str(folder/'config.json');checkpoint=folder/'student/checkpoint.pt'
            if not checkpoint.exists():run('model.trainer.qwen_lora_sft',['--config',cfg,'--max-updates','2'])
            run('model.trainer.qwen_lora_sft',['--config',cfg,'--resume',str(checkpoint)])
            control.result(a.round)
        elif a.stage=='evaluate':
            result=control.load(RUN/f'round_{a.round:02d}/result.json');adapter=result['adapter']
            jobs=[tool(f'round_{a.round:02d}_val',adapter,DATA/'tasks_val.jsonl','val'),
                  (f'round_{a.round:02d}_development','model.distillation.tool_learning.retention',['--adapter',adapter,'--panel','development'])]
            if a.round<3:jobs.append(tool(f'round_{a.round+1:02d}_student_train',adapter,DATA/f'round_{a.round+1:02d}_student_tasks.jsonl','train'))
            parallel(jobs);control.export_phase(a.round)
        else:
            control.select();adapter=control.load(RUN/'evaluation/selection.json')['candidate_adapter']
            source='runs/frozen/student-tool-distill-v3-20261204/adapter'
            parallel([tool('candidate_test',adapter,DATA/'tasks_test.jsonl','test'),tool('baseline_test',source,DATA/'tasks_test.jsonl','test'),
                tool('candidate_historical200',adapter,ROOT/'runs/tool_distill_v3/data/tasks_test_year_corrected.jsonl','test'),
                ('candidate_regression','model.distillation.tool_learning.retention',['--adapter',adapter,'--panel','regression']),
                ('candidate_opaque','model.distillation.evaluate',['--adapter',adapter,'--base','runs/distill_fullsft_base',
                    '--data-dir','runs/distill_glm53_round2/data','--dataset-format','round2','--panel','opaque_test'])])
            control.report()
        code=0
    finally:exit_path.write_text(str(code));lock.close()

if __name__=='__main__':main()
