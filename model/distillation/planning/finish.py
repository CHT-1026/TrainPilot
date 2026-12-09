"""Wait for the owned training run, select on validation, then open the frozen test once."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from .data import RUN, canonical, sha


def run_jobs(jobs, workers=3):
    def one(job):
        name,module,args=job; output=RUN/"evaluation"/(name+".json")
        if output.exists(): return name
        with (RUN/(name+".log")).open("w") as log:
            subprocess.run([sys.executable,"-u","-m",module,*args,"--output",str(output)],
                           stdout=log,stderr=subprocess.STDOUT,check=True)
        print("EVALUATED",name,flush=True);return name
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for future in as_completed([pool.submit(one,j) for j in jobs]): future.result()


def paired(old,new):
    a={r["id"]:r["passed"] for r in old["records"]}; b={r["id"]:r["passed"] for r in new["records"]}
    assert a.keys()==b.keys()
    return {"gained":[k for k in a if not a[k] and b[k]],"lost":[k for k in a if a[k] and not b[k]]}


def load(p): return json.loads(Path(p).read_text(encoding="utf-8"))
def save(p,d): Path(p).write_text(json.dumps(d,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")


def main():
    if (RUN/"evaluation/selection.json").exists():
        raise FileExistsError("Preserve existing selection and acceptance; use a new experiment directory")
    gpu=os.environ["TRAINPILOT_GPU_UUID"]; os.environ.update(CUDA_VISIBLE_DEVICES=gpu,OMP_NUM_THREADS="4",
        TOKENIZERS_PARALLELISM="false",HF_HUB_OFFLINE="1",HF_DATASETS_OFFLINE="1")
    pid=load(RUN/"training.started")["pid"];deadline=time.monotonic()+7200
    while Path(f"/proc/{pid}").exists():
        command=Path(f"/proc/{pid}/cmdline").read_bytes()
        if b"model.trainer.qwen_lora_sft" not in command: break
        if time.monotonic()>deadline: raise TimeoutError("training_did_not_finish")
        time.sleep(5)
    import torch
    checkpoint=torch.load(RUN/"student/checkpoint.pt",map_location="cpu",weights_only=True)
    assert checkpoint["progress"]["completed_epochs"]==2,checkpoint["progress"]
    count=sum(v["exp_avg"].numel() for v in checkpoint["optimizer"]["state"].values())
    assert count==6430720,count
    manifest=load(RUN/"student/run_manifest.json")
    assert manifest["retention_reference"]["reference_trainable_parameters"]==0
    assert sha("runs/frozen/student-tool-distill-v4-20261205/adapter/adapter_model.safetensors")=="966939a04d1ceefd5f0f21af48bd6f998c7912e71e790f58f7b7eecdb7039116"
    row=subprocess.check_output(["nvidia-smi","-i",gpu,"--query-gpu=memory.used,utilization.gpu","--format=csv,noheader,nounits"],text=True).strip().split(",")
    assert int(row[0])<1000 and int(row[1])<=1,row
    save(RUN/"training_verification.json",{"completed_epochs":2,"global_step":checkpoint["progress"]["global_step"],
        "optimizer_parameters":count,"reference_trainable_parameters":0,"source_weights_preserved":True})
    del checkpoint
    folder=RUN/"evaluation";folder.mkdir(exist_ok=True)
    jobs=[]
    for e in (1,2):
        adapter=(RUN/f"student/epoch_{e:02d}/adapter").as_posix()
        jobs.extend([(f"epoch_{e:02d}_val","model.distillation.planning.evaluate",["--adapter",adapter,"--split","val"]),
                     (f"epoch_{e:02d}_development","model.distillation.tool_learning.retention",["--adapter",adapter,"--panel","development"])])
    run_jobs(jobs,workers=3)
    baseline_old=load("runs/tool_distill_v4/evaluation/round_03_development.json")
    candidates=[]
    for e in (1,2):
        val=load(folder/f"epoch_{e:02d}_val.json");old=load(folder/f"epoch_{e:02d}_development.json")
        lost=paired(baseline_old,old)["lost"]
        candidates.append({"epoch":e,"planning_val":val["passed"],"planning_total":val["total"],
            "old_development":old["passed"],"old_total":old["total"],"old_correct_lost":lost,
            "old_retention_gate":not lost,"adapter_sha256":val["planner"]["adapter_sha256"]})
    best=max(candidates,key=lambda r:(r["planning_val"],r["old_development"],-r["epoch"]))
    adapter=(RUN/f"student/epoch_{best['epoch']:02d}/adapter").as_posix()
    selection={"rule":"planning validation, then old development count, then earlier epoch; test not used",
               "candidates":candidates,"selected_epoch":best["epoch"],"candidate_adapter":adapter,
               "adapter_sha256":best["adapter_sha256"],"test_opened_after_selection":True,
               "full_model_default_promotion_requires_all_old_retention":True}
    save(folder/"selection.json",selection);print("SELECTED",canonical(selection),flush=True)
    baseline="runs/frozen/student-tool-distill-v4-20261205/adapter"
    run_jobs([
        ("baseline_test","model.distillation.planning.evaluate",["--adapter",baseline,"--split","test"]),
        ("candidate_test","model.distillation.planning.evaluate",["--adapter",adapter,"--split","test"]),
        ("candidate_old_tools","model.distillation.tool_learning.evaluate",["--adapter",adapter,"--split","test","--tasks-file","runs/tool_distill_v4/data/tasks_test.jsonl"]),
        ("candidate_regression","model.distillation.tool_learning.retention",["--adapter",adapter,"--panel","regression"]),
        ("candidate_opaque","model.distillation.evaluate",["--adapter",adapter,"--base","runs/distill_fullsft_base",
            "--data-dir","runs/distill_glm53_round2/data","--dataset-format","round2","--panel","opaque_test"])
    ],workers=3)
    save(RUN/"acceptance_complete.json",{"selected_epoch":best["epoch"],"adapter_sha256":best["adapter_sha256"],
        "all_jobs_completed":True,"selection_sha256":sha(folder/"selection.json")})
    print("PLANNING_ACCEPTANCE_COMPLETE",flush=True)

if __name__=="__main__":main()
