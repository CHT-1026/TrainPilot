"""Select v1/v2 candidates on the same still-sealed benchmark, then run final acceptance."""
import json
import os
from pathlib import Path
import subprocess
import time

from .data import RUN, canonical, sha
from .finish import load, save, run_jobs, paired
from .repair import REPAIR


def main():
    gpu=os.environ["TRAINPILOT_GPU_UUID"];os.environ.update(CUDA_VISIBLE_DEVICES=gpu,OMP_NUM_THREADS="4",
        TOKENIZERS_PARALLELISM="false",HF_HUB_OFFLINE="1",HF_DATASETS_OFFLINE="1")
    deadline=time.monotonic()+5400
    while not (REPAIR/"training.started").exists():
        if time.monotonic()>deadline:raise TimeoutError("repair_not_started")
        time.sleep(5)
    pid=load(REPAIR/"training.started")["pid"]
    while Path(f"/proc/{pid}/cmdline").exists():
        if b"model.trainer.qwen_lora_sft" not in Path(f"/proc/{pid}/cmdline").read_bytes():break
        if time.monotonic()>deadline:raise TimeoutError("repair_not_finished")
        time.sleep(5)
    import torch
    checkpoint=torch.load(REPAIR/"student/checkpoint.pt",map_location="cpu",weights_only=True)
    assert checkpoint["progress"]["completed_epochs"]==1
    count=sum(v["exp_avg"].numel() for v in checkpoint["optimizer"]["state"].values());assert count==6430720
    save(REPAIR/"training_verification.json",{"completed_epochs":1,"global_step":checkpoint["progress"]["global_step"],
         "optimizer_parameters":count,"reference_trainable_parameters":load(REPAIR/"student/run_manifest.json")["retention_reference"]["reference_trainable_parameters"]})
    del checkpoint
    row=subprocess.check_output(["nvidia-smi","-i",gpu,"--query-gpu=memory.used,utilization.gpu","--format=csv,noheader,nounits"],text=True).split(',')
    assert int(row[0])<1000 and int(row[1])<=1,row
    repair_adapter=(REPAIR/"student/adapter").as_posix()
    run_jobs([("repair_val","model.distillation.planning.evaluate",["--adapter",repair_adapter,"--split","val"]),
              ("repair_development","model.distillation.tool_learning.retention",["--adapter",repair_adapter,"--panel","development"])],workers=2)
    folder=RUN/"evaluation";baseline_old=load("runs/tool_distill_v4/evaluation/round_03_development.json");candidates=[]
    for name,path in (("epoch_01",(RUN/"student/epoch_01/adapter").as_posix()),
                      ("epoch_02",(RUN/"student/epoch_02/adapter").as_posix()),("repair",repair_adapter)):
        val=load(folder/(name+"_val.json"));old=load(folder/(name+"_development.json"))
        candidates.append({"name":name,"adapter":path,"planning_val":val["passed"],"planning_total":val["total"],
            "old_development":old["passed"],"old_total":old["total"],"old_correct_lost":paired(baseline_old,old)["lost"],
            "adapter_sha256":val["planner"]["adapter_sha256"]})
    best=max(enumerate(candidates),key=lambda pair:(pair[1]["planning_val"],pair[1]["old_development"],-pair[0]))[1]
    selection={"rule":"planning validation, then old development count, then earlier candidate; test not used",
        "candidates":candidates,"selected_name":best["name"],"candidate_adapter":best["adapter"],
        "adapter_sha256":best["adapter_sha256"],"test_opened_after_selection":True,
        "repair_used_training_contracts_only":True,"full_model_default_promotion_requires_all_old_retention":True}
    assert not (folder/"selection.json").exists()
    save(folder/"selection.json",selection);print("SELECTED",canonical(selection),flush=True)
    adapter=best["adapter"];baseline="runs/frozen/student-tool-distill-v4-20261205/adapter"
    run_jobs([
        ("baseline_test","model.distillation.planning.evaluate",["--adapter",baseline,"--split","test"]),
        ("candidate_test","model.distillation.planning.evaluate",["--adapter",adapter,"--split","test"]),
        ("candidate_old_tools","model.distillation.tool_learning.evaluate",["--adapter",adapter,"--split","test","--tasks-file","runs/tool_distill_v4/data/tasks_test.jsonl"]),
        ("candidate_regression","model.distillation.tool_learning.retention",["--adapter",adapter,"--panel","regression"]),
        ("candidate_opaque","model.distillation.evaluate",["--adapter",adapter,"--base","runs/distill_fullsft_base",
            "--data-dir","runs/distill_glm53_round2/data","--dataset-format","round2","--panel","opaque_test"])
    ],workers=3)
    save(RUN/"acceptance_complete.json",{"selected_name":best["name"],"adapter_sha256":best["adapter_sha256"],
         "all_jobs_completed":True,"selection_sha256":sha(folder/"selection.json")})
    print("PLANNING_ACCEPTANCE_COMPLETE",flush=True)

if __name__=="__main__":main()
