"""Validate a frozen adapter router, then compare on a new untouched 60-task holdout."""
from concurrent.futures import ThreadPoolExecutor,as_completed
import json,os,subprocess,sys,time
from pathlib import Path
from .data import canonical,sha

ROOT=Path("runs/planning_routing_v1")
GENERAL="runs/planning_distill_v1/student/epoch_02/adapter"
BUSINESS="runs/planning_distill_v2/student/adapter"


def load(p):return json.loads(Path(p).read_text(encoding="utf-8"))
def save(p,d):Path(p).write_text(json.dumps(d,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
def run(name,adapter,args):
    output=ROOT/"evaluation"/(name+".json")
    if output.exists():raise FileExistsError("Preserve routing comparison: "+name)
    with (ROOT/(name+".log")).open("w") as log:
        subprocess.run([sys.executable,"-u","-m","model.distillation.planning.evaluate","--adapter",adapter,
                        *args,"--output",str(output)],stdout=log,stderr=subprocess.STDOUT,check=True)
    print("EVALUATED",name,flush=True)


def main():
    gpu=os.environ["TRAINPILOT_GPU_UUID"];os.environ.update(CUDA_VISIBLE_DEVICES=gpu,OMP_NUM_THREADS="4",TOKENIZERS_PARALLELISM="false")
    (ROOT/"evaluation").mkdir(parents=True,exist_ok=True)
    spec=load(ROOT/"spec.json");assert sha(Path(GENERAL)/"adapter_model.safetensors")==spec["general_adapter_sha256"]
    assert sha(Path(BUSINESS)/"adapter_model.safetensors")==spec["business_adapter_sha256"]
    # Existing allocations must be from this user's bounded planning experiment, not another GPU job.
    deadline=time.monotonic()+5400
    while True:
        apps=subprocess.check_output(["nvidia-smi","--query-compute-apps=gpu_uuid,pid,used_memory","--format=csv,noheader,nounits"],text=True)
        safe=True;used=0
        for line in apps.splitlines():
            if not line.startswith(gpu):continue
            fields=line.split(',');pid=int(fields[1]);used+=int(fields[2])
            proc=Path(f"/proc/{pid}")
            try:
                command=(proc/"cmdline").read_bytes()
                safe &= proc.stat().st_uid==os.getuid() and b"runs/planning_distill_v1" in command
            except FileNotFoundError:pass
        if safe and used<24000:break
        if time.monotonic()>deadline:raise TimeoutError("GPU_not_available_for_own_comparison")
        time.sleep(5)
    run("routed_val",GENERAL,["--business-adapter",BUSINESS,"--split","val"])
    val=load(ROOT/"evaluation/routed_val.json")
    singles=[load(Path("runs/planning_distill_v1/evaluation")/(n+"_val.json")) for n in ["epoch_01","epoch_02","repair"]]
    best=max(x["passed"] for x in singles)
    selection={"routing_spec_sha256":sha(ROOT/"spec.json"),"routed_validation":val["passed"],"validation_total":val["total"],
               "best_single_adapter_validation":best,"rule":"Use task routing only when frozen validation count exceeds all single adapters; no holdout-based selection",
               "selected_pipeline":"task_routed" if val["passed"]>best else "single_general",
               "holdout_sha256":load(ROOT/"data/routing_manifest.json")["files"]["scenarios_test.jsonl"],
               "heldout_not_used_for_selection":True}
    save(ROOT/"evaluation/selection.json",selection);print("ROUTING_SELECTION",canonical(selection),flush=True)
    args=["--split","test","--tasks-file",str(ROOT/"data/scenarios_test.jsonl")]
    jobs=[("baseline_test","runs/frozen/student-tool-distill-v4-20261205/adapter",args),
          ("single_test",GENERAL,args),("routed_test",GENERAL,["--business-adapter",BUSINESS,*args])]
    with ThreadPoolExecutor(max_workers=3) as pool:
        for f in as_completed([pool.submit(run,*j) for j in jobs]):f.result()
    save(ROOT/"acceptance_complete.json",{"all_jobs_completed":True,"spec_sha256":sha(ROOT/"spec.json"),
         "selection_sha256":sha(ROOT/"evaluation/selection.json")})
    print("ROUTING_ACCEPTANCE_COMPLETE",flush=True)

if __name__=="__main__":main()
