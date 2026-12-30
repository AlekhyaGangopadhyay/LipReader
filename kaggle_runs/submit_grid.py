"""Submit one private Kaggle experiment, refusing to overlap active or queued work."""
from datetime import datetime,timezone,timedelta
from pathlib import Path
import json, sys, subprocess, msvcrt, hashlib
from kaggle import api
from requests.exceptions import HTTPError

ROOT=Path(__file__).resolve().parent
def submit(directory):
    path=(ROOT/directory).resolve()
    if path.parent!=ROOT:raise ValueError("Use a run folder under kaggle_runs")
    cfg=json.loads((path/"kernel-metadata.json").read_text(encoding="utf8"))
    if cfg["is_private"] is not True:raise ValueError("Expected private notebook")
    if (path/"submitted.json").exists():raise ValueError("Already submitted from this folder")
    code=(path/cfg["code_file"]).read_bytes()
    for cell in json.loads(code)["cells"]:
        if cell["cell_type"]=="code":compile("".join(cell["source"]),"Kaggle","exec")
    cutoff=datetime.now(timezone.utc).replace(tzinfo=None)-timedelta(days=2)
    known=api.kernels_list(mine=True,page_size=100)
    recent={k.ref for k in known if k.last_run_time and k.last_run_time.replace(tzinfo=None)>cutoff}
    recent.update(json.loads(p.read_text(encoding="utf-8-sig"))["id"]
                  for p in ROOT.glob("*/kernel-metadata.json") if p.parent!=path)
    if cfg["id"] in {k.ref for k in known}:recent.add(cfg["id"])
    for k in sorted(recent):
        try:
            state=api.kernels_status(k).status.name
        except HTTPError as exc:
            if exc.response.status_code==404 and k not in [cfg["id"]] and not any(
                json.loads(p.read_text(encoding="utf-8-sig"))["id"]==k for p in ROOT.glob("*/kernel-metadata.json")):
                print(k,"no session found",flush=True)
                continue
            raise
        print(k,state,flush=True)
        if state not in {"COMPLETE","ERROR","CANCEL_ACKNOWLEDGED","CANCELLED"}:
            raise SystemExit(f"Existing job {k} is {state}, no submission")
    if cfg["enable_gpu"]:
        with api.build_kaggle_client() as cl:
            quota=cl.kernels.kernels_api_client.get_accelerator_quota_statistics().gpu_quota
            print(quota,flush=True)
            if quota.time_reserved.total_seconds()>0:raise SystemExit("GPU time reserved by another session")
    args=[r"D:\anaconda3\Scripts\kaggle.exe","kernels","push","-p",str(path)]
    if cfg["enable_gpu"]:args+=["--accelerator","NvidiaTeslaT4"]
    subprocess.run(args,check=True)
    (path/"submitted.json").write_text(json.dumps({"id":cfg["id"],"utc":datetime.now(timezone.utc).isoformat(),
        "sha256":hashlib.sha256(code).hexdigest()},indent=2),encoding="utf8")
    print(api.kernels_status(cfg["id"]),flush=True)

if __name__=="__main__":
    with (ROOT/"submission.lock").open("a+b") as f:
        f.seek(0)
        msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        submit(sys.argv[1])
