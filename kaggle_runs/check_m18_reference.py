"""Verify the M18 pilot enrollment, checkpoints and decoder against real frozen GRID features on CPU."""
import csv, json, io, zipfile, math, random, hashlib, copy, base64, zlib, os
from collections import Counter, defaultdict
from pathlib import Path
from threading import local
from heapq import nlargest
import torch
from torch import nn
from torch.nn import functional as F
from torchvision import models
import numpy as np
from audit_m15b import ROOT, read_csv, require as check
from audit_m16 import save, analyze

torch.set_num_threads(2)
nb=json.loads((ROOT.parent/"M18_GRID_Kaggle.ipynb").read_text(encoding="utf8"))
def cell(i):return "".join(nb["cells"][i]["source"])
def run(t):exec(compile(t,"m18-replay","exec"),globals())
def digest(o):return hashlib.sha256(json.dumps(o,sort_keys=True,default=str).encode()).hexdigest()[:16]
def load_pt(p):return torch.load(p,weights_only=True,map_location="cpu")
DEVICE=torch.device("cpu")
run(cell(1))
run(cell(4))
run(cell(5))
run(cell(6).split("protocol=dict")[0])
study=Path(__file__).resolve().parent/"m17_study"/"output"
teacher_file=next(study.glob("m17_study_*.zip"))
teacher_id=digest(json.loads((study/"config.json").read_text()))
check(teacher_id=="511a162f63bde634","Incorrect study")
with zipfile.ZipFile(study.parents[2]/"M10_GRID_weights.zip") as z:
    old=load_pt(io.BytesIO(z.read(next(n for n in z.namelist() if n.endswith("m1_bilstm_best.pt")))))
run(cell(9))
run(cell(10).split("def decoder_check")[0])
run(cell(14).split("def verify_adapters")[0].rsplit("@torch.no_grad()",1)[0])
run(cell(16).split("crop_name=")[0])
prior=study.parents[1]/"m15b_study"
keys=sorted({r["video"] for name in ["queries","enrollment"] for r in read_csv(prior/"output"/(name+".csv"))})
fid=digest([weight_id,CACHE_VERSION,keys,list(readers),"6646f57c54624a54",FIXED_BOX])
features=np.load(prior/"features"/("m15b_features_"+fid)/"values.npy",mmap_mode="r",allow_pickle=False)
check(features.shape==(len(keys),1,75,512) and features.dtype==np.float32,"Unexpected cache")
index={v:i for i,v in enumerate(keys)}
saved={(r["speaker"],int(r["draw"]),r["video"]):r for r in read_csv(study/"predictions.csv")}
out=study.parents[1]/"m18_pilot"/"reference"
out.mkdir(exist_ok=True,parents=True)
rows=[]
with torch.no_grad():
    for who in people:
        for d in range(1,DRAWS+1):
            teachers=load_teachers(who,d)
            for start in range(0,NQUERY,16):
                codes=plans[who]["query"][start:start+16]
                x=torch.from_numpy(features[[index[k] for k in codes],0])
                z=torch.stack([nets["original"](x,m) if a in ARMS else m(x) for a,m in teachers.items()]).mean(0)
                for k,h in zip(codes,grid_beam_batch(z)):
                    r=saved[who,d,k].copy()
                    check(r["ref"]==ref(k),"Label mismatch")
                    r["Replay"]=h
                    rows.append(r)
            status(who,d,"cumulative differences",sum(r["Replay"]!=r["M17"] for r in rows))
check(len(rows)==480 and len({r["video"] for r in rows})==240,"Incomplete replay")
save(out/"replay.csv",rows)
analyze(rows,["Mean logits","Redistributed","M17","Replay"],"M17",out)
check(all(r["Replay"]==r["M17"] for r in rows),"Pilot replay mismatch")
print("Verified all 480 predictions")
