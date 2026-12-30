"""CPU-only reproduction of the three M16 controls from saved M15B validation features."""
from pathlib import Path
import os, io, zipfile, json, hashlib, csv, math, copy, random
from collections import defaultdict, Counter
from threading import local
from heapq import nlargest
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision import models

ROOT=Path(__file__).resolve().parent
torch.set_num_threads(2)
def check(ok,message):
    if not ok:raise ValueError(message)
def load_pt(path):return torch.load(path,map_location="cpu",weights_only=True)
def digest(v):return hashlib.sha256(json.dumps(v,sort_keys=True,default=str).encode()).hexdigest()[:16]
def status(*args):print(*args,flush=True)
def source(i):return "".join(nb["cells"][i]["source"])
def definitions(text):
    # Import only the code needed by the offline check. No notebook kernel is started.
    exec(compile(text,"M16 model definitions","exec"),globals())

nb=json.loads((ROOT.parent/"M16_GRID_Kaggle.ipynb").read_text(encoding="utf8"))
study=ROOT/"m15b_study"
reference=ROOT/"m16_pilot"/"reference"
teacher_file=next((study/"output").glob("m15b_study_*.zip"))
with zipfile.ZipFile(teacher_file) as z:teacher_id=digest(json.loads(z.read("config.json")))
check(teacher_id=="958d3fe5b8411f95","Wrong teacher")
DEVICE=torch.device("cpu")
PILOT=True
definitions(source(1)[source(1).index("CACHE_VERSION="):].split("status(PROFILE")[0])
definitions(source(4))
with zipfile.ZipFile(ROOT.parent/"M10_GRID_weights.zip") as z:
    old=load_pt(io.BytesIO(z.read(next(name for name in z.namelist() if name.endswith("m1_bilstm_best.pt")))))
definitions(source(9))
definitions(source(10).split('def decoder_check')[0])
definitions(source(14).split('def verify_adapters')[0].rsplit('@torch.no_grad()',1)[0])
definitions(source(16).split('@torch.no_grad()\ndef teacher_logits')[0])
with (study/"output"/"enrollment.csv").open() as f:enrollment=list(csv.DictReader(f))
with (study/"output"/"predictions.csv").open() as f:rows=list(csv.DictReader(f))
keys=sorted({r["video"] for r in rows+enrollment})
fid=digest([weight_id,CACHE_VERSION,keys,list(readers),"6646f57c54624a54",FIXED_BOX])
path=study/"features"/("m15b_features_"+fid)/"values.npy"
features=np.load(path,mmap_mode="r",allow_pickle=False)
check(features.shape==(len(keys),1,75,512) and features.dtype==np.float32,"Unexpected features")
index={k:i for i,k in enumerate(keys)}
plans=defaultdict(lambda:dict(support=defaultdict(list)))
for r in enrollment:plans[r["speaker"]]["support"][int(r["draw"])].append(r["video"])
for who in plans:plans[who]["support"]=dict(plans[who]["support"])
def true_competitor_margin(z,seq,j):
    # Diagnostic only. Predicted words in all other slots are fixed, never supplied by the reference.
    ids=torch.tensor(SLOT_IDS[j])
    k=ids.numel()
    targets=seq[:,None,:].expand(-1,k,-1).clone()
    targets[:,:,j]=ids
    scores=-F.ctc_loss(z.log_softmax(-1).repeat_interleave(k,0).transpose(0,1).contiguous(),
              targets.reshape(-1,6),torch.full((len(z)*k,),z.size(1)),torch.full((len(z)*k,),6),
              reduction="none").view(len(z),k)
    match=seq[:,j,None].eq(ids)
    delta=scores[match]-scores.masked_fill(match,-torch.inf).max(1).values
    check(torch.isfinite(delta).all(),"Nonfinite margin")
    return delta.tolist()

@torch.no_grad()
def main():
    diagnostic=[]
    mismatches=Counter()
    for who in plans:
        for d in (1,2):
            teachers=load_teachers(who,d)
            part=[r for r in rows if r["speaker"]==who and int(r["draw"])==d][:80]
            check(len(part)==80,"pilot coverage")
            for start in range(0,len(part),16):
                batch=part[start:start+16]
                x=torch.from_numpy(features[[index[r["video"]] for r in batch],0])
                raw={a:(nets["original"](x,m) if a in ARMS else m(x)) for a,m in teachers.items()}
                z=torch.stack(list(raw.values())).mean(0)
                pred=grid_beam_batch(torch.cat([raw["base"],raw["robust"],z]))
                for b,method in enumerate(["Beam50","Robust","Mean logits"]):
                    mismatches[method]+=sum(v!=r[method] for v,r in zip(pred[b*len(batch):(b+1)*len(batch)],batch))
                words=pred[-len(batch):]
                ids=torch.tensor([[WORD_ID[w] for w in sent.split()] for sent in words])
                for j in [2,3]:
                    margins=true_competitor_margin(z,ids,j)
                    for r,h,delta in zip(batch,words,margins):
                        a=r["ref"].split()[j]
                        b=h.split()[j]
                        diagnostic.append(dict(speaker=who,draw=d,video=r["video"],slot=j,reference=a,
                                      predicted=b,wrong=int(a!=b),margin=delta))
            status(who,d,"cumulative prediction differences",mismatches)
    with (reference/"ctc_margins.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(diagnostic[0]));w.writeheader();w.writerows(diagnostic)
    for j in [2,3]:
        cases=sorted((r for r in diagnostic if r["slot"]==j),key=lambda r:r["margin"])
        errors=sum(r["wrong"] for r in cases)
        hits=sum(r["wrong"] for r in cases[:len(cases)//5])
        status(j,"lowest-margin fifth contains",hits,"of",errors,"errors")
    check(max(mismatches.values())<=9,"M15B baseline mismatch")
    status("Verified 480 paired rows from cached GRID features")
if __name__=="__main__":main()
