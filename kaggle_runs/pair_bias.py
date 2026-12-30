"""Validation-only CTC rescoring diagnostic on saved, frozen M15B outputs."""
from collections import Counter, defaultdict
from pathlib import Path
import csv
import json
import math
import statistics
import numpy as np
from audit_m15b import ROOT, read_csv, require
from audit_m16 import save, analyze

out=ROOT/"m16_pilot"/"reference"/"pair_bias"
study=ROOT/"m15b_study"/"output"
base_rows=read_csv(study/"predictions.csv")
enrollment=read_csv(study/"enrollment.csv")
support=defaultdict(Counter)
for row in enrollment:
    support[row["speaker"],row["draw"]][tuple(row["ref"].split()[2:4])]+=1
require(len(support)==15 and all(sum(v.values())==100 for v in support.values()),"Incomplete support")
pilot=set(r["video"] for r in read_csv(out.parent/"timing_pilot"/"predictions.csv"))
require(len(pilot)==240,"Pilot split mismatch")


def within_clip():
    pairs=defaultdict(lambda:defaultdict(list))
    for r in base_rows:
        t=r["ref"].split()
        if t[2] not in ("at","in"):continue
        cov=support[r["speaker"],r["draw"]][tuple(t[2:4])]>0
        pairs[r["speaker"],r["video"]][cov].append(int(r["Mean logits"].split()[2]!=t[2]))
    results=[]
    for (sp,k),g in pairs.items():
        if len(g)==2:
            yes,no=statistics.mean(g[True]),statistics.mean(g[False])
            results.append(dict(speaker=sp,video=k,covered_draws=len(g[True]),
                 covered_error=yes,missing_error=no,difference_pp=100*(no-yes)))
    save(out/"within_clip.csv",results)
    for sp in sorted({r["speaker"] for r in results})+["pooled"]:
        group=[r for r in results if sp=="pooled" or r["speaker"]==sp]
        print(sp,len(group),"same clips, mean error % (missing, covered), gap pp",
              [round(statistics.mean(r[k] for r in group)*scale,2) for k,scale in
               (("missing_error",100),("covered_error",100),("difference_pp",1))],flush=True)


def extract():
    from check_m16_reference import torch,features,index,load_teachers,WORD_ID,F,plans,grid_beam_batch
    from temporal_diagnostic import mean_logits
    output=[]
    with torch.no_grad():
        for sp in sorted(plans):
            for d in range(1,6):
                # Query references play no role in choosing candidates.
                query=[r for r in base_rows if r["speaker"]==sp and r["draw"]==str(d)
                       and r["Mean logits"].split()[2] in ("at","in")]
                teachers=load_teachers(sp,d)
                for start in range(0,len(query),32):
                    batch=query[start:start+32]
                    raw=torch.from_numpy(features[[index[r["video"]] for r in batch],0])
                    z=mean_logits(raw,teachers)
                    pred=grid_beam_batch(z)
                    words=[p.split() for p in pred]
                    require(all(t[2] in ("at","in") for t in words),"Changed preposition")
                    candidates=torch.tensor([[WORD_ID[w] for w in t] for t in words]).repeat_interleave(2,0)
                    candidates[::2,2]=WORD_ID["at"]
                    candidates[1::2,2]=WORD_ID["in"]
                    n=len(candidates)
                    ll=-F.ctc_loss(z.log_softmax(-1).repeat_interleave(2,0).transpose(0,1).contiguous(),
                        candidates,torch.full((n,),75),torch.full((n,),6),reduction="none").reshape(-1,2)
                    delta=(ll[:,0]-ll[:,1]).tolist()
                    for r,h,t,score in zip(batch,pred,words,delta):
                        require(math.isfinite(score),"Nonfinite score")
                        counts=support[sp,str(d)]
                        output.append(dict(speaker=sp,draw=d,video=r["video"],prediction=h,delta=score,
                            at=counts["at",t[3]],inside=counts["in",t[3]]))
                print("Scored",sp,d,len(query),flush=True)
    save(out/"candidate_scores.csv",output)


def fit(train):
    # Only other speakers' pilot query labels are used as explicit calibration data.
    # Sign-symmetric logistic model. Each repeated calibration clip gets total weight one.
    x=np.array([[np.clip(delta/5,-8,8),count] for delta,count,y in train])
    y=np.array([y for delta,count,y in train],dtype=float)
    reg=2.
    w=np.zeros(2)
    for _ in range(30):
        p=1/(1+np.exp(-np.clip(x@w,-30,30)))
        g=x.T@(p-y)/2+reg*w
        h=(x.T*(p*(1-p)))@x/2+reg*np.eye(2)
        w-=np.linalg.solve(h,g)
        if np.max(np.abs(g))<1.e-8:break
    require(w[0]>0 and np.isfinite(w).all(),"Unreliable calibration")
    return float(np.clip(-5*w[1]/w[0],0,5))


def predict(h,delta,bias,penalty):
    words=h.split()
    adjusted=delta-penalty*bias
    if adjusted:words[2]="at" if adjusted>0 else "in"
    return " ".join(words)


def report():
    key=lambda r:(r["speaker"],str(r["draw"]),r["video"])
    cache={key(r):r for r in read_csv(out/"candidate_scores.csv")}
    require(len(cache)==sum(r["Mean logits"].split()[2] in ("at","in") for r in base_rows),"Candidate coverage")
    calibrations=defaultdict(list)
    for r in base_rows:
        if r["video"] not in pilot or int(r["draw"])>2 or key(r) not in cache:continue
        t=r["ref"].split()[2]
        if t in ("at","in"):
            c=cache[key(r)]
            calibrations[r["speaker"]].append((float(c["delta"]),int(c["at"])-int(c["inside"]),t=="at"))
    weights={}
    for sp in sorted(calibrations):
        others=[v for who,vs in calibrations.items() if who!=sp for v in vs]
        weights[sp]=fit(others)
    print("Penalty per excess support pair from the other speakers",weights)
    (out/"coefficients.json").write_text(json.dumps(weights,indent=2))
    # Evaluate only clips completely outside the pilot, including all their repeated draws.
    result=[]
    for r in base_rows:
        if r["video"] in pilot:continue
        h=r["Mean logits"]
        beam=plain=fixed=learned=h
        if key(r) in cache:
            c=cache[key(r)]
            beam=c["prediction"]
            delta=float(c["delta"])
            count=int(c["at"])-int(c["inside"])
            plain=predict(beam,delta,count,0)
            fixed=predict(beam,delta,count,1)
            learned=predict(beam,delta,count,weights[r["speaker"]])
        result.append(dict(speaker=r["speaker"],draw=r["draw"],video=r["video"],ref=r["ref"],
                     saved=h,beam=beam,exact_pair=plain,unit_penalty=fixed,calibrated=learned))
    require(len(result)==6295 and len(set(r["video"] for r in result))==1259,"Incomplete held-out set")
    save(out/"predictions.csv",result)
    analyze(result,["saved","beam","exact_pair","unit_penalty","calibrated"],"beam",out)


if __name__=="__main__":
    out.mkdir(exist_ok=True,parents=True)
    within_clip()
    if not (out/"candidate_scores.csv").exists():extract()
    report()
