"""Exploratory, paired analysis of enrollment context on validation and repeat benchmark."""
from audit_m15b import ROOT, read_csv, require
from audit_m16 import save
from collections import defaultdict, Counter
from statistics import mean
import numpy as np

def context(t):
    return tuple(t.split()[2:4])
def summary(observations):
    # Each row is already averaged over the eligible draws of one speaker and clip.
    by_speaker=defaultdict(list)
    for sp,effect in observations:
        by_speaker[sp].append(effect)
    rng=np.random.default_rng(517)
    estimates=[]
    reps=np.zeros((4000,len(observations[0][1])))
    for sp,values in sorted(by_speaker.items()):
        v=np.asarray(values,dtype=np.float64)
        estimates.append(v.mean(axis=0))
        for i in range(0,len(reps),100):
            ix=rng.integers(len(v),size=(100,len(v)))
            reps[i:i+100]+=v[ix].mean(axis=1)/len(by_speaker)
    return np.mean(estimates,axis=0),*np.percentile(reps,[2.5,97.5],axis=0)

def run(folder):
    path=ROOT/folder/"output"
    support=read_csv(path/"all_enrollments.csv")
    ex=defaultdict(Counter)
    clips=defaultdict(Counter)
    for r in support:
        k=(r["speaker"],r["draw"],r["design"])
        ex[k][context(r["ref"])]+=1
        clips[r["speaker"],r["design"]][r["video"]]+=1
    for sp in {r["speaker"] for r in support}:
        require(clips[sp,"original"]==clips[sp,"redistribute"],"Aggregate exposure differs")
        for d in "12345":
            for design in ["original","redistribute","cover"]:
                counts=ex[sp,d,design]
                require(sum(counts.values())==100 and set(Counter(p for p,l in counts.elements()).values())=={25}
                        and set(Counter(l for p,l in counts.elements()).values())=={4},"Quota mismatch")
    rows=read_csv(path/"predictions.csv")
    # Within-clip baseline. Only include clips observed with both exposures.
    exposure=defaultdict(lambda:defaultdict(list))
    transition=defaultdict(lambda:defaultdict(list))
    identity=defaultdict(list)
    for r in rows:
        sp,draw,vid=r["speaker"],r["draw"],r["video"]
        ref=r["ref"];pos,letter=context(ref)
        before=r["Mean logits"]
        present=ex[sp,draw,"original"][pos,letter]>0
        def vec(text):
            prep,let=context(text)
            return np.asarray([text==ref,prep==pos,let==letter],dtype=float)*100
        exposure[sp,vid][present].append(vec(before))
        identity[sp,vid].append((pos,letter))
        for method,design in [("Redistributed","redistribute"),("M17","cover")]:
            after=r[method]
            now=ex[sp,draw,design][pos,letter]>0
            transition[method,int(present),int(now)][sp,vid].append(vec(after)-vec(before))
    within=[];by_group=[]
    for kind in ["all","at-in","by-with"]:
        obs=[]
        for k,v in exposure.items():
            if len(v)!=2:continue
            p=identity[k][0][0]
            if kind!="all" and p not in kind.split("-"):continue
            a=np.mean(v[False],axis=0);b=np.mean(v[True],axis=0)
            obs.append((k[0],np.r_[a,b,b-a]))
        point,lo,hi=summary(obs)
        for j,label in enumerate(["exact","prep","letter"]):
            within.append(dict(group=kind,metric=label,clips=len(obs),absent=point[j],present=point[3+j],
                      gain=point[6+j],low=lo[6+j],high=hi[6+j]))
    for (m,old,new),data in sorted(transition.items()):
        obs=[(k[0],np.mean(v,axis=0)) for k,v in data.items()]
        point,lo,hi=summary(obs)
        for j,label in enumerate(["exact","prep","letter"]):
            by_group.append(dict(method=m,was=old,now=new,metric=label,speakers=len(set(sp for sp,_ in obs)),
                    clips=len(obs),rows=sum(map(len,data.values())),gain=point[j],low=lo[j],high=hi[j]))
    save(path/"within_clip_exposure.csv",within)
    save(path/"exposure_transitions.csv",by_group)
    print(folder)
    for r in within+by_group:
        if r["metric"]=="exact" or (r.get("group")=="at-in" and r["metric"]=="prep"):
            print(" ".join(str(round(float(v),3)) if isinstance(v,(float,np.floating)) else str(v) for v in r.values()))
if __name__=="__main__":
    for name in ("m17_study","m17_benchmark"):run(name)
