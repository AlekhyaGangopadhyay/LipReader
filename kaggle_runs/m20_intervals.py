"""Paired clip-bootstrap intervals for the fixed family of M20 comparisons."""
import numpy as np
from audit_m20 import WORK, OUT, METHODS
from audit_m15b import read_csv, require, score
from audit_m16 import save
from collections import defaultdict

def main():
    data=read_csv(OUT/"predictions.csv")
    outputs=[];per=[];draws=[]
    for part in ["remaining","all","pilot"]:
        rows=[r for r in data if part=="all" or r["subset"]==part]
        by=defaultdict(lambda:defaultdict(list))
        for r in rows:
            def loss(m):
                return [100.*(r[m]!=r["ref"]),sum(a!=b for a,b in zip(r[m].split(),r["ref"].split()))*100/6]
            baseline=np.array(loss("M17"))
            by[r["speaker"]][r["video"]].append(baseline-np.array([loss(m) for m in METHODS[1:]]))
        rng=np.random.default_rng(20261229)
        reps=np.zeros((5000,len(METHODS)-1,2))
        point=[]
        for who,group in sorted(by.items()):
            v=np.asarray(list(group.values()))
            require(v.shape[1:]==(2,len(METHODS)-1,2),"Expected two draws per query")
            v=v.mean(axis=1)
            point.append(v.mean(axis=0))
            for i in range(0,len(reps),100):
                sample=rng.integers(0,len(v),(100,len(v)))
                reps[i:i+100]+=v[sample].mean(axis=1)/len(by)
            for m in METHODS:
                subset=[r for r in rows if r["speaker"]==who]
                st=score(subset,m)
                per.append(dict(subset=part,speaker=who,method=m,**st))
                for d in ("1","2"):
                    piece=[r for r in subset if r["draw"]==d]
                    draws.append(dict(subset=part,speaker=who,draw=d,method=m,**score(piece,m)))
        point=np.mean(point,axis=0)
        # Single simultaneous band across both metrics and all fourteen contrasts for this subset.
        se=reps.std(axis=0,ddof=1)
        t=np.abs(reps-point)/np.where(se>0,se,1)
        critical=np.quantile(t.max(axis=(1,2)),.95)
        for i,method in enumerate(METHODS[1:]):
            for j,metric in enumerate(["exact_gain","wer_reduction"]):
                lo,hi=np.percentile(reps[:,i,j],[2.5,97.5])
                center=point[i,j]
                outputs.append(dict(subset=part,method=method,metric=metric,estimate=center,low=lo,high=hi,
                                    family_low=center-critical*se[i,j],family_high=center+critical*se[i,j]))
    save(OUT/"family_intervals.csv",outputs)
    save(OUT/"scores_by_speaker.csv",per)
    save(OUT/"scores_by_draw.csv",draws)
    for r in outputs:
        if r["subset"]=="all" and r["metric"]=="exact_gain":
            print(f"{r['method']:20} {r['estimate']:+.3f} [{r['family_low']:+.3f}, {r['family_high']:+.3f}]")
if __name__=="__main__":main()
