"""Independent audit of M19. Only Python's standard library is required."""
from pathlib import Path
from audit_m16 import analyze, parse_manifest, save
from audit_m15b import ROOT, read_csv, require, reference, score
from statistics import mean
from collections import defaultdict,Counter
import json, hashlib, math, random
WORK=ROOT/"m19_validation"
OUT=WORK/"output"
METHODS=["M17","M18","Letter only","Source only","Adapted only","GRU only","Two specialists","Sequence ensemble","Combined","M19"]
def main():
    submitted=json.loads((WORK/"submitted.json").read_text())
    path=WORK/"M19_GRID_Kaggle.ipynb"
    require(hashlib.sha256(path.read_bytes()).hexdigest()==submitted["sha256"],"Notebook differs from submitted version")
    doc=parse_manifest(path)
    val=doc["val"]
    cfg=json.loads((OUT/"config.json").read_text())
    require(cfg["shots"]==100 and cfg["draws"]==2 and cfg["spec"]["weight"]==.75,"Unexpected settings")
    require(not set(val).intersection(doc["train"]) and not set(val).intersection(doc["test"]),"Speaker overlap")
    source=read_csv(OUT/"source_clips.csv")
    keys=[]
    for who,v in sorted(doc["train"].items()):
        for p in "ai":
            for l in "abcdefghijklmnopqrstuvxyz":
                pool=sorted(k for k in v if k[2:4]==p+l)
                random.Random("177-"+who+"-"+p+"-"+l).shuffle(pool)
                keys.extend(who+"_processed/"+k+".mpg" for k in pool[:3])
    require(len(source)==len(set(keys))==3900 and keys==[r["video"] for r in source],"Bad training split")
    require(all((0<=int(r["peak"])<75)==(not r["error"]) for r in source),"Check source decoding")
    print("Source usable",sum(not r["error"] for r in source),"/",len(keys))
    key=lambda r:(r["speaker"],int(r["draw"]),r["video"])
    m17=ROOT/"m17_study"/"output"
    before={key(r):r for r in read_csv(m17/"predictions.csv")}
    m18={key(r):r for r in read_csv(ROOT/"m18_pilot"/"output"/"predictions.csv")}
    support=[{k:v for k,v in r.items() if k!="design"} for r in read_csv(m17/"all_enrollments.csv")
             if r["design"]=="cover" and int(r["draw"])<=2]
    enroll=read_csv(OUT/"enrollment.csv")
    require(len(enroll)==600 and sorted(enroll,key=key)==sorted(support,key=key),"Support mismatch")
    sessions={(sp,d) for sp in val for d in (1,2)}
    for sp,d in sessions:
        ks=[r["video"] for r in enroll if key(r)[:2]==(sp,d)]
        require(len(set(ks))==100 and Counter(reference(k).split()[2] for k in ks)==dict.fromkeys(["at","in","by","with"],25),"Support balance")
    queries={(sp,d,sp+"_processed/"+v+".mpg"):("pilot" if j<80 else "remaining")
             for sp,d in sessions for j,v in enumerate(val[sp]["query"])}
    rows=read_csv(OUT/"predictions.csv")
    require(len(rows)==2998 and set(map(key,rows))==set(queries),"Missing predictions")
    require(not {r["video"] for r in rows}.intersection(set(keys)|{r["video"] for r in enroll}),"Data leakage")
    require(set(m18)=={k for k,v in queries.items() if v=="pilot"},"Pilot mismatch")
    mismatch=Counter()
    for r in rows:
        k=key(r)
        require(r["ref"]==reference(k[-1])==before[k]["ref"] and r["subset"]==queries[k],"Invalid label or partition")
        mismatch["M17"]+=r["M17"]!=before[k]["M17"]
        if k in m18:mismatch["M18"]+=r["M18"]!=m18[k]["M18"]
        z,s,a,g,e=[float(r[t+"_odds"]) for t in ["ctc","source","adapted","gru","ensemble"]]
        require(all(map(math.isfinite,(z,s,a,g,e))),"Nonfinite score")
        for name,odds in [("Letter only",None),("Adapted only",a),("GRU only",g),("Source only",s),("Two specialists",(a+g)/2),("M19",a),("Combined",(a+g)/2)]:
            words=r["Sequence ensemble" if name=="Combined" else "M17"].split()
            if name in ["Letter only","M19"]:words[3]=r["M18"].split()[3]
            if odds is not None and words[2] in ("at","in"):
                words[2]="in" if (e if name=="Combined" else z)+.75*odds>0 else "at"
            require(" ".join(words)==r[name],"Fusion mismatch "+name)
    print("Replay discrepancies",dict(mismatch))
    require(sum(mismatch.values())==0,"Examine replay before drawing conclusions")
    train=read_csv(OUT/"training_loss.csv")
    seq=read_csv(OUT/"sequence_training.csv")
    expected={"source":22,"gru_source":22}
    for sp,d in sessions:
        for tag in ("","gru_"):expected[f"{tag}{sp}_d{d}"]=1
    require(Counter(r["arm"] for r in train)==expected and all(math.isfinite(float(r["loss"])) for r in train+seq),"Invalid training")
    require(len(seq)==1200 and len({(r["speaker"],int(r["draw"]),int(r["replica"]),int(r["step"])) for r in seq})==1200,"Replica steps")
    print("Optimizer skips",sum(int(r["skips"]) for r in train))
    subsets=read_csv(OUT/"subset_scores.csv")
    checked=[]
    for subset in ("pilot","remaining","all"):
        print(subset)
        group=[r for r in rows if subset=="all" or r["subset"]==subset]
        dest=OUT if subset=="all" else OUT/subset
        dest.mkdir(exist_ok=True)
        verified=analyze(group,METHODS,"M17",dest)
        actual=read_csv(OUT/"macro.csv") if subset=="all" else [r for r in subsets if r["subset"]==subset]
        require(set(verified)=={r["method"] for r in actual},"Missing method")
        for row in actual:
            m=row["method"];stats=verified[m]
            for measure in ("wer","exact"):
                require(abs(float(row[measure])-stats["macro_"+measure])<1e-7,"Scoring mismatch")
            checked.append(dict(subset=subset,**stats))
    save(OUT/"audited_results.csv",checked)
    print("Verified 10 methods, 1499 distinct validation clips, two draws per clip")
if __name__=="__main__":main()
