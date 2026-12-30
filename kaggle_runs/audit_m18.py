"""Recompute M18 scores and confirm M17 matched support and paired queries."""
from audit_m16 import analyze, parse_manifest, save
from audit_m15b import ROOT, reference, require, read_csv
from pathlib import Path
import hashlib, json, sys, math
from collections import defaultdict

def run(name):
    work=ROOT/name
    output=work/"output"
    notebook=work/"M18_GRID_Kaggle.ipynb"
    require(hashlib.sha256(notebook.read_bytes()).hexdigest()==json.loads((work/"submitted.json").read_text())["sha256"],"Submitted notebook differs")
    data=parse_manifest(notebook)
    config=json.loads((output/"config.json").read_text())
    profile=config["profile"]
    split="test" if profile=="test" else "val"
    parent=ROOT/("m17_benchmark" if split=="test" else "m17_study")/"output"
    key=lambda r:(r["speaker"],int(r["draw"]),r["video"])
    old={key(r):r for r in read_csv(parent/"predictions.csv")}
    draws=2 if profile=="pilot" else 5
    require(config["draws"]==draws and config["shots"]==100 and config["design"]=="cover","Protocol mismatch")
    cohort=data[split]
    support=[{k:v for k,v in r.items() if k!="design"} for r in read_csv(parent/"all_enrollments.csv")
             if r["design"]=="cover" and int(r["draw"])<=draws]
    enrollment=read_csv(output/"enrollment.csv")
    require(len(enrollment)==len(cohort)*100*draws and len(set(map(key,enrollment)))==len(enrollment),"Invalid support count")
    require(sorted(support,key=key)==sorted(enrollment,key=key),"M17 enrollment mismatch")
    expected={(s,d,s+"_processed/"+v+".mpg") for s,m in cohort.items()
              for d in range(1,draws+1) for v in m["query"][:80 if profile=="pilot" else None]}
    rows=read_csv(output/"predictions.csv")
    require(len(rows)==len(expected) and set(map(key,rows))==expected,"Query mismatch")
    require(not {r["video"] for r in enrollment}.intersection(r["video"] for r in rows),"Overlap")
    require(all(reference(r["video"])==r["ref"]==old[key(r)]["ref"] for r in rows),"Incorrect transcripts")
    mismatches=sum(r["M17"]!=old[key(r)]["M17"] for r in rows)
    print("M17 replay differences",mismatches,"of",len(rows))
    require(mismatches==0,"Investigate replay differences before comparing")
    methods=["Beam50","Robust","M17","Attention CTC","Attention contrast","CTC fusion","Reranked","M18"]
    stats=analyze(rows,methods,"M17",output)
    macro=read_csv(output/"macro.csv")
    require(set(methods)=={r["method"] for r in macro},"Missing method")
    for r in macro:
        for metric in ("wer","exact"):
            require(abs(float(r[metric])-stats[r["method"]]["macro_"+metric])<1e-7,"Score mismatch")
    for r in rows:
        a,b=r["M18"].split(),r["Reranked"].split()
        require(a[:2]+a[4:]==b[:2]+b[4:],"Non-target reranking")
        if r["M17"].split()[2:4]==r["Attention contrast"].split()[2:4]:
            require(a==b,"Rescored an agreement")
    traces=read_csv(output/"training_loss.csv")
    groups=defaultdict(list)
    for r in traces:
        require(all(math.isfinite(float(r[k])) for k in ["ctc","loss","contrast"]),"Invalid optimization")
        require(int(r["updates"])+int(r["skips"])==math.ceil(100/config["batch"]),"Step count mismatch")
        groups[r["speaker"],int(r["draw"]),r["arm"]].append((int(r["step"]),int(r["seed"])))
    for s in cohort:
        for d in range(1,draws+1):
            for a in ("warm","control","focus"):
                count=config["warm" if a=="warm" else "branch"]
                require([p[0] for p in groups[s,d,a]]==list(range(1,count+1)),"Epoch mismatch")
            require(groups[s,d,"control"]==groups[s,d,"focus"],"Unmatched training schedules")
    print("Skipped optimization steps",sum(int(r["skips"]) for r in traces))
    print("Verified",len(rows),"queries including repeats,",len(rows)//draws,"unique clips")
    print("Additional comparisons with other enrollment designs, descriptive only")
    for method in ["Mean logits","Redistributed"]:
        print(method,sum(old[key(r)][method]==r["ref"] for r in rows),"correct out of",len(rows))
if __name__=="__main__":run(sys.argv[1])
