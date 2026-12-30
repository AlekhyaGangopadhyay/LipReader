"""Check M20 repeat scores and the frozen training protocol against saved validation and M17 results."""
from audit_m15b import ROOT, require, read_csv, reference, score
from audit_m16 import analyze,save
from pathlib import Path
from collections import defaultdict
from statistics import mean
import json,hashlib,math
WORK=ROOT/"m20_repeat"
OUT=WORK/"output"
METHODS=["M17","Late tuning","Full tuning","Full BN","Tuned ensemble","M20"]
original=ROOT/"m17_benchmark"/"output"
validation=ROOT/"m20_validation"

def recipe(folder):
    p=folder/"M20_GRID_Kaggle.ipynb"
    require(hashlib.sha256(p.read_bytes()).hexdigest()==json.loads((folder/"submitted.json").read_text())["sha256"],"Notebook changed")
    doc=json.loads(p.read_text(encoding="utf8"))
    c=lambda i:"".join(doc["cells"][i]["source"])
    return c(4),c(10),c(18).split("def jitter",1)[1].split("def run_tuning",1)[0]
def main():
    require(recipe(WORK)==recipe(validation),"Different training or inference algorithm")
    cfg=json.loads((OUT/"config.json").read_text())
    vc=json.loads((validation/"output"/"config.json").read_text())
    require(all(cfg[k]==vc[k] for k in ["manifest","seed","shots","beam","design","train","code"]),"Protocol shift")
    require(cfg["profile"]=="repeat" and cfg["draws"]==5 and cfg["validation"]=="5f1804f9b708a03b","Wrong profile")
    key=lambda r:(r["speaker"],r["draw"],r["video"])
    saved=[{k:v for k,v in r.items() if k!="design"} for r in read_csv(original/"all_enrollments.csv") if r["design"]=="cover"]
    enroll=read_csv(OUT/"enrollment.csv")
    require(sorted(saved,key=key)==sorted(enroll,key=key) and len(enroll)==2000,"Wrong enrollment")
    old={key(r):r for r in read_csv(original/"predictions.csv")}
    rows=read_csv(OUT/"predictions.csv")
    require(len(rows)==len(old)==9975 and {key(r) for r in rows}==set(old),"Invalid query count")
    require(len({r["video"] for r in rows})==1995 and not {r["video"] for r in rows}.intersection(r["video"] for r in enroll),"Overlap")
    require(all(r["ref"]==reference(r["video"])==old[key(r)]["ref"] and r["M17"]==old[key(r)]["M17"] for r in rows),"Label mismatch")
    mismatch=sum(r["Replay"]!=r["M17"] for r in rows)
    print("M17 discrepancies",mismatch,"of 9975")
    require(mismatch==0,"Check replay")
    history=read_csv(OUT/"tuning_trace.csv")
    groups=defaultdict(list)
    for r in history:
        groups[r["speaker"],r["draw"],r["arm"]].append(r)
        require(int(r["updates"])+int(r["skips"])==10 and math.isfinite(float(r["loss"])),"Bad update")
    require(len(groups)==60 and all([int(x["epoch"]) for x in g]==list(range(1,13)) for g in groups.values()),"Incomplete training")
    print("Skipped steps",sum(int(r["skips"]) for r in history))
    verified=analyze(rows,METHODS,"M17",OUT)
    for r in read_csv(OUT/"macro.csv"):
        require(all(abs(float(r[k])-verified[r["method"]]["macro_"+k])<1.e-7 for k in ["wer","exact"]),"Score mismatch")
    figures=[]
    for who in ("s1","s2","s20","s22"):
        for draw in "12345":
            group=[r for r in rows if (r["speaker"],r["draw"])==(who,draw)]
            for m in METHODS:figures.append(dict(speaker=who,draw=draw,method=m,**score(group,m)))
    save(OUT/"audited_by_draw.csv",figures)
    print("Frozen method and repeat benchmark verified")
if __name__=="__main__":main()
