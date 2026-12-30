"""Audit replay, equal training budgets, and full GRID validation coverage for the consolidated notebook."""
import hashlib, json, math
from collections import defaultdict
from audit_m19 import OUT as prior, ROOT, METHODS as prior_methods
from audit_m16 import analyze,save
from audit_m15b import require,read_csv,reference

WORK=ROOT/"m20_validation"
OUT=WORK/"output"
METHODS=prior_methods+["Late tuning","Full tuning","Full BN","Tuned ensemble","M20"]

def main():
    expected=json.loads((WORK/"submitted.json").read_text())
    require(hashlib.sha256((WORK/"M20_GRID_Kaggle.ipynb").read_bytes()).hexdigest()==expected["sha256"],"Source changed")
    cfg=json.loads((OUT/"config.json").read_text())
    baseline=json.loads((prior/"config.json").read_text())
    require(not cfg["rebuild"] and all(cfg[k]==baseline[k] for k in ["manifest","teacher","letter","selection","seed","draws","shots","beam","design"]),"Source mismatch")
    for file in ["queries.csv","enrollment.csv"]:
        require(read_csv(prior/file)==read_csv(OUT/file),"Inconsistent "+file)
    key=lambda r:(r["video"],r["speaker"],r["draw"])
    old={key(r):r for r in read_csv(prior/"predictions.csv")}
    rows=read_csv(OUT/"predictions.csv")
    require(len(rows)==len(old)==2998 and set(map(key,rows))==set(old),"Invalid coverage")
    for r in rows:
        require(r["ref"]==reference(r["video"]),"Label mismatch")
        require(all(r[k]==old[key(r)][k] for k in prior_methods+["subset","ref"]),"Prior method changed")
        require(r["M17"]==r["Replay"],"Baseline replay mismatch")
    print("All 2998 M17 replay predictions match. Ten reference results unchanged.")
    history=read_csv(OUT/"tuning_trace.csv")
    groups=defaultdict(list);pars=defaultdict(set)
    for r in history:
        groups[r["speaker"],r["draw"],r["arm"]].append(r)
        require(int(r["updates"])+int(r["skips"])==10 and math.isfinite(float(r["loss"])),"Update mismatch")
        pars[r["arm"]].add(int(r["params"]))
    require(len(groups)==18 and all([int(r["epoch"]) for r in g]==list(range(1,13)) for g in groups.values()),"Bad training budget")
    require(all(len(v)==1 for v in pars.values()) and pars["full"]==pars["stats"] and min(pars["late"])<min(pars["full"]),"Model size mismatch")
    print("Trainable counts",dict(pars),"skips",sum(int(r["skips"]) for r in history))
    results=[]
    for subset in ("pilot","remaining","all"):
        sub=[r for r in rows if subset=="all" or r["subset"]==subset]
        dest=OUT if subset=="all" else OUT/subset
        dest.mkdir(exist_ok=True)
        verified=analyze(sub,METHODS,"M17",dest)
        reported=read_csv(OUT/"macro.csv") if subset=="all" else [r for r in read_csv(OUT/"subset_scores.csv") if r["subset"]==subset]
        require(len(reported)==len(METHODS) and {r["method"] for r in reported}==set(verified),"Missing results")
        for r in reported:
            v=verified[r["method"]]
            require(all(abs(v["macro_"+k]-float(r[k]))<1.e-7 for k in ["wer","exact"]),"Metric mismatch")
            results.append(dict(subset=subset,**v))
    save(OUT/"audited_results.csv",results)
    print("Verified 15 methods on 1,499 clips, two draws.")
if __name__=="__main__":main()
