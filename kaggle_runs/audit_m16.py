"""Recompute GRID results from predictions and enrollment records. No training or uploads."""
from pathlib import Path
from collections import Counter,defaultdict
from statistics import mean
import json, csv, ast, base64, zlib, sys
from audit_m15b import ROOT, SLOTS, reference, read_csv, require, score

def save(path,rows):
    with path.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def parse_manifest(path):
    doc=json.loads(path.read_text(encoding="utf8"))
    data=max((x.value for x in ast.walk(ast.parse("".join(doc["cells"][5]["source"])))
              if isinstance(x,ast.Constant) and isinstance(x.value,str)), key=len)
    return json.loads(zlib.decompress(base64.b64decode(data)))

def analyze(rows,methods,reference_name,directory):
    pooled=[]
    rates=[]
    for method in methods:
        per={}
        for sp in sorted(set(r["speaker"] for r in rows)):
            sub=[r for r in rows if r["speaker"]==sp]
            stat=score(sub,method)
            conf=Counter()
            for row in sub:
                a=row["ref"].split()
                b=row[method].split()
                require(len(b)==6 and all(t in g for t,g in zip(b,SLOTS)),"Invalid sentence")
                for j,(word,pred) in enumerate(zip(a,b)):
                    if word!=pred:conf[(j,word,pred)]+=1
            require(sum(conf.values())==stat["edits"],"Expected GRID edits")
            per[sp]=dict(method=method,speaker=sp,**stat,
                         at_to_in=conf[2,"at","in"],in_to_at=conf[2,"in","at"],
                         letter=sum(v for (slot,_,_),v in conf.items() if slot==3),
                         prep=sum(v for (slot,_,_),v in conf.items() if slot==2))
            rates.append(per[sp])
        correct=lambda m,r:r[m]==r["ref"]
        fixed=sum(not correct(reference_name,r) and correct(method,r) for r in rows)
        broken=sum(correct(reference_name,r) and not correct(method,r) for r in rows)
        summary=dict(method=method,macro_exact=mean(x["exact"] for x in per.values()),
                     macro_wer=mean(x["wer"] for x in per.values()),fixed=fixed,broken=broken,net=fixed-broken,
                     **{k:sum(x[k] for x in per.values()) for k in ["n","correct","edits","at_to_in","in_to_at","letter","prep"]})
        pooled.append(summary)
    save(directory/"independent_audit.csv",pooled)
    save(directory/"speaker_diagnostics.csv",rates)
    for o in pooled:print(f"{o['method']:20s} exact {o['macro_exact']:.3f}%  WER {o['macro_wer']:.3f}%  at/in {o['at_to_in']+o['in_to_at']}   net {o['net']:+d}")
    return {r["method"]:r for r in pooled}

def prior():
    out=ROOT/"m16_pilot"/"reference"
    out.mkdir(exist_ok=True)
    study=read_csv(ROOT/"m15b_study"/"output"/"predictions.csv")
    manifest=parse_manifest(ROOT.parent/"M16_GRID_Kaggle.ipynb")
    rows=[r for r in study if int(r["draw"])<=2 and Path(r["video"]).stem in manifest["val"][r["speaker"]]["query"][:80]]
    require(len(rows)==480 and len(set(r["video"] for r in rows))==240,"Incorrect pilot")
    analyze(rows,["Beam50","Robust","Mean logits","M15B"],"Mean logits",out)
    for name,sub in [("pilot",rows),("study",study)]:
        results=[]
        for stage in ["base","preposition","letter","both","at_in"]:
            hits=edits=0
            for r in sub:
                y=r["ref"].split()
                p=r["Mean logits"].split()
                if stage in ["preposition","both"] or (stage=="at_in" and {y[2],p[2]}=={"at","in"}):p[2]=y[2]
                if stage in ["letter","both"]:p[3]=y[3]
                hits+=p==y
                edits+=sum(a!=b for a,b in zip(p,y))
            results.append(dict(split=name,perfect_correction=stage,n=len(sub),correct=hits,edits=edits,
                          pooled_exact=100*hits/len(sub),pooled_wer=100*edits/(len(sub)*6)))
        save(out/(name+"_oracle.csv"),results)
        print(name,"diagnostic only",[(r["perfect_correction"],round(r["pooled_exact"],2)) for r in results])

def run(folder):
    work=ROOT/folder
    out=work/"output"
    cfg=json.loads((out/"config.json").read_text())
    profile=cfg["profile"]
    split="test" if profile=="test" else "val"
    doc=parse_manifest(work/"M16_GRID_Kaggle.ipynb")
    prior_path=ROOT/("m15b_benchmark" if split=="test" else "m15b_study")/"output"
    k=lambda r:(r["speaker"],int(r["draw"]),r["video"])
    old={k(r):r for r in read_csv(prior_path/"predictions.csv")}
    old_enroll={k(r):r for r in read_csv(prior_path/"enrollment.csv")}
    enrollment=read_csv(out/"enrollment.csv")
    draws=2 if profile=="pilot" else 5
    require(len(enrollment)==len(doc[split])*draws*100,"Enrollment size")
    require(len({k(r) for r in enrollment})==len(enrollment) and
            all(old_enroll[k(r)]==r for r in enrollment),"Enrollment mismatch")
    rows=read_csv(out/"predictions.csv")
    expected={(sp,d,sp+"_processed/"+v+".mpg") for sp,m in doc[split].items()
              for d in range(1,draws+1) for v in m["query"][:80 if profile=="pilot" else None]}
    require(len(rows)==len(expected) and {k(r) for r in rows}==expected,"Incomplete query set")
    require(not set(r["video"] for r in rows).intersection(r["video"] for r in enrollment),"Enrollment overlap")
    require(all(r["ref"]==reference(r["video"])==old[k(r)]["ref"] for r in rows),"Bad query label")
    macro=read_csv(out/"macro.csv")
    methods=["Beam50","Robust","Mean logits","Attention CTC","Attention contrast","CTC fusion","M16"]
    require(set(methods)=={r["method"] for r in macro},"No method may be dropped")
    tab=analyze(rows,methods,"Mean logits",out)
    for r in macro:
        for name in ("wer","exact"):
            require(abs(tab[r["method"]]["macro_"+name]-float(r[name]))<1e-7,"Incorrect reporting")
    for m in methods[:3]:
        print(m,"reproduction discrepancies",sum(r[m]!=old[k(r)][m] for r in rows))
    print("Matched query scores verified",profile,len(rows))
if __name__=="__main__":
    if len(sys.argv)==1:prior()
    else:run(sys.argv[1])
