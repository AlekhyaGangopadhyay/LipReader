"""Check identities of clips and labels, enrollment schedules, and every M17 score."""
from collections import Counter,defaultdict
from statistics import mean
from audit_m15b import ROOT,read_csv,reference,require,score
from audit_m16 import save
from context_design import make_design,verify_draw
from pathlib import Path
import json,sys

def audit(folder):
    path=ROOT/folder/"output"
    cfg=json.loads((path/"config.json").read_text())
    is_test=cfg["profile"]=="test"
    old=ROOT/("m15b_benchmark" if is_test else "m15b_study")/"output"
    src=read_csv(old/"predictions.csv")
    rows=read_csv(path/"predictions.csv")
    key=lambda r:(r["speaker"],int(r["draw"]),r["video"])
    prior={key(r):r for r in src}
    require(len(rows)==len(prior)==(9975 if is_test else 7495) and set(map(key,rows))==set(prior),"Query mismatch")
    require(all(r["ref"]==prior[key(r)]["ref"]==reference(r["video"]) for r in rows),"Reference mismatch")
    changed=sum(r["Mean logits"]!=prior[key(r)]["Mean logits"] for r in rows)
    print("Control replay differences",changed)
    speakers=sorted(set(r["speaker"] for r in rows))
    queries=set(r["video"] for r in rows)
    require(len(queries)*5==len(rows),"Expected five draws per query")
    groups=defaultdict(list)
    for r in read_csv(path/"all_enrollments.csv"):
        require(r["video"] not in queries and r["ref"]==reference(r["video"]),"Invalid support")
        require(r["video"].startswith(r["speaker"]+"_processed/"),"Wrong enrollment speaker")
        groups[r["speaker"],r["design"],int(r["draw"])].append(Path(r["video"]).stem)
    require(len(groups)==len(speakers)*3*5,"Unexpected support groups")
    historic=read_csv(old/"enrollment.csv")
    for who in speakers:
        orig=[[Path(r["video"]).stem for r in historic if r["speaker"]==who and int(r["draw"])==d] for d in range(1,6)]
        for mode in ("original","redistribute","cover"):
            expected=orig if mode=="original" else make_design(orig,who,mode,cfg["seed"])
            for d,clips in enumerate(expected,1):
                actual=groups[who,mode,d]
                verify_draw(actual)
                require(sorted(clips)==sorted(actual),"Unexpected enrollment sample")
    results=[]
    for stored in read_csv(path/"macro.csv"):
        m=stored["method"]
        pooled=score(rows,m)
        scores=[score([r for r in rows if r["speaker"]==s],m) for s in speakers]
        exact,wer=(mean(x[k] for x in scores) for k in ("exact","wer"))
        require(abs(exact-float(stored["exact"]))<1e-7 and abs(wer-float(stored["wer"]))<1e-7,"Score mismatch")
        counts=Counter((r["ref"].split()[2],r[m].split()[2]) for r in rows)
        fixed=sum(r["Mean logits"]!=r["ref"]==r[m] for r in rows)
        lost=sum(r["Mean logits"]==r["ref"]!=r[m] for r in rows)
        results.append(dict(method=m,macro_exact=exact,macro_wer=wer,correct=pooled["correct"],
                 word_edits=pooled["edits"],fixed=fixed,lost=lost,at_in_swaps=counts['at','in']+counts['in','at']))
    save(path/"independent_audit.csv",results)
    for r in results:print(r)
    print("Verified",len(queries),"unique clips",len(rows),"predictions per model",len(groups),"support lists")

if __name__=="__main__":audit(sys.argv[1])
