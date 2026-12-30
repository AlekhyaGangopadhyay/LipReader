"""Post-hoc validation diagnostic. No training, label-based decisions or Kaggle submission."""
from audit_m15b import ROOT, read_csv, score
from audit_m16 import save
out=ROOT/"m18_pilot"/"output"
rows=read_csv(out/"predictions.csv")
for r in rows:
    words=r["M17"].split()
    words[3]=r["M18"].split()[3]
    r["Letter only"]=" ".join(words)
summary=[]
for speaker in ["all"]+sorted({r["speaker"] for r in rows}):
    part=[r for r in rows if speaker=="all" or r["speaker"]==speaker]
    for method in ["M17","M18","Letter only"]:
        result=dict(speaker=speaker,method=method,**score(part,method),
            fixed=sum(r["M17"]!=r["ref"]==r[method] for r in part),
            broken=sum(r["M17"]==r["ref"]!=r[method] for r in part))
        summary.append(result)
        print(result)
save(out/"posthoc_letter_only.csv",summary)
