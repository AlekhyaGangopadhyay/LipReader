from collections import defaultdict
from audit_m15b import read_csv,require,ROOT
from audit_m16 import save
from context_effect import summary
import numpy as np
prior=ROOT/"m17_benchmark"/"output"
out=ROOT/"m20_repeat"/"output"
key=lambda r:(r["speaker"],r["draw"],r["video"])
before={key(r):r for r in read_csv(prior/"predictions.csv")}
final=read_csv(out/"predictions.csv")
effects=[]
for ctrl in ["Mean logits","Redistributed","M17"]:
    changes=defaultdict(list);fixed=lost=0
    for r in final:
        ref=r["ref"]
        orig=before[key(r)]
        require(orig["ref"]==ref and orig["M17"]==r["M17"],"Replay mismatch")
        a,b=orig[ctrl],r["M20"]
        def errors(pred):
            return np.array([100.*(pred!=ref),100*sum(x!=y for x,y in zip(pred.split(),ref.split()))/6])
        fixed+=int(a!=ref==b);lost+=int(a==ref!=b)
        changes[r["speaker"],r["video"]].append(errors(a)-errors(b))
    require(len(changes)==1995 and all(len(v)==5 for v in changes.values()),"Wrong paired query count")
    point,low,high=summary([(k[0],np.mean(v,axis=0)) for k,v in changes.items()])
    for i,m in enumerate(["exact_gain","wer_reduction"]):
        effects.append(dict(control=ctrl,metric=m,estimate=point[i],lower=low[i],upper=high[i],fixed=fixed,lost=lost,net=fixed-lost))
save(out/"paired_vs_original.csv",effects)
for row in effects:print(row)
