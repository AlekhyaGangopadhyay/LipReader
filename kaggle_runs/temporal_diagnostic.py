"""No training. Replay frozen M15B validation readers at two temporal scales."""
from check_m16_reference import (torch,F,plans,features,index,rows,load_teachers,nets,ARMS,
    grid_beam_batch,reference,check,status)
from audit_m16 import analyze, save
import sys
import json
import numpy as np

def resample(x,length):
    return F.interpolate(x.transpose(1,2),size=length,mode="linear",align_corners=True).transpose(1,2).contiguous()

def mean_logits(x,teachers):
    raw=[nets["original"](x,m) if a in ARMS else m(x) for a,m in teachers.items()]
    return torch.stack(raw).mean(0)

@torch.no_grad()
def replay(extra):
    out=reference/("timing_other_clips" if extra else "timing_pilot")
    out.mkdir(exist_ok=True)
    # Predefined symmetric speed perturbation, on frozen visual features only.
    protocol=dict(lengths=[64,75,86],weights=[.25,.5,.25],interpolation="linear",
                  split="outside pilot" if extra else "pilot",enrollment="M15B study",learned_parameters=0)
    (out/"protocol.json").write_text(json.dumps(protocol,indent=2))
    result=[]
    for sp in plans:
        for d in range(1,6 if extra else 3):
            teachers=load_teachers(sp,d)
            subset=[r for r in rows if r["speaker"]==sp and int(r["draw"])==d]
            subset=subset[80:] if extra else subset[:80]
            for first in range(0,len(subset),24):
                part=subset[first:first+24]
                x=torch.from_numpy(features[[index[r["video"]] for r in part],0])
                logits=mean_logits(x,teachers)
                short=resample(mean_logits(resample(x,64),teachers),75)
                long=resample(mean_logits(resample(x,86),teachers),75)
                blended=(short+long+2*logits)/4
                preds=grid_beam_batch(torch.cat([logits,blended]))
                n=len(part)
                for j,r in enumerate(part):
                    result.append(dict(speaker=sp,draw=d,video=r["video"],ref=r["ref"],
                                      saved=r["Mean logits"],original=preds[j],temporal=preds[j+n]))
            status(sp,d,"replayed",len(subset),"validation clips")
    check(len(result)==(6295 if extra else 480),"Coverage mismatch")
    check(sum(r["saved"]!=r["original"] for r in result)<len(result)*.005,"Reproduction mismatch")
    save(out/"predictions.csv",result)
    analyze(result,["saved","original","temporal"],"original",out)
if __name__=="__main__":replay("extra" in sys.argv)
