"""Produce the prompt coverage experiment. This builder never submits a job."""
from pathlib import Path
import json,hashlib,textwrap

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
doc=json.loads((ROOT/"M15B_GRID_Kaggle.ipynb").read_text(encoding="utf8"))
def s(i):return "".join(doc["cells"][i]["source"])
cells=[]
def add(text,kind="code"):
    text=textwrap.dedent(text).strip()
    c=dict(cell_type=kind,id=f"m17-{len(cells):02d}",metadata={},source=text.splitlines(keepends=True))
    if kind=="code":
        compile(text,c["id"],"exec")
        c.update(execution_count=None,outputs=[])
    cells.append(c)
def md(text):add(text,"markdown")

md("""
# M17 / Does covering word combinations improve speaker adaptation?
**Visual GRID speech · 100 labeled enrollment clips per speaker · five draws**

Does coverage of preposition–letter pairs matter when the number of examples for each individual word is fixed? Every reader uses the same architecture, learning schedule, decoding and query sets. Only enrollment selection changes.

* **Mean logits** uses the four saved M15B readers with balanced individual word counts.
* **Redistributed** assigns the same 500 total enrollment exposures across five draws more evenly. The number of times every individual clip is used stays fixed. No prediction uses more than one draw.
* **M17** maximizes the number of distinct preposition–letter pairs in each 100-clip draw. Repeated use of identical clips across draws is discouraged when maximum coverage permits. The original pool contains more than 100 available prompt identifiers. The selection algorithm reads only their six-character prompt codes. The video features used for fitting are limited to the selected 100.

The primary comparison is M17 versus Mean logits. The redistributed comparison controls total exposure to each clip across the entire experiment. Do not interpret higher pair coverage itself as improved recognition.

Use the same GRID, M10 weights and M15B GRID Study output as M16. The M15B output must include the feature array and ZIP. The default is the full validation study. For a repeat benchmark use the M15B GRID Benchmark output and the completed M17 study ZIP via STUDY_SOURCE. All speaker and clip splits stay fixed. Benchmark speakers were previously evaluated.
""")
p=s(1).replace('M15B','M17').replace('PROFILE = "pilot"   # pilot, study, test','PROFILE = "study"   # study or test')
p=p.replace('("pilot","study","test")','("study","test")').replace('Use pilot, study or test','Use study or test')
add(p.replace('CODE_ID="6646f57c54624a54"','CODE_ID="__CODE_ID__"\nSOURCE_ROOT=None  # optional previous M15B output folder'))
add(s(2)+r'''
prior_slug,prior_file,prior_sha={
 "val":("m15b-grid-study","m15b_study_958d3fe5b8411f95.zip","7c2fe1f4990d633fc972d7a72f0db130812f3c2c8015cd6dd684d0273b540bfe"),
 "test":("m15b-grid-benchmark","m15b_test_9e76a0fb4e0ab030.zip","49d652f941fee28bc616ca8f759820d89a3838392c83f678276ce2d27509304b")
}[STAGE]
roots=[Path(SOURCE_ROOT)] if SOURCE_ROOT else [INPUT/prior_slug,INPUT/"notebooks"/"alekhya7gangopadhyay"/prior_slug]
prior=next((r for r in roots if (r/prior_file).is_file()),None)
check(prior is not None,f"Attach {prior_slug}, including {prior_file}")
check(hashlib.sha256((prior/prior_file).read_bytes()).hexdigest()==prior_sha,"Wrong M15B archive")
status("Verified historical control",prior)
''')
md("""## 1 / Lock the speaker splits and generate the prompt assignments

Each draw contains four clips per letter and 25 per preposition. The flow network has one edge for each available clip. A repeated pair has a cost high enough that avoiding repeated pairs takes priority over every tie-breaker. Redistribution enforces floor and ceiling bounds on the remaining count for every pair.
""")
add(s(4));add(s(5))
p=s(6).replace('M15B','M17').replace('m15b','m17').replace('M17 vs Beam50','M17 vs Mean logits')
add((HERE/"context_design.py").read_text(encoding="utf8")+'\n\n'+p+r'''
def prepare_designs():
    designs={};summary=[];records=[]
    for who in people:
        original=[plans[who]["support"][d] for d in range(1,6)]
        stems=[[Path(k).stem for k in row] for row in original]
        designs[who]={}
        for mode in ("original","redistribute","cover"):
            raw=stems if mode=="original" else make_design(stems,who,mode,SEED)
            ordered=[paths(who,order_balance(codes,who,d)) for d,codes in enumerate(raw,1)]
            check(mode!="original" or ordered==original,"Order mismatch")
            check(all(set(row)<=support_keys and set(row).isdisjoint(query_keys) for row in ordered),"New or leaked enrollment clips")
            designs[who][mode]=dict(enumerate(ordered,1))
            summary.append(dict(speaker=who,design=mode,**summarize(raw)))
            for d,row in enumerate(ordered,1):
                records.extend(dict(speaker=who,design=mode,draw=d,rank=i,video=k,ref=ref(k)) for i,k in enumerate(row,1))
    totals=pd.DataFrame(summary)
    save_csv(totals,OUT/"designs.csv")
    save_csv(pd.DataFrame(records),OUT/"all_enrollments.csv")
    display(totals.round(2))
    return designs,totals
designs,coverage=prepare_designs()
''')
md("""## 2 / Check mouth crops and the CTC decoder
The original enrollment previews are for quality control only. The stored visual sequences are shared across methods. No statistics are estimated across query clips.
""")
for i in [8,9,10]:add(s(i))
md(s(11))
add(s(12).split("@torch.enable_grad()")[0])
md("## 3 / Verify the saved M1 feature cache")
p=s(14).replace("list(readers),CODE_ID","list(readers),'6646f57c54624a54'")
p=p.replace('X=array_cache(cache_name,feature_keys,(len(feature_keys),len(readers),75,512),np.float32,encode_batch)',r'''
feature_path=prior/cache_name/"values.npy"
check(feature_path.is_file(),f"Missing M15B feature array at {feature_path}")
X=np.load(feature_path,allow_pickle=False,mmap_mode="r")
check(X.shape==(len(feature_keys),1,75,512) and X.dtype==np.float32,"Cache shape error")
status("Using cached GRID features",X.shape)
''')
add(p)
md("""## 4 / Fit the same four readers separately for each enrollment design
Each arm uses M1 initialization. The adapters use 50 updates and the two sequence fine-tuning models use 100. The control predictions come from the previous frozen M15B run. The four controls are also replayed using the original checkpoints to verify feature alignment. The four frame-level logits are averaged before beam search, separately within each draw and design.
""")
p=s(16)
p=p[:p.index("def slot_decode")]
p=p.replace('ks==plans[who]["support"][d]','ks==designs[who][mode][d]')
p=p.replace('def fit_arm(who,d,arm,ks,features):','def fit_arm(who,d,arm,ks,features,mode):')
p=p.replace('def fit_sequence(who,d,arm,ks,features):','def fit_sequence(who,d,arm,ks,features,mode):')
p=p.replace('fit(who,d,arm,ks,features)','fit(who,d,arm,ks,features,mode)')
p=p.replace('METHODS=["Greedy50",*NAMES.values(),"Pair","Mean logits","M15B"]','METHODS=["Mean logits","Redistributed","M17"]')
p=p.replace('def trial(who,d):\n    ks=plans[who]["support"][d]', '''def trial(who,d,mode):
    ks=designs[who][mode][d]''')
p=p.replace('path=OUT/f"{who}_d{d}_{arm}.pt"','path=OUT/f"{who}_d{d}_{mode}_{arm}.pt"')
add(p+r'''
def historical_models(who,d):
    items={}
    with zipfile.ZipFile(prior/prior_file) as z:
        for arm in NAMES:
            item=load_pt(io.BytesIO(z.read(f"{who}_d{d}_{arm}.pt")))
            check(item["support"]==designs[who]["original"][d] and item["model_id"]==weight_id,"Control mismatch")
            items[arm]=item
    return trial_models(items)
@torch.no_grad()
def predict(features,trained):
    x=features[:,0].contiguous()
    logits=torch.stack([nets["original"](x,trained[a]) if a in ARMS else trained[a](x) for a in NAMES]).mean(0)
    check(torch.isfinite(logits).all(),"Invalid logits")
    return grid_beam_batch(logits)
''')
md("## 5 / Score each enrollment independently on paired queries")
add(r'''
@torch.no_grad()
def evaluation_only(trained,ks):
    return [h for batch in batched(ks,DECODE_BATCH) for h in predict(fetch(batch),trained)]
def run_all():
    tables=[];losses=[];times=[]
    for who in people:
        ks=plans[who]["query"]
        for d in range(1,DRAWS+1):
            df=pd.DataFrame(dict(speaker=who,draw=d,video=ks,ref=[ref(k) for k in ks]))
            df["Mean logits"]=evaluation_only(historical_models(who,d),ks)
            for mode,name in [("redistribute","Redistributed"),("cover","M17")]:
                items=trial(who,d,mode)
                for a,item in items.items():
                    losses.extend(dict(**v,design=mode) for v in item["history"])
                    times.append(dict(speaker=who,draw=d,arm=a,design=mode,training_seconds=item["seconds"]))
                df[name]=evaluation_only(trial_models(items),ks)
                status(who,d,name,"correct",int(df[name].eq(df.ref).sum()),"vs",int(df["Mean logits"].eq(df.ref).sum()))
            save_csv(df,OUT/f"{who}_d{d}_pred.csv")
            tables.append(df)
    return pd.concat(tables,ignore_index=True),pd.DataFrame(losses),pd.DataFrame(times)
predictions,history,training_times=run_all()
check(len(predictions)==len(query_keys)*DRAWS and not predictions.duplicated(["video","draw"]).any(),"Wrong coverage")
check(len(history)==len(people)*DRAWS*2*(len(ARMS)*max(SAVE_STEPS)+2*SEQ_STEPS),"Incomplete history")
save_csv(predictions,OUT/"predictions.csv")
save_csv(history,OUT/"training_loss.csv")
save_csv(training_times,OUT/"training_times.csv")
with zipfile.ZipFile(prior/prior_file) as z:
    historic=pd.read_csv(io.BytesIO(z.read("predictions.csv")),keep_default_na=False)
joined=predictions.merge(historic,on=["speaker","video","draw","ref"],validate="one_to_one",suffixes=("","_old"))
check(len(joined)==len(predictions),"Mismatch in paired validation")
diff=int(joined["Mean logits"].ne(joined["Mean logits_old"]).sum())
status("Control replay differences",diff,"of",len(joined))
check(diff<=.005*len(joined),"Baseline mismatch. Check feature alignment.")
''')
md("""## 6 / Compare changed sentences
Each method receives the same 100-label budget and the same query clips. Enrollment identities vary by design. The change counts are paired by query and draw. Repeated draws are not independent speakers.
""")
p=s(20).replace("M15B","M17").replace('["Risk","Pair","Sequence","Robust","Mean logits","Beam50"]','["Redistributed","Mean logits"]')
p=p.replace('["Beam50","Risk","Sequence","Robust","M17"]','METHODS').replace('Beam50','Mean logits')
add(p)
md(s(21).replace("M15B","M17").replace("## 9","## 7"))
p=s(22).replace("M15B","M17").replace('baseline="Beam50"','baseline="Mean logits"').replace('vs Beam50','vs Mean logits')
add(p.replace('["Sequence","Robust","Risk","Pair","Mean logits","Beam50"]','METHODS[:-1]'))
md("## 8 / Enrollment diversity, recognition and confusion matrices")
p=s(24)
add(p.split("fig,axes")[0]+r'''
fig,axes=plt.subplots(1,2,figsize=(13,4),layout="constrained")
for ax,k,title in zip(axes,["coverage","shared"],["Distinct word pairs per draw","Shared clips per pair of draws"]):
    coverage.pivot(index="speaker",columns="design",values=k)[["original","redistribute","cover"]].plot.bar(
            ax=ax,color=[gray,blue,teal],rot=0)
    ax.set_title(title,loc="left");ax.legend(frameon=False,fontsize=8)
    ax.set_ylim(0,coverage[k].max()*1.4)
finish_plot(fig,"02_coverage")
'''+p[p.index("chart=macro"):].replace("M15B","M17").replace("Beam50","Mean logits").replace('"Sequence"','"Redistributed"'))
add(s(25).replace("M15B","M17").replace("Beam50","Mean logits").replace("Risk","Redistributed"))
md("## 9 / Save all draw assignments and adapted models")
add(s(27).replace("M15B","M17").replace("All arms use identical enrollment clips. The primary control is Beam50.",
    "The enrollment budget is fixed at 100 labeled clips. The primary control is Mean logits with the original assignments.")
    .replace("len(people)*DRAWS*len(NAMES)","len(people)*DRAWS*len(NAMES)*2"))
md("## 10 / Apply the selected enrollment design to another matched GRID video")
add(s(29).replace('items=trial(speaker,draw)','items=trial(speaker,draw,"cover")')
    .replace('return {k:v[0] for k,v in out.items()}','return out[0]'))
code_hash=hashlib.sha256('\n\n'.join(''.join(c["source"]) for c in cells if c["cell_type"]=="code").encode()).hexdigest()[:16]
cells[1]['source']=[l.replace("__CODE_ID__",code_hash) for l in cells[1]['source']]
doc["cells"]=cells
(ROOT/"M17_GRID_Kaggle.ipynb").write_text(json.dumps(doc,ensure_ascii=False,indent=1),encoding="utf8")
print(code_hash)
