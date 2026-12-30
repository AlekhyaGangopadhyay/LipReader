"""Generate the self-contained M19 validation experiment with M17 and M18 replay checks."""
import json, hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
doc=json.loads((ROOT/"M18_GRID_Kaggle.ipynb").read_text(encoding="utf8"))
c=["".join(x["source"]) for x in doc["cells"]]
old=c.copy()
c[0]="""# M19 / Can local lip motion resolve “at” and “in”?

Silent GRID videos only. Use the original GRID dataset, M10 weights, M17 GRID Kaggle output and M18 GRID Pilot output. Run on one T4. All packages are available in the Kaggle image. The default run is a **validation experiment**.

1. Locate the preposition using a frozen visual CTC model. Learn a binary 3D convolutional classifier from raw mouth crops and changes between frames. Draw at most three source recordings per word and following letter from each of the 26 original training speakers.
2. Start each speaker and draw from the same source weights. Adapt with the 50 “at” or “in” clips among the same 100 enrollment recordings used by M17. Mix in source clips during adaptation. No query clip contributes to training, batch normalization statistics, stopping or model selection.
3. M19 changes only the preposition and letter. It combines the binary model with M17 sentence evidence for “at” and “in” and takes the letter from the M18 reader. Compare with M17, the unadapted source specialist, both single changes, and M18. Keep every query, including uncertain predictions.
4. The first 80 queries per speaker informed the letter rule in the earlier pilot. Report the other 1,259 clips separately as the **primary comparison**. Also report all 1,499 validation clips. These speakers and overall M17 results have been examined previously. This is exploratory, with two repeated enrollment draws per clip and no new test-speaker claim.
"""
c[1]=old[1].split("PROFILE =")[0].replace("M18","M19")+'''PROFILE="validation"
STAGE="val"
DATA_ROOT=None
BASE_SOURCE="auto"
TEACHER_SOURCE="auto"
LETTER_SOURCE="auto"
RESUME_ROOT=None
INPUT,WORK=Path("/kaggle/input"),Path("/kaggle/working")
SEED=42
CACHE_VERSION="1"
VIS_BATCH,VIDEO_WORKERS,DECODE_BATCH=6,3,32
FIXED_BOX=None
BEAM_WIDTH=8
RANK,TEMPORAL_WIDTH,RESIDUAL_SCALE=16,16,.25
DROPOUT=.35
SEQ_DROPOUT=.25
VARIANTS=("M8-D",)
ARMS={"base":(False,"original"),"risk":(True,"original")}
NQUERY,DRAWS=None,2
GOAL_EXACT,GOAL_WER=85.,2.7
CODE_ID="__HASH__"
# Fixed M18 inference dimensions
HP=dict(rank=2,attention=16,dropout=.12,mix=.50,amp=True)
SPEC=dict(repeats=3,epochs=22,batch=40,source_lr=.0014,adapt_lr=.00025,steps=32,
          window=23,crop=19,weight=.75,seed=177)
'''
c[2]=c[2].replace('check(0<MICRO_BATCH<=BATCH and min(BRANCH_EPOCHS,WARM_EPOCHS)>0,"Invalid training sizes")','')+'''
def locate_letter():
    name="m18_pilot_55b15151ff51bd87.zip"
    dirs=[INPUT/"m18-grid-pilot",INPUT/"notebooks"/"alekhya7gangopadhyay"/"m18-grid-pilot"]
    path=next((p/name for p in dirs if (p/name).is_file()),None) if LETTER_SOURCE=="auto" else Path(LETTER_SOURCE)
    check(path and path.is_file(),"Attach M18 GRID Pilot output")
    check(hashlib.sha256(path.read_bytes()).hexdigest()=="d70999ded81a11fc9ea3ac804ab86501def66b0048f0f8688a88524d0777145d","Wrong M18 file")
    with zipfile.ZipFile(path) as z:
        cfg=json.loads(z.read("config.json"))
        check(cfg["teacher_run"]==teacher_id and digest(cfg)=="55b15151ff51bd87","M18 parent mismatch")
    return path,digest(cfg)
letter_file,letter_id=locate_letter()
status("Verified M18 archive",letter_file)
'''
c[6]=c[6].replace('(240 if PILOT else 1499 if STAGE=="val" else 1995)','1499')
c[6]=c[6].split("check(FIXED_BOX")[0]+'''pilot_keys={k for s in people for k in plans[s]["query"][:80]}
check(len(pilot_keys)==240 and len(query_keys-pilot_keys)==1259,"Partition mismatch")
source_keys=[]
for who,stems in sorted(manifest["train"].items()):
    for prep in "ai":
        for letter in SLOTS[3]:
            options=sorted(v for v in stems if v[2:4]==prep+letter)
            random.Random(f"{SPEC['seed']}-{who}-{prep}-{letter}").shuffle(options)
            source_keys.extend(paths(who,options[:SPEC["repeats"]]))
check(len(set(source_keys))==len(source_keys) and not set(source_keys).intersection(evaluation),"Overlapping source split")
check(all(Path(k).parts[0].split("_")[0] in manifest["train"] for k in source_keys),"Invalid source speaker")
source_set=set(source_keys)
protocol=dict(version="m19-1",code=CODE_ID,manifest=digest(manifest),cache=CACHE_VERSION,seed=SEED,
         shots=100,design="cover",teacher=teacher_id,letter=letter_id,beam=BEAM_WIDTH,draws=DRAWS,
         spec=SPEC,source=digest(source_keys),target_exact=GOAL_EXACT,target_wer_strict=GOAL_WER,
         primary="M19 vs M17 on remaining validation clips")
settings=dict(**protocol,profile=PROFILE,selection=digest([query_rows,order_rows]))
rid=digest(settings)
OUT=WORK/f"m19_{PROFILE}_{rid}"
'''+old[6][old[6].index("OUT.mkdir"):]
c[11]="""## 3 / Locate the preposition without a transcript

For each silent clip find the frame where the sum of the four preposition probabilities is highest. Take a 23-frame window around that peak. The same frozen M1 locator processes training, enrollment and query clips. The source file records missing or unreadable clips. Evaluation requires complete coverage."""
c[12]='''@torch.no_grad()
def locate_windows(raw):
    x=torch.as_tensor(raw,device=DEVICE)
    logits=base(normalize(x.clone()))
    prob=logits.float().softmax(-1)[:,:,list(SLOT_IDS[2])].sum(-1)
    peak=prob.argmax(-1)
    index=(peak[:,None]+torch.arange(-11,12,device=DEVICE)).clamp(0,FRAMES-1)
    return x[torch.arange(len(x),device=DEVICE)[:,None],index],peak

def binary_labels(ks,allowed):
    check(set(ks)<=allowed and not set(ks).intersection(query_keys),"Training label leakage")
    y=[ref(k).split()[2] for k in ks]
    check(set(y)<={"at","in"},"Invalid binary data")
    return torch.tensor([int(w=="in") for w in y],device=DEVICE)

def safe_source(k):
    try:return crop(k),""
    except (OSError,ValueError,RuntimeError) as exc:return None,str(exc)[:220]

def make_source():
    directory=WORK/("m19_windows_"+digest([CODE_ID,source_keys,weight_id]))
    directory.mkdir(exist_ok=True)
    for folder in [directory]+([Path(RESUME_ROOT)/directory.name] if RESUME_ROOT else []):
        if (folder/"available.json").exists():
            meta=json.loads((folder/"available.json").read_text())
            check([r["video"] for r in meta]==source_keys,"Incorrect cached split")
            x=np.load(folder/"windows.npy",mmap_mode="r",allow_pickle=False)
            break
    else:
        shape=(len(source_keys),23,HEIGHT,WIDTH)
        space(directory,int(np.prod(shape)))
        x=np.lib.format.open_memmap(directory/"windows.npy",mode="w+",dtype=np.uint8,shape=shape)
        meta=[];last=time.monotonic()
        with ThreadPoolExecutor(max_workers=VIDEO_WORKERS) as pool:
            for ks in batched(source_keys,VIS_BATCH):
                clips=list(pool.map(safe_source,ks))
                ok=[i for i,(arr,_) in enumerate(clips) if arr is not None]
                peaks={}
                if ok:
                    windows,peak=locate_windows(np.stack([clips[i][0] for i in ok]))
                    x[np.asarray(ok)+len(meta)]=windows.cpu().numpy()
                    peaks=dict(zip(ok,peak.tolist()))
                meta.extend(dict(video=k,peak=peaks.get(i,-1),error=clips[i][1]) for i,k in enumerate(ks))
                if time.monotonic()-last>25 or len(meta)==len(source_keys):
                    status("Source windows",len(meta),"/",len(source_keys));last=time.monotonic()
        x.flush()
        dump(directory/"available.json",meta)
    check(x.dtype==np.uint8 and x.shape==(len(meta),23,HEIGHT,WIDTH),"Source window cache mismatch")
    save_csv(pd.DataFrame(meta),OUT/"source_clips.csv")
    use=[i for i,r in enumerate(meta) if r["peak"]>=0]
    keys=[source_keys[i] for i in use]
    check(len(use)>=.97*len(meta),"Over 3% invalid source clips")
    y=binary_labels(keys,source_set)
    status("Source windows kept",len(use),"of",len(meta),"class counts",y.bincount().tolist())
    return torch.from_numpy(x[use]).to(DEVICE),y
'''
c[13]="## 4 / Load frozen M17 and M18 readers"
c[15]="""## 5 / Train a local motion specialist

The two channels represent normalized grayscale intensity and its temporal difference. Four 3D convolution blocks feed a temporal convolution classifier. Augmentation translates the crop, changes the window start and mirrors video. Source training follows a fixed cosine schedule. Each adaptation starts with fresh source weights and batches containing equal numbers of source and enrollment clips. Batch normalization uses frozen source statistics during adaptation."""
p=old[16]
c[16]=p[:p.index('NAMES=')]+p[p.index('def load_teachers'):p.index('crop_name=')]+'''
METHODS=["M17","M18","Letter only","Source only","Adapted only","M19"]
def load_readers(who,d):
    models_=load_teachers(who,d)
    with zipfile.ZipFile(letter_file) as z:
        item=load_pt(io.BytesIO(z.read(f"{who}_d{d}_focus.pt")))
    check((item["run"],item["speaker"],item["draw"],item["arm"],item["support"])==
          (letter_id,who,d,"focus",plans[who]["support"][d]),"M18 support mismatch")
    extra=Adapted(models_["robust"]).to(DEVICE).restore(item["state"]).requires_grad_(False).eval()
    return models_,extra
for who in people:
    for d in range(1,DRAWS+1):load_readers(who,d)
status("Verified all speaker checkpoints before training")

class MotionNet(nn.Module):
    def __init__(self):
        super().__init__()
        def block(i,o,k,s):
            return nn.Sequential(nn.Conv3d(i,o,k,stride=s,padding=tuple(a//2 for a in k),bias=False),
                                 nn.BatchNorm3d(o),nn.SiLU())
        self.body=nn.Sequential(block(2,16,(3,5,5),(1,2,2)),nn.MaxPool3d((1,2,2)),
                    block(16,32,(3,3,3),(1,1,1)),block(32,64,(3,3,3),(1,2,2)),
                    block(64,96,(3,3,3),(1,2,2)),nn.AdaptiveAvgPool3d((None,1,1)))
        self.temporal=nn.Sequential(nn.Conv1d(96,96,5,padding=2),nn.SiLU(),nn.AdaptiveAvgPool1d(4),
                                    nn.Flatten(),nn.Dropout(.30),nn.Linear(384,2))
    def forward(self,raw):
        offset=random.randrange(5) if self.training else 2
        x=raw[:,offset:offset+19].float()
        if self.training:
            if random.random()<.5:x=x.flip(-1)
            a,b=random.randrange(7),random.randrange(7)
            x=F.pad(x,(3,3,3,3),mode="replicate")[:,:,a:a+HEIGHT,b:b+WIDTH]
        sd,mu=torch.std_mean(x,(1,2,3),keepdim=True)
        x=((x-mu)/sd.clamp_min(4.)).clamp(-4,4)
        motion=(x-x.roll(1,1)).clamp(-2,2)
        motion[:,0]=0.
        z=self.body(torch.stack([x,motion*2],1))
        return self.temporal(z.flatten(2))

def train_model(tag,x,y,initial=None,source_data=None):
    adapting=initial is not None
    local=SPEC["seed"]+sum((i+1)*ord(v) for i,v in enumerate(tag))
    seed(local)
    net=MotionNet().to(DEVICE)
    path=OUT/(tag+".pt")
    if recover(path):
        ck=load_pt(path)
        check(ck["run"]==rid and ck["tag"]==tag,"Wrong checkpoint")
        net.load_state_dict(ck["weights"])
        return net.eval(),ck["history"]
    net.train()
    if adapting:
        net.load_state_dict(initial.state_dict())
        for mod in net.modules():
            if isinstance(mod,nn.BatchNorm3d):mod.eval()
    lr=SPEC["adapt_lr" if adapting else "source_lr"]
    optimizer=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=.015)
    epochs=1 if adapting else SPEC["epochs"]
    bs=SPEC["batch"]
    steps=SPEC["steps"] if adapting else math.ceil(len(x)/bs)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,epochs*steps,eta_min=.08*lr)
    scaler=torch.amp.GradScaler("cuda",enabled=AMP,init_scale=256.)
    hist=[]
    for epoch in range(1,epochs+1):
        start=time.monotonic()
        order=torch.randperm(len(x),device=DEVICE)
        n=correct=skips=0;total=0.
        for step in range(steps):
            if adapting:
                sx,sy=source_data
                i=torch.randint(len(x),(bs//2,),device=DEVICE)
                j=torch.randint(len(sx),(bs//2,),device=DEVICE)
                xx,yy=torch.cat((x[i],sx[j])),torch.cat((y[i],sy[j]))
            else:
                i=order[step*bs:(step+1)*bs];xx,yy=x[i],y[i]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=DEVICE.type,dtype=torch.float16,enabled=AMP):
                z=net(xx)
                loss=F.cross_entropy(z,yy,label_smoothing=.04)
            check(torch.isfinite(loss).item(),"Nonfinite specialist loss")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            norm=nn.utils.clip_grad_norm_(net.parameters(),3.,error_if_nonfinite=not AMP)
            scaler.step(optimizer);scaler.update()
            if torch.isfinite(norm):schedule.step()
            else:skips+=1
            n+=len(yy);correct+=int((z.argmax(1)==yy).sum());total+=loss.item()*len(yy)
        check(skips<steps,"No successful updates")
        hist.append(dict(arm=tag,epoch=epoch,loss=total/n,accuracy=100*correct/n,skips=skips,
                         steps=steps,seconds=time.monotonic()-start))
        status(tag,epoch,"/",epochs,"training loss",round(total/n,4),"skips",skips)
    check(all(torch.isfinite(v).all() for v in net.parameters()),"Invalid specialist")
    save_pt(path,dict(run=rid,tag=tag,weights=state_cpu(net),history=hist))
    return net.eval(),hist

source_data=make_source()
source_model,source_history=train_model("source",*source_data)
crop_name="m19_crops_"+digest([weight_id,CACHE_VERSION,FIXED_BOX,evaluation])
X=array_cache(crop_name,evaluation,(len(evaluation),FRAMES,HEIGHT,WIDTH),np.uint8,read_many)
indices={k:i for i,k in enumerate(evaluation)}
def raw_batch(ks):
    return torch.from_numpy(X[[indices[k] for k in ks]]).to(DEVICE)
def adapt(who,d):
    allowed=set(plans[who]["support"][d])
    keys=sorted(k for k in allowed if ref(k).split()[2] in ("at","in"))
    y=binary_labels(keys,allowed)
    check(y.bincount().tolist()==[25,25],"Unbalanced personal data")
    x=torch.cat([locate_windows(raw_batch(sub))[0] for sub in batched(keys,VIS_BATCH)])
    return train_model(f"{who}_d{d}",x,y,source_model,source_data)
'''
c[17]="""## 6 / Combine visual evidence

Hold the five other M17 words fixed and compute the log probability ratio of the two competing CTC sentences. Add 0.75 times the specialist log odds. Only an M17 prediction of “at” or “in” can change. The letter-only arm replaces the fourth word with the M18 prediction. The main model combines both decisions. No query labels enter the decoder."""
c[18]='''def evidence(logits,words):
    y=torch.tensor([[WORD_ID[w] for w in sent.split()] for sent in words],device=DEVICE)
    n=len(y)
    y=y.repeat_interleave(2,0)
    y[::2,2]=WORD_ID["at"];y[1::2,2]=WORD_ID["in"]
    lp=logits.float().log_softmax(-1).repeat_interleave(2,dim=0).transpose(0,1).contiguous()
    score=-F.ctc_loss(lp,y,torch.full((2*n,),lp.shape[0],dtype=torch.long),
                      torch.full((2*n,),6,dtype=torch.long),reduction="none").reshape(n,2)
    return score[:,1]-score[:,0]

def combine(text,other,margin,shared,local):
    a=text.split();b=other.split()
    def change(odds,letter):
        w=a.copy()
        if odds is not None and w[2] in {"at","in"}:
            w[2]="in" if margin+SPEC["weight"]*odds>0 else "at"
        if letter:w[3]=b[3]
        return " ".join(w)
    return {"M17":text,"M18":other,"Letter only":change(None,True),"Source only":change(shared,False),
            "Adapted only":change(local,False),"M19":change(local,True)}
@torch.no_grad()
def decode_batch(raw,models_,personal):
    bank,extra=models_
    x=normalize(raw)
    z=teacher_logits(x,bank)[2]
    letter=torch.lerp(z,extra(x),HP["mix"])
    beams=grid_beam_batch(torch.cat((z,letter)))
    n=len(raw)
    margin=evidence(z,beams[:n])
    windows,peak=locate_windows(raw)
    def odds(model):
        v=(model(windows)+model(windows.flip(-1)))*.5
        return v[:,1]-v[:,0]
    scores_=torch.stack([margin,odds(source_model),odds(personal)],dim=1)
    check(torch.isfinite(scores_).all(),"Invalid odds")
    return [dict(peak=int(pos),ctc_odds=m,source_odds=s,adapted_odds=a,
                 **combine(beams[i],beams[i+n],m,s,a))
            for i,(pos,(m,s,a)) in enumerate(zip(peak.tolist(),scores_.tolist()))]

def evaluate():
    history=list(source_history);tables=[]
    for who in people:
        for d in range(1,DRAWS+1):
            personal,hist=adapt(who,d)
            history.extend(hist)
            models_=load_readers(who,d)
            path=OUT/f"{who}_d{d}_pred.csv"
            if recover(path):
                table=pd.read_csv(path,keep_default_na=False)
            else:
                rows=[]
                for ks in batched(plans[who]["query"],VIS_BATCH):
                    pred=decode_batch(raw_batch(ks),models_,personal)
                    for k,r in zip(ks,pred):
                        rows.append(dict(speaker=who,draw=d,video=k,ref=ref(k),
                                    subset="pilot" if k in pilot_keys else "remaining",**r))
                table=pd.DataFrame(rows)
                save_csv(table,path)
            check(table.video.tolist()==plans[who]["query"] and table.speaker.eq(who).all() and
                  table.draw.eq(d).all() and table.ref.tolist()==[ref(k) for k in table.video],"Trial mismatch")
            tables.append(table)
            status(who,d,"correct of",len(table),{m:int(table[m].eq(table.ref).sum()) for m in METHODS})
    return pd.concat(tables,ignore_index=True),pd.DataFrame(history)

predictions,history=evaluate()
check(len(predictions)==len(query_keys)*DRAWS and not predictions.duplicated(["video","draw"]).any(),"Invalid coverage")
save_csv(predictions,OUT/"predictions.csv")
save_csv(history,OUT/"training_loss.csv")
def check_replay():
    rows=[]
    for method,path in [("M17",teacher_file),("M18",letter_file)]:
        with zipfile.ZipFile(path) as z:
            original=pd.read_csv(io.BytesIO(z.read("predictions.csv")),keep_default_na=False)
        keys=["speaker","draw","video"]
        left=predictions if method=="M17" else predictions[predictions.subset=="pilot"]
        merged=left.merge(original[keys+["ref",method]],on=keys,how="left",suffixes=("","_old"),validate="one_to_one")
        check(merged.ref.eq(merged.ref_old).all(),"Wrong replay keys")
        changed=int(merged[method].ne(merged[method+"_old"]).sum())
        status(method,"replay differences",changed,"of",len(merged))
        rows.append(dict(method=method,changed=changed,n=len(merged)))
    save_csv(pd.DataFrame(rows),OUT/"replay.csv")
    check(all(r["changed"]/r["n"]<=.002 for r in rows),"Reference replay mismatch")
check_replay()'''
for i in [19,20,21,22,23,24,25,26,27]:
    c[i]=c[i].replace('M18','M19').replace('CTC fusion','Adapted only')
c[19]="## 7 / Compare matched changes across all validation clips"
c[20]=c[20].replace('["Beam50","M17","Attention contrast","Adapted only","M19"]','METHODS')
c[20]=c[20].split('print("Training seconds')[0]+'def transitions():'+c[20].split('def transitions():')[1]
c[22]+='''
parts=[];bounds=[]
for subset,g in predictions.groupby("subset"):
    for m in METHODS:
        per=[report(v,m) for _,v in g.groupby("speaker")]
        stats={k:np.mean([r[k] for r in per]) for k in rates}
        pair=paired(g,"M17",m)
        parts.append(dict(subset=subset,method=m,clips=g.video.nunique(),correct=int(g[m].eq(g.ref).sum()),
                          fixed=pair["fixed"],broken=pair["broken"],**stats))
    vals=effect_table(g).groupby(["speaker","video"],as_index=False)[fields].mean()
    bounds.append(conditional_intervals(vals).assign(subset=subset))
subsets=pd.DataFrame(parts)
intervals_sub=pd.concat(bounds,ignore_index=True)
save_csv(subsets,OUT/"subset_scores.csv")
save_csv(intervals_sub,OUT/"subset_intervals.csv")
display(subsets.round(3));display(intervals_sub.round(3))
'''
c[24]=c[24].split("for arm,color")[0]+'''trace=history[history.arm=="source"]
axes[0].plot(trace.epoch,trace.loss,marker=".",color=blue)
axes[0].set_title("Source training cross-entropy",loc="left")
axes[0].set_xlabel("Epoch")
'''+c[24][c[24].index("for ax,ctrl"):]
c[26]="## 10 / Export weights, source selection and evaluation files"
c[27]=c[27].replace('Reranked is a secondary analysis.','The primary subset excludes the earlier pilot.').replace('## Speaker means (%)','## All validation clips, speaker means (%)').replace('source M17 ZIP','M17 and M18 ZIP files').replace('len(people)*DRAWS*len(NAMES)','len(people)*DRAWS+1').replace('    for before,table in comparisons.items():','''    lines+=["","## Remaining validation clips, speaker means (%)","",
            "| Method | WER | Exact | Fixed | Broken |","|---|---:|---:|---:|---:|"]
    for r in subsets[subsets.subset=="remaining"].itertuples():
        lines.append(f"| {r.method} | {r.wer:.3f} | {r.exact:.3f} | {r.fixed} | {r.broken} |")
    for r in intervals_sub[intervals_sub.subset=="remaining"].itertuples():
        lines.append(f"\\n{r.metric} {r.estimate:+.3f} (conditional 95% interval {r.conditional_low:+.3f} to {r.conditional_high:+.3f})")
    for before,table in comparisons.items():''').replace('## M19 compared with','## All clips, M19 compared with')
c[28]="## 11 / Predict a separate GRID-style clip for an enrolled speaker"
c[29]='''@torch.no_grad()
def predict_video(video_path,speaker,draw=1):
    check(speaker in people and draw in range(1,DRAWS+1),"Use an enrolled speaker and draw")
    frames=read_video(Path(video_path),FIXED_BOX)
    check(abs(len(frames)-FRAMES)<=2 and np.any(frames[1:]!=frames[0]),"Expected three seconds of motion")
    frames=frames[np.linspace(0,len(frames)-1,FRAMES).round().astype(int)]
    personal=MotionNet().to(DEVICE)
    ck=load_pt(OUT/f"{speaker}_d{draw}.pt")
    check(ck["run"]==rid,"Wrong run")
    personal.load_state_dict(ck["weights"])
    return decode_batch(torch.from_numpy(frames[None]).to(DEVICE),load_readers(speaker,draw),personal.eval())[0]
# print(predict_video("/kaggle/input/my-clips/clip.mpg","s14")["M19"])'''
from m19_methods import extend
extend(c,ROOT)
code=hashlib.sha256("\n\n".join(t for i,t in enumerate(c) if doc["cells"][i]["cell_type"]=="code").encode()).hexdigest()[:16]
c[1]=c[1].replace("__HASH__",code)
for i,(cell,t) in enumerate(zip(doc["cells"],c)):
    cell["id"]=f"m19-{i:02d}"
    if cell["cell_type"]=="code":compile(t,cell["id"],"exec")
    cell["source"]=t.splitlines(keepends=True)
(ROOT/"M19_GRID_Kaggle.ipynb").write_text(json.dumps(doc,ensure_ascii=False,indent=1),encoding="utf8")
print("M19",code)
