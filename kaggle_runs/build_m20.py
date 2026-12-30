"""Consolidated M19 workflow plus end-to-end baselines, with a cache for completed experiments."""
from pathlib import Path
import json,hashlib,textwrap
root=Path(__file__).resolve().parent.parent
doc=json.loads((root/"M19_GRID_Kaggle.ipynb").read_text(encoding="utf8"))
s=["".join(cell["source"]) for cell in doc["cells"]]
c=s.copy()
c[0]="""# GRID / Fifteen matched methods for personalized sentence recognition

Run on one T4 with GRID, the M10 weights, M17 GRID Kaggle, M18 GRID Pilot and M19 GRID Validation outputs. The default reuses the ten completed M19 predictions, subject to identity checks, and their exact video crops. Set REBUILD_PREVIOUS to True to refit those methods from their inputs in this same notebook. Results are exploratory validation. No test speaker appears here.

**Question.** How much does a full model update help relative to the M17 ensemble? Compare late-layer tuning, full tuning with fixed batch normalization statistics and full tuning with updated statistics. Decoding, batches, number of epochs, enrollment identity and augmentation schedules are matched. The primary fusion M20 combines the three tuned models and M17. Its validation results are exploratory. All 15 methods are reported regardless of rank.

"""+s[0].replace("# M19 /","## M19 /").replace("M19 is the primary fusion","Within the earlier experiment, M19 is the primary fusion")
c[1]=s[1].replace('M19 | GRID','M20 | GRID').replace('CODE_ID="d6edcb91f83c75e6"','CODE_ID="__CODE_ID__"')+'''
REBUILD_PREVIOUS=False
M19_SOURCE="auto"
TRAIN=dict(epochs=12,batch=10,micro=5,visual_lr=.000060,temporal_lr=.00038,weight_decay=.01,
           arms=["late","full","stats"],seed=460)
'''
c[6]=s[6].replace('version="m19-1"','version="m20-1",train=TRAIN,rebuild=REBUILD_PREVIOUS').replace('primary="M19 vs M17 on remaining validation clips"','primary="M20 vs M17 on validation"').replace('WORK/f"m19_', 'WORK/f"m20_')
c[8]=s[8].split("preview_images={")[0]+s[8][s[8].index("def batched("):]+'''
if REBUILD_PREVIOUS:
    preview_images={k:crop(k) for k in preview}
else:
    prior_name="m19_validation_b172d6f6d600e419.zip"
    dirs=[INPUT/"m19-grid-validation",INPUT/"notebooks"/"alekhya7gangopadhyay"/"m19-grid-validation"]
    prior=next((p for p in dirs if (p/prior_name).exists()),None) if M19_SOURCE=="auto" else Path(M19_SOURCE)
    check(prior is not None,"Attach M19 GRID Validation")
    previous=prior/prior_name
    check(hashlib.sha256(previous.read_bytes()).hexdigest()=="a50a263f90aebc785bf704c41a85e511c6ba84237e0ee9015a7c6054fd8c8c0f","Different M19 archive")
    with zipfile.ZipFile(previous) as z:
        config=json.loads(z.read("config.json"))
        check(config["selection"]==settings["selection"] and config["teacher"]==teacher_id and config["letter"]==letter_id,"Protocol mismatch")
        prior_predictions=pd.read_csv(io.BytesIO(z.read("predictions.csv")),keep_default_na=False)
    cache="m19_crops_"+digest(["2b0230edf048590975704dd58153a0c4295c808cfe5b1e1e605dda044449d148",CACHE_VERSION,FIXED_BOX,evaluation])
    X=np.load(prior/cache/"values.npy",mmap_mode="r",allow_pickle=False)
    check(X.shape==(len(evaluation),FRAMES,HEIGHT,WIDTH) and X.dtype==np.uint8,"Cached crops mismatch")
    indices={k:i for i,k in enumerate(evaluation)}
    preview_images={k:X[indices[k]] for k in preview}
    status("Verified archived predictions and",len(X),"cached clips")
'''+s[8][s[8].index('fig,axes='):s[8].index('def batched(')]
def wrap(t):
    return "if REBUILD_PREVIOUS:\n"+textwrap.indent(t,"    ")
i=s[16].index('source_data=make_source()')
c[16]=s[16][:i]+wrap(s[16][i:])+'\nelse:\n    def raw_batch(ks):return torch.from_numpy(X[[indices[k] for k in ks]]).to(DEVICE)'
c[18]=wrap(s[18])+'\n    prior_predictions=predictions.copy()\n'+'''
PRIOR=list(METHODS)
check(len(prior_predictions)==len(query_keys)*DRAWS and not prior_predictions.duplicated(["video","draw"]).any(),"Previous row count")
METHODS=PRIOR+["Late tuning","Full tuning","Full BN","Tuned ensemble","M20"]
def jitter(x,rng):
    n=len(x)
    if rng.random()<.5:x=x.flip(-1)
    dy,dx=rng.randrange(7),rng.randrange(7)
    x=F.pad(x,(3,3,3,3),mode="replicate")[:,:,dy:dy+HEIGHT,dx:dx+WIDTH].contiguous()
    mask=rng.randrange(FRAMES-3)
    if rng.random()<.6:x[:,mask:mask+4]=x.mean(1,keepdim=True)
    return x
def tuned_logits(net,x,training):
    with torch.autocast(device_type=DEVICE.type,dtype=torch.float16,enabled=AMP and training):
        f=net.visual(F.pad(x,(0,0,0,0,2,0)))
    return net.head(net.rnn(net.project(f.float()))[0])
# Full checkpoints stay in Kaggle output separately from the report archive.
weights=WORK/("weights_"+rid)
weights.mkdir(exist_ok=True)
def tune(sp,d,arm):
    seed0=TRAIN["seed"]+int(sp[1:])*100+d
    seed(seed0)
    keys=plans[sp]["support"][d]
    check(len(set(keys))==100 and not set(keys).intersection(query_keys),"Enrollment overlap")
    file=weights/f"{sp}_d{d}_{arm}.pt"
    net=copy.deepcopy(base).requires_grad_(True)
    if recover(file):
        rec=load_pt(file)
        check((rec["rid"],rec["support"],rec["arm"])==(rid,keys,arm),"Invalid checkpoint")
        net.load_state_dict(rec["model"],strict=True)
        return net.eval().requires_grad_(False),rec["trace"]
    net.train()
    if arm=="late":
        net.stem.requires_grad_(False)
        for i in range(6):net.body[i].requires_grad_(False)
    if arm!="stats":
        for layer in net.modules():
            if isinstance(layer,nn.BatchNorm2d):layer.eval()
    vis=[p for m in (net.stem,net.body) for p in m.parameters() if p.requires_grad]
    head=[p for m in (net.project,net.rnn,net.head) for p in m.parameters()]
    pars=vis+head
    npar=sum(p.numel() for p in pars)
    check(npar==sum(p.numel() for p in net.parameters() if p.requires_grad),"Parameter groups")
    opt=torch.optim.AdamW([dict(params=vis,lr=TRAIN["visual_lr"]),dict(params=head,lr=TRAIN["temporal_lr"])],
                          weight_decay=TRAIN["weight_decay"])
    total=TRAIN["epochs"]*math.ceil(len(keys)/TRAIN["batch"])
    scheduler=torch.optim.lr_scheduler.LambdaLR(opt,lambda i:.1+.9*.5*(1+math.cos(math.pi*i/total)))
    scaler=torch.amp.GradScaler("cuda",enabled=AMP,init_scale=128.)
    x=normalize(raw_batch(keys));y=labels(keys)
    avg={};count=0;trace=[]
    for epoch in range(1,TRAIN["epochs"]+1):
        begin=time.monotonic()
        seed(seed0*100+epoch)
        rng=random.Random(seed0*100+epoch)
        order=list(range(len(keys)));rng.shuffle(order)
        loss_sum=0.;steps=skips=0
        for ids in batched(order,TRAIN["batch"]):
            opt.zero_grad(set_to_none=True)
            for micro in batched(ids,TRAIN["micro"]):
                out=tuned_logits(net,jitter(x[micro],rng),True)
                loss=ctc(out,y[micro])
                check(torch.isfinite(loss).item(),"Nonfinite CTC")
                scaler.scale(loss*len(micro)/len(ids)).backward()
                loss_sum+=loss.item()*len(micro)
            scaler.unscale_(opt)
            norm=nn.utils.clip_grad_norm_(pars,3.,error_if_nonfinite=not AMP)
            scaler.step(opt);scaler.update()
            if torch.isfinite(norm):
                steps+=1;scheduler.step()
            else:skips+=1
        check(steps>0 and all(p.grad is None for p in base.parameters()),"Invalid gradient update")
        if epoch>TRAIN["epochs"]//2:
            count+=1
            with torch.no_grad():
                for k,t in net.state_dict().items():
                    if k not in avg or not t.is_floating_point():avg[k]=t.detach().clone()
                    else:avg[k].lerp_(t,1./count)
        trace.append(dict(speaker=sp,draw=d,arm=arm,epoch=epoch,loss=loss_sum/len(keys),params=npar,
                          updates=steps,skips=skips,seconds=time.monotonic()-begin))
        if epoch in (1,TRAIN["epochs"]//2,TRAIN["epochs"]):
            status(sp,d,arm,"epoch",epoch,"CTC",round(loss_sum/len(keys),4),"skips",skips)
    net.load_state_dict(avg,strict=True)
    check(all(torch.isfinite(v).all() for v in net.parameters()),"Invalid final weights")
    save_pt(file,dict(rid=rid,support=keys,arm=arm,model=state_cpu(net),trace=trace))
    return net.eval().requires_grad_(False),trace
@torch.no_grad()
def full_decode(x,bank,trained):
    reference=teacher_logits(x,bank)[2]
    outs=[tuned_logits(m,x,False) for m in trained]
    tuned=torch.stack(outs).mean(0)
    fused=.5*(reference+tuned)
    z=torch.stack([reference,*outs,tuned,fused])
    check(torch.isfinite(z).all(),"Nonfinite evaluation")
    preds=grid_beam_batch(z.flatten(0,1))
    return {m:preds[i*len(x):(i+1)*len(x)] for i,m in enumerate(["Replay"]+METHODS[-5:])}
def run_tuning():
    tables=[];traces=[]
    for sp in people:
        for d in range(1,DRAWS+1):
            bank=load_teachers(sp,d)
            trained=[]
            for arm in TRAIN["arms"]:
                net,history_=tune(sp,d,arm)
                trained.append(net);traces.extend(history_)
            rows=[]
            for ks in batched(plans[sp]["query"],VIS_BATCH):
                p=full_decode(normalize(raw_batch(ks)),bank,trained)
                rows.extend(dict(speaker=sp,draw=d,video=k,**{m:q[i] for m,q in p.items()}) for i,k in enumerate(ks))
            table=pd.DataFrame(rows)
            joined=table.merge(prior_predictions,on=["speaker","draw","video"],how="left",validate="one_to_one")
            check(joined.ref.tolist()==[ref(k) for k in joined.video],"Reference mismatch")
            status(sp,d,"replay discrepancies",int(joined.Replay.ne(joined.M17).sum()))
            check(joined.Replay.eq(joined.M17).mean()>=.998,"Inconsistent crops")
            status(sp,d,"correct of",len(joined),{m:int(joined[m].eq(joined.ref).sum()) for m in ["M17","M19"]+METHODS[-5:]})
            save_csv(joined,OUT/f"tuned_{sp}_d{d}.csv");tables.append(joined)
            del bank,trained,net
    return pd.concat(tables,ignore_index=True),pd.DataFrame(traces)
predictions,history=run_tuning()
check(len(predictions)==len(query_keys)*DRAWS and not predictions.duplicated(["video","draw"]).any(),"Missing queries")
save_csv(predictions,OUT/"predictions.csv")
save_csv(history,OUT/"tuning_trace.csv")
'''
c[17]+="""

### Matched fine-tuning controls
The late model updates the last ResNet stage, projection, BiLSTM and classifier. Full tuning updates every parameter. Both freeze the running means and variances. Full BN also updates those statistics. We use AdamW, 12 epochs, a cosine schedule, weight averaging over the final six epochs and matched horizontal flips, spatial shifts and time masks. Each fit starts at the original M1 checkpoint, without using a query to choose an epoch. Tuned ensemble averages the three logits. M20 combines it equally with M17. The earlier ten rows are cached by default."""
for i in (20,21,22,23,24,25,26,27):
    c[i]=c[i].replace("M19","M20").replace("Adapted only","Full tuning")
c[20]=c[20].replace('for m in METHODS if m!="M20"','for m in METHODS if m!="M20"')
c[24]=c[24].split("trace=history")[0]+'''for arm,col in zip(TRAIN["arms"],[teal,blue,amber]):
    trace=history[history.arm==arm].groupby("epoch").loss.mean()
    axes[0].plot(trace.index,trace.values,marker=".",label=arm,color=col)
axes[0].legend(frameon=False)
axes[0].set_title("Enrollment CTC",loc="left")
axes[0].set_xlabel("Epoch")
'''+c[24][c[24].index('for ax,ctrl'):].replace('14,6.5','14,8.2')
c[27]=c[27].replace('The primary subset excludes the earlier pilot.','All clips are validation data. The subset excludes the earlier pilot.').replace('len(people)*DRAWS*(2+REPLICAS)+2','((len(people)*DRAWS*(2+REPLICAS)+2) if REBUILD_PREVIOUS else 0)').replace('Keep M10 weights and the M17 and M18 ZIP files','Keep the separate weights directory and source archives')
c[26]="## 10 / Export results. Full weights are stored separately in Kaggle output."
c[29]='''@torch.no_grad()
def predict_video(video_path,speaker,draw=1):
    check(speaker in people and draw in (1,2),"Choose a fitted speaker")
    frames=read_video(Path(video_path),FIXED_BOX)
    check(abs(len(frames)-FRAMES)<=2 and np.any(frames[1:]!=frames[0]),"Expected three seconds of motion")
    frames=frames[np.linspace(0,len(frames)-1,FRAMES).round().astype(int)]
    models_=[]
    for arm in TRAIN["arms"]:
        ck=load_pt(weights/f"{speaker}_d{draw}_{arm}.pt")
        check(ck["rid"]==rid and ck["support"]==plans[speaker]["support"][draw],"Wrong checkpoint")
        m=copy.deepcopy(base)
        m.load_state_dict(ck["model"])
        models_.append(m.eval())
    scores=full_decode(normalize(torch.from_numpy(frames[None]).to(DEVICE)),load_teachers(speaker,draw),models_)
    return scores["M20"][0]
'''
code=hashlib.sha256("\n".join(c).encode()).hexdigest()[:16]
c[1]=c[1].replace("__CODE_ID__",code)
for i,(cell,t) in enumerate(zip(doc["cells"],c)):
    cell["id"]=f"m20-{i:02d}"
    if cell["cell_type"]=="code":compile(t,cell["id"],"exec")
    cell["source"]=t.splitlines(keepends=True)
(root/"M20_GRID_Kaggle.ipynb").write_text(json.dumps(doc,ensure_ascii=False,indent=1),encoding="utf8")
print(code)
