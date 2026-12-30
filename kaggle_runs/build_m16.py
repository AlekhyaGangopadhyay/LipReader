"""Build a standalone Kaggle notebook using the verified GRID M15B infrastructure."""
from pathlib import Path
import hashlib, json, textwrap, re
ROOT = Path(__file__).resolve().parent.parent
base = json.loads((ROOT/"M15B_GRID_Kaggle.ipynb").read_text(encoding="utf8"))
def s(i):
    return "".join(base["cells"][i]["source"])
cells=[]
def add(text,kind="code"):
    text=textwrap.dedent(text).strip()
    c=dict(cell_type=kind,id=f"m16-{len(cells):02d}",metadata={},source=text.splitlines(keepends=True))
    if kind=="code":
        compile(text,c["id"],"exec")
        c.update(execution_count=None,outputs=[])
    cells.append(c)
def md(t):add(t,"markdown")
md("""
# M16 / Which visual cues help distinguish similar GRID words?

**Silent video · speaker adaptation · 100 labeled examples per draw · fixed six-word grammar**

M16 adapts spatial filters and temporal attention for each enrolled speaker. It gives extra training weight to the closest competing preposition and letter. A matched control uses ordinary CTC. Both start from the same partially adapted checkpoint, receive identical batches and use the same number of updates.

1. On Kaggle attach GRID Corpus Dataset (For training LipNet), the original M10 GRID weights and the completed M15B GRID Study notebook output. The first two supply the videos and base model. The third supplies the verified speaker models for the comparison. No internet or installation is required.
2. Run **pilot** on a GPU. Inspect crops, losses, per-speaker changes, confidence intervals and corrections. The pilot contains 240 unique validation clips across three speakers and two enrollment draws.
3. Use **study** for all 1,499 validation clips and five draws. Keep the ZIP. For **test**, set STUDY_SOURCE to the completed M16 study ZIP and attach the previous M15B GRID Benchmark output in place of the M15B study. Benchmark speakers and their past scores are known, so this is a repeat benchmark.
4. For recovery attach the previous output root as RESUME_ROOT. Model checkpoints are written every epoch. Keep the working directory if interrupted. Reduce MICRO_BATCH to 2 on smaller devices before starting a new run.

**Primary test** compares M16 against Mean logits, the validation-selected M15B four-reader ensemble. M16 adds one new reader at inference. The single-reader and matched fusion controls measure the contribution of each training objective. No query clip is used for calibration, gradient updates or checkpoint selection. All targets are exploratory. Report both gains and regressions.
""")
add(s(1).replace("M15B |","M16 |").replace('study ZIP, folder or protocol.json','completed M16 study ZIP')
    .replace("M15B run","M16 run").replace('CODE_ID="6646f57c54624a54"',r'''CODE_ID="__CODE_ID__"
TEACHER_SOURCE = "auto"   # verified M15B study or benchmark ZIP
MICRO_BATCH=4
BATCH=10
WARM_EPOCHS=6
BRANCH_EPOCHS=4
HP=dict(rank=2,attention=16,lr=.0015,branch_lr=.0006,confusion=.18,
        margin=.35,mix=.50,dropout=.12,shift=2,mask=3,decay=.01,amp=True)'''))
add(s(2)+r'''
check(0<MICRO_BATCH<=BATCH and min(BRANCH_EPOCHS,WARM_EPOCHS)>0,"Invalid training sizes")
AMP=HP["amp"] and DEVICE.type=="cuda"
TEACHER_INFO={
  "val":("m15b-grid-study","m15b_study_958d3fe5b8411f95.zip","7c2fe1f4990d633fc972d7a72f0db130812f3c2c8015cd6dd684d0273b540bfe"),
  "test":("m15b-grid-benchmark","m15b_test_9e76a0fb4e0ab030.zip","49d652f941fee28bc616ca8f759820d89a3838392c83f678276ce2d27509304b")}
def locate_teacher():
    slug_,name,expected=TEACHER_INFO[STAGE]
    if TEACHER_SOURCE=="auto":
        folders=[INPUT/slug_,INPUT/"notebooks"/"alekhya7gangopadhyay"/slug_]
        path=next((folder/name for folder in folders if (folder/name).is_file()),None)
    else:
        path=Path(TEACHER_SOURCE)
        if path.is_dir():path=path/name
    check(path and path.is_file(),f"Attach {slug_} output including {name} or set TEACHER_SOURCE")
    check(hashlib.sha256(path.read_bytes()).hexdigest()==expected,"Unexpected teacher archive")
    with zipfile.ZipFile(path) as z:
        cfg=json.loads(z.read("config.json"))
        check(cfg["code"]=="6646f57c54624a54" and cfg["profile"]==("study" if STAGE=="val" else "test"),
              "Wrong M15B protocol")
    return path,digest(cfg)
teacher_file,teacher_id=locate_teacher()
status("Verified M15B archive",teacher_file,"| mixed precision",AMP)
''')
md("""## 1 / Lock the speaker and video partitions

The split manifest, labels and enrollment ordering are identical to M15B. Only enrollment labels are accessible through the training function. The M15B archive is pinned by SHA-256 and each checkpoint must match the speaker, draw and ordered enrollment list. The old query predictions are accessed only for a final reproduction check.
""")
add(s(4));add(s(5))
p=s(6)
add(p.split("check(SEQ_STEPS")[0]+r'''
check(FIXED_BOX is None and 0<HP["mix"]<1,"Use original GRID crops and a valid fusion weight")
protocol=dict(version="m16-1",code=CODE_ID,manifest=digest(manifest),cache=CACHE_VERSION,seed=SEED,
         shots=100,teacher="M15B 6646f57c54624a54",beam=BEAM_WIDTH,draws=DRAWS,
         warm=WARM_EPOCHS,branch=BRANCH_EPOCHS,batch=BATCH,micro=MICRO_BATCH,params=HP,
         target_exact=GOAL_EXACT,target_wer_strict=GOAL_WER,primary="M16 vs Mean logits")
if STAGE=="test":
    check(STUDY_SOURCE is not None,"Provide the completed M16 study ZIP")
    with zipfile.ZipFile(STUDY_SOURCE) as z:
        frozen=json.loads(z.read("protocol.json"))
        check(frozen["profile"]=="study" and frozen["protocol"]==protocol,"A matching study is required")
        check("predictions.csv" in z.namelist() and z.testzip() is None,"Incomplete study")
settings=dict(**protocol,profile=PROFILE,selection=digest([query_rows,order_rows]),teacher_run=teacher_id)
rid=digest(settings)
OUT=WORK/f"m16_{PROFILE}_{rid}"
'''+p[p.index('OUT.mkdir'):])
md("## 2 / Inspect enrolled lips and verify the baseline decoder")
for i in [8,9,10]:add(s(i))
md("""## 3 / Confusion-aware sequence loss

For the preposition and the letter separately, form complete sentences by replacing that word with each legal option while keeping the other five reference words fixed. Sum CTC alignment probabilities for every option, including uncertain word boundaries. The auxiliary term is the mean softplus of the strongest incorrect log probability minus the correct log probability plus a margin. Only enrollment references enter this calculation. All candidates remain available at inference.

The ordinary CTC branch uses the same architecture and augmentation with the auxiliary coefficient set to zero. During inference both branches use the same beam decoder. We never supply reference positions to the decoder.
""")
add(r'''
def competing_loss(logits,y):
    lp=logits.float().log_softmax(-1)
    values=[]
    for j in (2,3):
        ids=torch.tensor(SLOT_IDS[j],device=y.device)
        k=ids.numel()
        options=y[:,None,:].expand(-1,k,-1).clone()
        options[:,:,j]=ids
        num=len(y)*k
        # PyTorch's CTC accepts a separate alternative as a separate batch entry.
        logp=-F.ctc_loss(lp.repeat_interleave(k,dim=0).transpose(0,1).contiguous(),
                  options.reshape(num,6),torch.full((num,),lp.shape[1],dtype=torch.long),
                  torch.full((num,),6,dtype=torch.long),blank=0,reduction="none").view(len(y),k)
        hit=y[:,j,None].eq(ids)
        check(hit.sum().item()==len(y),"Invalid enrollment word")
        true=logp.masked_fill(~hit,-torch.inf).max(1).values
        rival=logp.masked_fill(hit,-torch.inf).max(1).values
        values.append(F.softplus(rival-true+HP["margin"]))
    return torch.stack(values,1).mean()

def check_competition():
    y=torch.tensor([[g[0] for g in SLOT_IDS]],device=DEVICE)
    z=torch.zeros(1,6,len(VOCAB),device=DEVICE)
    z[0,2,SLOT_IDS[2][1]]=1.
    z[0,3,SLOT_IDS[3][1]]=2.
    z.requires_grad_()
    loss=competing_loss(z,y)
    # With exactly six frames each word is forced to occupy its corresponding frame.
    expected=F.softplus(z.new_tensor([1.,2.])+HP["margin"]).mean()
    torch.testing.assert_close(loss,expected,atol=1.e-5,rtol=1.e-5)
    grad=torch.autograd.grad(loss,z)[0]
    for j in (2,3):
        check(grad[0,j,SLOT_IDS[j][0]]<0 and grad[0,j,SLOT_IDS[j][1]]>0,"Bad margin gradient")
    check(grad[:,[0,1,4,5]].abs().max()<.0001,"Loss changed unrelated forced positions")
check_competition()
status("Competitive CTC values and gradients verified")
''')
md("""## 4 / Adapt the visual filters and temporal context

A rank-two update changes the first spatial convolution of each ResNet residual block. The update is folded into the convolution weight for each forward pass. A small self-attention layer mixes neighboring frames in a nine-frame window after the BiLSTM. Both residual updates start at zero. The visual backbone, recurrent weights, word classifier and batch normalization statistics are frozen.

Each speaker receives an independent copy. The two branches share a warm start trained with ordinary CTC. Only the Low-rank and temporal attention modules are saved. The control ensemble and M16 mix the matching new reader with Mean logits in equal proportions. The four pretrained readers are identical across these comparisons.
""")
p=s(14)
add(p.split("feature_keys=")[0]+p[p.index("class FrozenReader"):]+r'''

class SpatialUpdate(nn.Module):
    def __init__(self,conv):
        super().__init__()
        self.conv=conv
        r=HP["rank"]
        self.down=nn.Parameter(torch.empty(r,conv.weight[0].numel()))
        self.up=nn.Parameter(torch.zeros(conv.out_channels,r))
        nn.init.kaiming_uniform_(self.down,a=math.sqrt(5))
    def forward(self,x):
        c=self.conv
        delta=(self.up@self.down).view_as(c.weight)
        return F.conv2d(x,c.weight+delta,c.bias,c.stride,c.padding,c.dilation,c.groups)

class LocalAttention(nn.Module):
    def __init__(self):
        super().__init__()
        h=HP["attention"]
        self.qkv=nn.Linear(256,3*h,bias=False)
        self.out=nn.Linear(h,256,bias=False)
        nn.init.zeros_(self.out.weight)
        pos=torch.arange(FRAMES)
        self.register_buffer("allowed",(pos[:,None]-pos).abs()<=4,persistent=False)
    def forward(self,h):
        q,k,v=self.qkv(F.layer_norm(h,(256,))).chunk(3,dim=-1)
        score=(q@k.transpose(1,2))/math.sqrt(q.shape[-1])
        attention=score.masked_fill(~self.allowed,-torch.inf).softmax(-1)
        return h+self.out(attention@v)

class Adapted(nn.Module):
    def __init__(self):
        super().__init__()
        self.core=copy.deepcopy(base).requires_grad_(False).eval()
        for stage in self.core.body[3:7]:
            for block in stage:
                block.conv1=SpatialUpdate(block.conv1)
        self.attn=LocalAttention()
        self.core.project[-1].p=HP["dropout"]
        self.core.rnn.dropout=HP["dropout"]
    def train(self,mode=True):
        super().train(mode)
        self.core.body.eval()
        return self
    def forward(self,x):
        with torch.autocast(device_type=DEVICE.type,dtype=torch.float16,enabled=AMP and self.training):
            f=self.core.visual(F.pad(x,(0,0,0,0,2,0)))
        z=self.core.project(f.float())
        h=self.core.rnn(z)[0]
        return self.core.head(self.attn(h))
    def small_state(self):
        return {k:v.detach().cpu().clone() for k,v in self.named_parameters() if v.requires_grad}
    def restore(self,state):
        check(state.keys()==self.small_state().keys(),"Incompatible adapter keys")
        with torch.no_grad():
            for k,v in self.named_parameters():
                if v.requires_grad:v.copy_(state[k])
        return self

def architecture_check():
    model=Adapted().to(DEVICE).eval()
    check(sum(isinstance(m,SpatialUpdate) for m in model.modules())==8,"Expected eight residual blocks")
    x=normalize(torch.from_numpy(preview_images[preview[0]][None]).to(DEVICE))
    with torch.no_grad():
        torch.testing.assert_close(model(x),base(x),atol=.0005,rtol=.0005)
    model.train()
    check(all(not m.training for m in model.modules() if isinstance(m,nn.BatchNorm2d)),"Unfrozen BN")
    n=sum(p.numel() for p in model.parameters() if p.requires_grad)
    check(n<100000,"Adaptation parameter budget exceeded")
    status("M16 trainable parameters",n,"| identity test passed")
    return n
TRAINABLE=architecture_check()
''')
md("""## 5 / Train the matched branches

The warm start, CTC continuation and targeted continuation run sequentially. Each continuation starts with a fresh optimizer. A shared deterministic schedule controls minibatches, crop translations, time masks and dropout. All epochs run for the scheduled duration. Each branch keeps the last epoch. The test profile refits only on enrollment data using the fixed study settings.
""")
p=s(16)
add(p[:p.index("def fit_arm")]+p[p.index("class Sequence"):p.index("def check_sequence")]+r'''
REFERENCE={"base":"Beam50","risk":"Risk","sequence":"Sequence","robust":"Robust"}
NAMES={"warm":"Warm start","control":"Attention CTC","focus":"Attention contrast"}
METHODS=["Beam50","Robust","Mean logits","Attention CTC","Attention contrast","CTC fusion","M16"]
def load_teachers(who,d):
    models_={}
    with zipfile.ZipFile(teacher_file) as z:
        for arm in REFERENCE:
            item=load_pt(io.BytesIO(z.read(f"{who}_d{d}_{arm}.pt")))
            check((item["speaker"],item["draw"],item["arm"],item["model_id"],item["run"],item["support"])==
                  (who,d,arm,weight_id,teacher_id,plans[who]["support"][d]),"M15B enrollment mismatch")
            if arm in ARMS:models_[arm]=adapter_from(item["adapters"][50])
            else:
                model=Sequence()
                model.load_state_dict(item["sequence"],strict=True)
                models_[arm]=model.to(DEVICE).eval().requires_grad_(False)
    return models_
@torch.no_grad()
def teacher_logits(x,models_):
    feats=readers["original"].visual(x)
    raw={a:(nets["original"](feats,m) if a in ARMS else m(feats)) for a,m in models_.items()}
    return raw["base"],raw["robust"],torch.stack(list(raw.values())).mean(0)

crop_name="m16_crops_"+digest([weight_id,CACHE_VERSION,FIXED_BOX,evaluation])
X=array_cache(crop_name,evaluation,(len(evaluation),FRAMES,HEIGHT,WIDTH),np.uint8,read_many)
indices={k:i for i,k in enumerate(evaluation)}
def fetch(ks):
    return normalize(torch.from_numpy(X[[indices[k] for k in ks]]).to(DEVICE))

def augment(x,rng):
    p=HP["shift"]
    dy,dx=[rng.randint(-p,p) for _ in range(2)]
    t=rng.randrange(FRAMES-HP["mask"]+1)
    x=F.pad(x,(p,p,p,p),mode="replicate")[:,:,p+dy:p+dy+HEIGHT,p+dx:p+dx+WIDTH].contiguous()
    if rng.random()<.5:
        x[:,t:t+HP["mask"]]=x.mean(1,keepdim=True)
    return x

def fit(who,d,arm,ks,initial):
    check(ks==plans[who]["support"][d],"Incorrect training clips")
    key=SEED+int(who[1:])*1000+10*d
    seed(key)
    path=OUT/f"{who}_d{d}_{arm}.pt"
    checkpoint=OUT/f"resume_{who}_d{d}_{arm}.pt"
    total=WARM_EPOCHS if arm=="warm" else BRANCH_EPOCHS
    model=Adapted().to(DEVICE)
    if initial is not None:model.restore(initial)
    model.train()
    params=[v for v in model.parameters() if v.requires_grad]
    lr=HP["lr"] if arm=="warm" else HP["branch_lr"]
    optimizer=torch.optim.AdamW(params,lr=lr,weight_decay=HP["decay"])
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,total,eta_min=lr*.20)
    scaler=torch.amp.GradScaler("cuda",enabled=AMP,init_scale=256.)
    hist=[];elapsed=0.
    if recover(checkpoint):
        ck=load_pt(checkpoint)
        check((ck["run"],ck["speaker"],ck["draw"],ck["arm"],ck["support"])==(rid,who,d,arm,ks),"Wrong partial run")
        model.restore(ck["state"])
        optimizer.load_state_dict(ck["opt"])
        schedule.load_state_dict(ck["schedule"])
        if AMP and ck["scale"]:scaler.load_state_dict(ck["scale"])
        hist=ck["history"];elapsed=ck["seconds"]
    x=fetch(ks);y=labels(ks)
    for epoch in range(len(hist)+1,total+1):
        start=time.monotonic()
        epoch_seed=key*100+epoch+(0 if arm=="warm" else 50)
        seed(epoch_seed)
        rng=random.Random(epoch_seed)
        order=list(range(len(ks)));rng.shuffle(order)
        metrics=np.zeros(3);updates=skips=0
        for batch in batched(order,BATCH):
            optimizer.zero_grad(set_to_none=True)
            for subset in batched(batch,MICRO_BATCH):
                z=model(augment(x[subset],rng))
                main=ctc(z,y[subset])
                aux=competing_loss(z,y[subset]) if arm=="focus" else z.new_zeros(())
                loss=main+HP["confusion"]*aux
                check(torch.isfinite(loss).item(),"Invalid total loss")
                scaler.scale(loss*len(subset)/len(batch)).backward()
                metrics+=np.array([loss.item(),main.item(),aux.item()])*len(subset)
            scaler.unscale_(optimizer)
            norm=nn.utils.clip_grad_norm_(params,2.,error_if_nonfinite=not AMP)
            if torch.isfinite(norm):updates+=1
            else:skips+=1
            scaler.step(optimizer);scaler.update()
        check(updates and all(v.grad is None for v in base.parameters()),"No successful update or changed M1")
        check(all(torch.isfinite(p).all() for p in params),"Nonfinite adapter")
        check(all(p.grad is None for p in model.parameters() if not p.requires_grad),"Backbone received gradients")
        schedule.step()
        sync();elapsed+=time.monotonic()-start
        loss,main,aux=(metrics/len(ks)).tolist()
        hist.append(dict(speaker=who,draw=d,arm=arm,step=epoch,loss=loss,ctc=main,contrast=aux,
                         updates=updates,skips=skips,seed=epoch_seed))
        item=dict(run=rid,speaker=who,draw=d,arm=arm,support=ks,state=model.small_state(),
                  seconds=elapsed,history=hist)
        save_pt(checkpoint,dict(**item,opt=optimizer.state_dict(),schedule=schedule.state_dict(),scale=scaler.state_dict()))
        status(who,d,arm,epoch,"/",total,"CTC",round(main,4),"contrast",round(aux,4),"skips",skips)
    save_pt(path,dict(run=rid,speaker=who,draw=d,arm=arm,support=ks,state=model.small_state(),seconds=elapsed,history=hist))

def trial(who,d):
    check(who in people and d in plans[who]["support"],"Unknown speaker or draw")
    ks=plans[who]["support"][d]
    items={}
    for arm in NAMES:
        path=OUT/f"{who}_d{d}_{arm}.pt"
        if not recover(path):
            fit(who,d,arm,ks,None if arm=="warm" else items["warm"]["state"])
        item=load_pt(path)
        check((item["run"],item["speaker"],item["draw"],item["arm"],item["support"])==
              (rid,who,d,arm,ks),"Invalid checkpoint")
        items[arm]=item
    check([v["seed"] for v in items["control"]["history"]]==[v["seed"] for v in items["focus"]["history"]],
          "Unmatched enrollment schedules")
    return items

def trial_models(items):
    first=items["warm"]
    teachers=load_teachers(first["speaker"],first["draw"])
    readers_={a:Adapted().to(DEVICE).restore(items[a]["state"]).eval().requires_grad_(False)
              for a in ("control","focus")}
    return teachers,readers_
@torch.no_grad()
def predict(features,models_for_trial):
    teachers,readers_=models_for_trial
    blocks=[]
    for first in range(0,len(features),VIS_BATCH):
        x=features[first:first+VIS_BATCH]
        baseline,robust,mean_=teacher_logits(x,teachers)
        c,f=readers_["control"](x),readers_["focus"](x)
        blocks.append(torch.stack((baseline,robust,mean_,c,f,
                  torch.lerp(mean_,c,HP["mix"]),torch.lerp(mean_,f,HP["mix"]))))
    all_logits=torch.cat(blocks,dim=1)
    check(torch.isfinite(all_logits).all(),"Nonfinite decoder inputs")
    seq=grid_beam_batch(all_logits.flatten(0,1))
    n=len(features)
    return {name:seq[j*n:(j+1)*n] for j,name in enumerate(METHODS)}
# Validate the first M15B checkpoint before spending time on new training.
del_check=load_teachers(people[0],1)
del del_check
status("Checked enrollment order and teacher parameters")
''')
md("## 6 / Run paired evaluation and independently reproduce M15B controls")
p=s(18)
add(p.replace('items["base"]','items["warm"]').replace('METHODS[1:]','METHODS')
    .replace('(len(ARMS)*max(SAVE_STEPS)+2*SEQ_STEPS)','(WARM_EPOCHS+2*BRANCH_EPOCHS)')+r'''
def verify_replay():
    with zipfile.ZipFile(teacher_file) as z:
        past=pd.read_csv(io.BytesIO(z.read("predictions.csv")),keep_default_na=False)
    keys=["speaker","draw","video"]
    verify=predictions.merge(past,on=keys,how="left",suffixes=("","_prev"),validate="one_to_one")
    check(verify.ref.eq(verify.ref_prev).all(),"Incorrect M15B reference pairing")
    rows=[]
    for name in ("Beam50","Robust","Mean logits"):
        count=int(verify[name].ne(verify[name+"_prev"]).sum())
        rows.append(dict(method=name,changed=count,n=len(verify)))
        status(name,"M15B replay differences",count,"/",len(verify))
    save_csv(pd.DataFrame(rows),OUT/"replay.csv")
    check(max(row["changed"]/len(verify) for row in rows)<=.02,
          "Over 2% of reference predictions changed. Check preprocessing and source versions.")
verify_replay()
''')
md("""## 7 / Inspect matched corrections and trade-offs

The primary comparison uses the strongest M15B validation control. Also compare M16 with CTC fusion to separate the effect of the targeted loss from the extra network. Rates are speaker means across repeated enrollment draws. The paired counts pool all draws. CER includes spaces.
""")
control='[m for m in METHODS if m!="M16" and m!="Mean logits"]+["Mean logits"]'
p=s(20).replace("M15B","M16").replace('["Risk","Pair","Sequence","Robust","Mean logits","Beam50"]',control).replace('audit["Beam50"]','audit["Mean logits"]').replace('vs Beam50','vs Mean logits').replace('["Beam50","Risk","Sequence","Robust","M16"]','["Beam50","Mean logits","Attention contrast","CTC fusion","M16"]')
add(p+r'''
def transitions():
    records=[]
    for ctrl in ("Mean logits","CTC fusion"):
        before=tokens(predictions[ctrl])
        after=tokens(predictions["M16"])
        for j,slot in enumerate(slots):
            a=before[:,j]==truth[:,j]
            b=after[:,j]==truth[:,j]
            records.append(dict(control=ctrl,slot=slot,fixed=int((~a&b).sum()),broken=int((a&~b).sum()),
                                net=int(b.sum()-a.sum())))
    return pd.DataFrame(records)
changes=transitions()
display(changes)
save_csv(changes,OUT/"slot_transitions.csv")
''')
md(s(21).replace("M15B","M16").replace("## 9","## 8"))
p=s(22).replace("M15B","M16").replace('baseline="Beam50"','baseline="Mean logits"').replace('vs Beam50','vs Mean logits').replace('["Sequence","Robust","Risk","Pair","Mean logits","Beam50"]','METHODS[:-1]')
add(p)
md("## 9 / Training curves, sentence accuracy and errors")
p=s(24)
add(p[:p.index("fig,axes")]+r'''
fig,axes=plt.subplots(1,3,figsize=(15,4.2),layout="constrained")
for arm,color in zip(NAMES,[gray,blue,teal]):
    data=history[history.arm==arm].groupby("step").ctc.mean()
    axes[0].plot(data.index+(0 if arm=="warm" else WARM_EPOCHS),data.values,color=color,label=NAMES[arm],marker=".")
axes[0].set_title("Enrollment CTC by epoch",loc="left")
axes[0].legend(frameon=False,fontsize=8)
for ax,ctrl in zip(axes[1:],["Mean logits","CTC fusion"]):
    data=changes[changes.control==ctrl]
    ax.barh(slots,data.fixed,color=teal,label="Fixed")
    ax.barh(slots,-data.broken,color=amber,label="Broken")
    ax.axvline(0,color=gray,linewidth=1)
    ax.set_title("M16 changes vs "+ctrl,loc="left")
    ax.legend(frameon=False,fontsize=8)
finish_plot(fig,"02_training")
'''+p[p.index("chart=macro"):].replace("M15B","M16").replace("Beam50","Mean logits").replace('"Sequence"','"CTC fusion"'))
add(s(25).replace("M15B","M16").replace("Beam50","Mean logits").replace("Risk","CTC fusion"))
md("## 10 / Export results and the compact adapter files")
add(s(27).replace("M15B","M16").replace("primary control is Beam50.","primary control is Mean logits.")
    .replace("CER includes spaces.","Keep M10 weights and the source M15B ZIP for inference. CER includes spaces."))
md("""## 11 / Predict a separate three-second GRID clip

Supply a speaker and enrollment draw from this run. No transcript is provided to the decoder. This helper assumes a frontal GRID-style clip and a speaker enrolled with the same protocol.
""")
add(s(29).replace('    features=torch.stack([reader.visual(x) for reader in readers.values()],1)','    features=x'))
code_hash=hashlib.sha256('\n\n'.join(''.join(c["source"]) for c in cells if c["cell_type"]=="code").encode()).hexdigest()[:16]
cells[1]['source']=[l.replace("__CODE_ID__",code_hash) for l in cells[1]['source']]
base["cells"]=cells
(ROOT/"M16_GRID_Kaggle.ipynb").write_text(json.dumps(base,ensure_ascii=False,indent=1),encoding='utf8')
print(code_hash,[(j,''.join(c['source'])[:14]) for j,c in enumerate(cells)])
