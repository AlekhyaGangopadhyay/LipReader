"""Extend M19 in one notebook with a second specialist and a multi-seed sequence ensemble."""
def extend(c,root):
    import json
    c[0]+="""
### Additional comparisons in the same run
- A bidirectional GRU learns from frozen M1 frame features over the same local windows. It has separate weights from the motion CNN. The two models use the same source and adaptation budgets.
- Two independent BiLSTM fits use masking, checkpoint averaging and different seeds on the 100 enrollment clips. The sequence ensemble averages them with M17. Its combined version uses both specialists.
- M19 is the primary fusion of the motion CNN, M17 and the M18 letter. All additional variants are secondary. Report all results to avoid inflating the primary estimate by choosing the largest value.
"""
    c[1]+='''SEQ_STEPS,SEQ_BATCH,SEQ_LR=100,25,.00065
REPLICAS=2
'''
    c[6]=c[6].replace('spec=SPEC,source=', 'sequence=[SEQ_STEPS,SEQ_BATCH,SEQ_LR,REPLICAS],spec=SPEC,source=')
    c[15]+="""

The GRU uses a learned temporal attention pool over 21 consecutive visual embeddings, with channel dropout. Its source data and enrollment batches correspond to the CNN clips. The whole-sentence ensemble trains two additional BiLSTMs using the same 100 enrollment clips. Each model averages its weights over the last 50 optimization steps."""
    model_code='''
class FeatureGRU(nn.Module):
    def __init__(self):
        super().__init__()
        self.project=nn.Sequential(nn.LayerNorm(512),nn.Linear(512,96),nn.GELU(),nn.Dropout(.25))
        self.rnn=nn.GRU(96,64,batch_first=True,bidirectional=True)
        self.score=nn.Linear(128,1)
        self.head=nn.Sequential(nn.LayerNorm(128),nn.Dropout(.30),nn.Linear(128,2))
    def forward(self,x):
        h=self.rnn(self.project(x))[0]
        a=self.score(h).softmax(dim=1)
        return self.head((a*h).sum(1))

@torch.no_grad()
def local_features(x):
    return torch.cat([readers["original"].visual(normalize(t))[:,2:].contiguous()
                      for t in x.split(VIS_BATCH)])
'''
    s=c[16].replace('def train_model(',model_code+'\ndef train_model(')
    s=s.replace('net=MotionNet().to(DEVICE)','net=(FeatureGRU() if tag.startswith("gru") else MotionNet()).to(DEVICE)')
    s=s.replace('enabled=AMP,init_scale','enabled=AMP and not tag.startswith("gru"),init_scale').replace('enabled=AMP):','enabled=AMP and not tag.startswith("gru")):')
    s=s.replace('source_model,source_history=train_model("source",*source_data)','''source_model,source_history=train_model("source",*source_data)
gru_data=(local_features(source_data[0]),source_data[1])
gru_source,gru_history=train_model("gru_source",*gru_data)
source_history+=gru_history''')
    s=s.replace('    return train_model(f"{who}_d{d}",x,y,source_model,source_data)','''    cnn,h1=train_model(f"{who}_d{d}",x,y,source_model,source_data)
    gru,h2=train_model(f"gru_{who}_d{d}",local_features(x),y,gru_source,gru_data)
    return (cnn,gru),h1+h2''')
    s=s.replace('"Adapted only","M19"]','"Adapted only","GRU only","Two specialists","Sequence ensemble","Combined","M19"]')
    old="".join(json.loads((root/"M17_GRID_Kaggle.ipynb").read_text(encoding="utf8"))["cells"][16]["source"])
    fit=old[old.index('def fit_sequence'):old.index('NAMES=')].replace('features,mode','features,replica').replace('designs[who][mode][d]','plans[who]["support"][d]').replace('n=SEED+100*int(who[1:])+d','n=SEED+100*int(who[1:])+d+10000*(replica+1)').replace('x=features[:,0].contiguous()','x=features').replace('status(who,d,arm,','status(who,d,arm,replica,')
    c[16]=s+'\n'+fit+'''
def train_sequences(who,d):
    ks=plans[who]["support"][d]
    models_=[];log=[];features=None
    for rep in range(REPLICAS):
        file=OUT/f"seq_{who}_d{d}_{rep}.pt"
        if not recover(file):
            if features is None:
                with torch.no_grad():
                    features=torch.cat([readers["original"].visual(normalize(raw_batch(sub))) for sub in batched(ks,VIS_BATCH)])
            item=fit_sequence(who,d,"robust",ks,features,rep)
            save_pt(file,dict(**item,replica=rep))
        item=load_pt(file)
        check((item["run"],item["speaker"],item["draw"],item["support"],item["replica"])==(rid,who,d,ks,rep),"Bad replica")
        model=Sequence().to(DEVICE)
        model.load_state_dict(item["sequence"])
        models_.append(model.eval().requires_grad_(False))
        log.extend(dict(**row,replica=rep) for row in item["history"])
    return models_,log
'''
    c[17]+="""

The GRU-only and CNN-only variants each change only the binary preposition decision. Two specialists averages their log odds. Sequence ensemble averages the new BiLSTM logits and M17 in equal proportions. Combined uses the ensemble for the whole sentence and the averaged specialists for the binary decision."""
    p=c[18].replace('def decode_batch(raw,models_,personal):','def decode_batch(raw,models_,personal,replicas):')
    p=p.replace('    beams=grid_beam_batch(torch.cat((z,letter)))','''    feats=readers["original"].visual(x)
    ensemble=.5*z+.5*torch.stack([m(feats) for m in replicas]).mean(0)
    beams=grid_beam_batch(torch.cat((z,letter,ensemble)))''')
    p=p.replace('    scores_=torch.stack([margin,odds(source_model),odds(personal)],dim=1)','''    gru=personal[1](local_features(windows))
    e_margin=evidence(ensemble,beams[2*n:])
    scores_=torch.stack([margin,odds(source_model),odds(personal[0]),gru[:,1]-gru[:,0],e_margin],dim=1)''')
    p=p[:p.index('    return [dict(peak=')]+'''    result=[]
    for i,(pos,(m,s,a,g,e)) in enumerate(zip(peak.tolist(),scores_.tolist())):
        first,second,seq=beams[i],beams[i+n],beams[i+2*n]
        item=dict(peak=pos,ctc_odds=m,source_odds=s,adapted_odds=a,gru_odds=g,ensemble_odds=e,
                  **combine(first,second,m,s,a))
        item["GRU only"]=combine(first,second,m,s,g)["Adapted only"]
        item["Two specialists"]=combine(first,second,m,s,(g+a)/2)["Adapted only"]
        item["Sequence ensemble"]=seq
        item["Combined"]=combine(seq,second,e,s,(g+a)/2)["Adapted only"]
        result.append(item)
    return result

'''+p[p.index("def evaluate():"):]
    p=p.replace("history=list(source_history);tables=[]","history=list(source_history);tables=[];seqlog=[]").replace("            history.extend(hist)","            history.extend(hist)\n            replicas,log=train_sequences(who,d)\n            seqlog.extend(log)").replace("decode_batch(raw_batch(ks),models_,personal)", "decode_batch(raw_batch(ks),models_,personal,replicas)").replace("    return pd.concat(tables","    save_csv(pd.DataFrame(seqlog),OUT/'sequence_training.csv')\n    return pd.concat(tables")
    c[18]=p
    c[24]=c[24].replace('axes[0].set_title("Source training cross-entropy",loc="left")','''trace2=history[history.arm=="gru_source"]
axes[0].lines[0].set_label("3D CNN")
axes[0].plot(trace2.epoch,trace2.loss,marker=".",color=teal,label="GRU")
axes[0].legend(frameon=False)
axes[0].set_title("Source training cross-entropy",loc="left")''').replace('13,5.3','14,6.5')
    c[27]=c[27].replace('len(people)*DRAWS+1','len(people)*DRAWS*(2+REPLICAS)+2')
    c[29]=c[29].split("    personal=MotionNet")[0]+'''    personal=[]
    for prefix,net in [("",MotionNet()),("gru_",FeatureGRU())]:
        ck=load_pt(OUT/f"{prefix}{speaker}_d{draw}.pt")
        check(ck["run"]==rid,"Wrong run")
        net.load_state_dict(ck["weights"])
        personal.append(net.to(DEVICE).eval())
    replicas,_=train_sequences(speaker,draw)
    return decode_batch(torch.from_numpy(frames[None]).to(DEVICE),load_readers(speaker,draw),personal,replicas)[0]
# print(predict_video("/kaggle/input/my-clips/clip.mpg","s14")["M19"])'''
