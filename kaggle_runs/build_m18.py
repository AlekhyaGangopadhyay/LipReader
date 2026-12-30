"""Create M18 from the tested visual adaptation template and M17 enrollment algorithm."""
from pathlib import Path
import hashlib, json, re
ROOT=Path(__file__).resolve().parent.parent
nb=json.loads((ROOT/"M16_GRID_Kaggle.ipynb").read_text(encoding="utf8"))
m17=json.loads((ROOT/"M17_GRID_Kaggle.ipynb").read_text(encoding="utf8"))
src=["".join(c["source"]) for c in nb["cells"]]
for i in range(len(src)):
    if i==5:continue
    src[i]=src[i].replace("M16","M18").replace("m16","m18").replace("M15B","M17").replace("Mean logits","M17")
src[0]="""# M18 / Distinguishing visually similar GRID words

**Silent video · 100 enrollment clips per speaker per draw · six-word GRID commands**

Can adapting the visual encoder improve M17? The primary result compares M18 with M17 on the same queries, enrollment prompts and draws. M18 averages M17 logits with a new reader trained on the same labels. The new reader uses the M17 Robust temporal weights, rank-two visual updates and nine-frame local attention. The targeted loss contrasts legal alternatives for prepositions and letters.

1. Attach GRID Corpus Dataset (For training LipNet), the original M10 GRID weights and the completed **M17 GRID Kaggle** study output. No package installation or external download is needed.
2. Run **pilot** on GPU. It uses 80 clips from each of three validation speakers, twice each. Inspect the seven plots, reference replay, training traces and paired changes. Keep every outcome. A pilot estimates feasibility only.
3. Use **study** for all 1,499 validation clips with five draws. For **test** supply the completed M18 study ZIP in STUDY_SOURCE and replace the M17 study with M17 GRID Benchmark. Those four speakers were evaluated previously.
4. To resume, attach the interrupted output root as RESUME_ROOT. Keep the protocol and batch sizes unchanged.

Compare M18 against CTC fusion to isolate the loss. Compare Attention CTC with Robust to measure the combined effect of the visual updates, attention and extra training. Reranked is a secondary decoding analysis. The new branch adds inference cost. Each draw trains independently, and the decoder receives no query transcripts."""
src[1]=re.sub('CODE_ID="[a-f0-9]+"','CODE_ID="__CODE_ID__"',src[1]).replace('GRID | offline','GRID | local inputs')
src[2]=src[2][:src[2].index("TEACHER_INFO=")]+'''TEACHER_INFO={
  "val":("m17-grid-kaggle","m17_study_511a162f63bde634.zip","54141ee46a42d9fd799af31d3f64328df7276513f1aadb2c79577a0b550aa00c"),
  "test":("m17-grid-benchmark","m17_test_2aa83f749dcc4a6a.zip","d90d3139565cc33d5979c8b532a6346743457253914c6fc947f86dfaa945241c")}
'''+src[2][src[2].index("def locate_teacher"):].replace("6646f57c54624a54","f4959fee4ef7a97f")
src[3]="""## 1 / Lock the speaker and video partitions

Rebuild the original M17 coverage schedule from the five eligible enrollment lists per speaker. Prompt identities are used to plan coverage, and each fit uses 100 labeled recordings. No clips are pooled across draws. Verify the exact ordered lists against the archived M17 models. Query labels are reserved for evaluation."""
src[6]="".join(m17["cells"][6]["source"]).split("def label(v):")[0]+src[6].replace(
'''    for d,p in enumerate(meta["plans"][:DRAWS],1):
        vs=order_balance(p["balanced"],s,d)''','''    original=[p["balanced"] for p in meta["plans"][:5]]
    coverage=make_design(original,s,"cover",SEED)
    for d,p in enumerate(coverage[:DRAWS],1):
        vs=order_balance(p,s,d)''').replace("6646f57c54624a54","f4959fee4ef7a97f").replace('shots=100,teacher=', 'shots=100,design="cover",init="robust",teacher=')
src[13]=src[13].replace("Each speaker receives an independent copy.","Each draw starts with its own frozen M17 Robust projection, recurrent layers and classifier.").replace("Only the Low-rank","Only the low-rank")
src[14]=src[14].replace('class Adapted(nn.Module):\n    def __init__(self):','class Adapted(nn.Module):\n    def __init__(self,robust=None):').replace(
'        for stage in self.core.body[3:7]:','''        if robust is not None:
            for name in ("project","rnn","head"):
                getattr(self.core,name).load_state_dict(getattr(robust,name).state_dict(),strict=True)
        for stage in self.core.body[3:7]:''')
src[15]+="""

The secondary Reranked decoder checks cases where M17 and the targeted reader disagree on either middle word. Holding the other four M18 predictions fixed, it scores all 100 legal preposition and letter pairs using full CTC alignment probabilities from the fusion. It keeps the highest scoring sentence. The primary M18 result always uses the original width-eight beam."""
decoder='''
@torch.no_grad()
def rerank(z,beam,teacher,reader):
    out=list(beam)
    disputed=[i for i,(a,b) in enumerate(zip(teacher,reader)) if a.split()[2:4]!=b.split()[2:4]]
    if not disputed:return out
    pairs=torch.cartesian_prod(torch.tensor(SLOT_IDS[2]),torch.tensor(SLOT_IDS[3])).to(z.device)
    k=len(pairs)
    for sub in batched(disputed,4):
        n=len(sub)
        y=torch.tensor([[WORD_ID[w] for w in beam[i].split()] for i in sub],device=z.device)
        seq=y[:,None,:].expand(-1,k,-1).clone()
        seq[:,:,2:4]=pairs
        lp=z[sub].float().log_softmax(-1).repeat_interleave(k,0).transpose(0,1).contiguous()
        score=-F.ctc_loss(lp,seq.reshape(n*k,6),torch.full((n*k,),z.shape[1],dtype=torch.long),
                          torch.full((n*k,),6,dtype=torch.long),reduction="none").view(n,k)
        check(torch.isfinite(score).all(),"Invalid rescoring probabilities")
        top=seq[torch.arange(n,device=z.device),score.argmax(1)].tolist()
        for i,ids in zip(sub,top):out[i]=" ".join(VOCAB[v] for v in ids)
    return out
def test_rescore():
    text="bin blue at a two now"
    other="bin blue in n two now"
    z=torch.zeros(1,6,len(VOCAB),device=DEVICE)
    for i,w in enumerate(text.split()):z[0,i,WORD_ID[w]]=6
    check(rerank(z,[other],[text],[other])==[text],"Reranking failed")
    check(rerank(z,[other],[other],[other])==[other],"Agreement changed")
test_rescore()
'''
p=src[16].replace('z.read(f"{who}_d{d}_{arm}.pt")','z.read(f"{who}_d{d}_cover_{arm}.pt")')
p=p.replace('model=Adapted().to(DEVICE)','model=Adapted(load_teachers(who,d)["robust"]).to(DEVICE)').replace('a:Adapted().to(DEVICE)','a:Adapted(teachers["robust"]).to(DEVICE)')
p=p.replace('METHODS=["Beam50"','BEAM_METHODS=["Beam50"').replace('def load_teachers(who,d):','METHODS=BEAM_METHODS[:-1]+["Reranked","M18"]\ndef load_teachers(who,d):')
p=p.replace('@torch.no_grad()\ndef predict(features,models_for_trial):',decoder+'\n@torch.no_grad()\ndef predict(features,models_for_trial):')
p=p.replace('    return {name:seq[j*n:(j+1)*n] for j,name in enumerate(METHODS)}','''    result={name:seq[j*n:(j+1)*n] for j,name in enumerate(BEAM_METHODS)}
    result["Reranked"]=rerank(all_logits[-1],result["M18"],result["M17"],result["Attention contrast"])
    return result''')
p=p[:p.index('# Validate the first')]+'''@torch.no_grad()
def verify_teachers():
    for who in people:
        for d in range(1,DRAWS+1):
            readers_=load_teachers(who,d)
            if d==1:
                x=fetch(plans[who]["support"][d][:1])
                robust=readers_["robust"]
                zero=Adapted(robust).to(DEVICE).eval()
                torch.testing.assert_close(zero(x),robust(readers["original"].visual(x)),atol=.0005,rtol=.0005)
    status("All M17 enrollment lists and zero-update identities verified")
verify_teachers()'''
src[16]=p
src[17]="## 6 / Run paired evaluation and check the M17 control"
src[18]=src[18].replace('for name in ("Beam50","Robust","M17"):','for name in ("M17",):').replace('<=.02','<=.002').replace('Over 2%','Over 0.2%')
src[19]=src[19].replace("the strongest M17 validation control","M17 with its original enrollment schedule")
src[27]=src[27].replace('this ZIP or its extracted folder','this ZIP').replace('All arms use identical enrollment clips.', 'All arms use identical M17 coverage clips. Reranked is a secondary analysis.')
code_id=hashlib.sha256("\n\n".join(t for c,t in zip(nb["cells"],src) if c["cell_type"]=="code").encode()).hexdigest()[:16]
src[1]=src[1].replace("__CODE_ID__",code_id)
for i,(cell,t) in enumerate(zip(nb["cells"],src)):
    cell["id"]=f"m18-{i:02d}"
    if cell["cell_type"]=="code":
        compile(t,cell["id"],"exec")
        cell.update(outputs=[],execution_count=None)
    cell["source"]=t.splitlines(keepends=True)
target=ROOT/"M18_GRID_Kaggle.ipynb"
target.write_text(json.dumps(nb,ensure_ascii=False,indent=1),encoding="utf8")
print(target,code_id)
