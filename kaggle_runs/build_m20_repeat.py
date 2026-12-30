"""Add a repeat benchmark option to the same notebook. Keep validated training, logits and decoding intact."""
from pathlib import Path
import json, hashlib, textwrap
R=Path(__file__).resolve().parent
file="M20_GRID_Kaggle.ipynb"
doc=json.loads((R/"m20_validation"/file).read_text(encoding="utf8"))
s=["".join(c["source"]) for c in doc["cells"]];c=s.copy()
def choose(a,b):
    return "if BENCHMARK:\n"+textwrap.indent(a.strip(),"    ")+"\nelse:\n"+textwrap.indent(b.strip(),"    ")
c[0]=s[0].split("Run on one")[0]+"""Use one T4 and the original GRID and M10 inputs. Choose the profile in the next cell.

- **BENCHMARK = True** freezes the M20 recipe from validation and compares it with M17 on S1, S2, S20 and S22. Attach M17 GRID Benchmark and M20 GRID Validation outputs. The same 100 enrollment clips per speaker and draw are used by every model. There are five draws. The benchmark cohort was used for earlier experiments. Report M20 regardless of the ordering of secondary controls. No model selection on benchmark results.
- **BENCHMARK = False** runs the fifteen-method validation comparison below. The previous ten methods can be retrained or reused. The following validation notes describe this profile only.

## Validation profile

Run on one"""+s[0].split("Run on one",1)[1]
c[1]='BENCHMARK=True\nVALIDATION_SOURCE="auto"\n'+s[1]+'''
if BENCHMARK:
    PROFILE="repeat"
    STAGE="test"
    DRAWS=5
    check_rebuild=REBUILD_PREVIOUS
    if check_rebuild:raise ValueError("Use the frozen benchmark configuration")
'''
a=s[2].index("def locate_letter")
c[2]=s[2][:a]+choose('''
name="m20_validation_5f1804f9b708a03b.zip"
paths_=[INPUT/"m20-grid-validation",INPUT/"notebooks"/"alekhya7gangopadhyay"/"m20-grid-validation"]
origin=next((x/name for x in paths_ if (x/name).is_file()),None) if VALIDATION_SOURCE=="auto" else Path(VALIDATION_SOURCE)
check(origin and origin.is_file(),"Attach M20 GRID Validation")
check(hashlib.sha256(origin.read_bytes()).hexdigest()=="cbe3762fb4af7f8bc905af47fa31163f903b2033e3870ede50f6a7f9412f6e09","Wrong validation archive")
with zipfile.ZipFile(origin) as z:
    locked=json.loads(z.read("config.json"))
    check(digest(locked)=="5f1804f9b708a03b" and locked["train"]==TRAIN and locked["beam"]==BEAM_WIDTH and
          locked["seed"]==SEED and locked["code"]==CODE_ID,"Frozen protocol mismatch")
status("Loaded frozen M20 settings")
''',s[2][a:])
c[6]=s[6].split("pilot_keys=")[0].replace("len(query_rows)==1499","len(query_rows)==(1995 if BENCHMARK else 1499)")+choose('''
check(digest(manifest)==locked["manifest"],"Manifest mismatch")
protocol=dict(version="m20-1",train=TRAIN,code=CODE_ID,manifest=digest(manifest),cache=CACHE_VERSION,seed=SEED,
         shots=100,design="cover",teacher=teacher_id,beam=BEAM_WIDTH,draws=DRAWS,validation=digest(locked),
         target_exact=GOAL_EXACT,target_wer_strict=GOAL_WER,primary="M20 vs M17 on repeat benchmark")
''',s[6][s[6].index("pilot_keys="):s[6].index("settings=dict")])+"\n"+s[6][s[6].index("settings=dict"):]
c[8]=s[8].replace("if REBUILD_PREVIOUS:","if BENCHMARK or REBUILD_PREVIOUS:")
c[11]=c[11].replace("## 3 /","## 3 / Validation only /")
c[13]="## 4 / Verify the M17 reader and prepare visual layers"
c[15]=c[15].replace("## 5 /","## 5 / Validation only /")
a=s[16].index('METHODS=["M17"')
c[16]=s[16][:a]+choose('''
METHODS=["M17"]
for who in people:
    for d in range(1,DRAWS+1):load_teachers(who,d)
status("All M17 checkpoints match the enrollment schedules")
with zipfile.ZipFile(teacher_file) as z:
    prior_predictions=pd.read_csv(io.BytesIO(z.read("predictions.csv")),keep_default_na=False)[["speaker","draw","video","ref","M17"]]
prior_predictions["subset"]="repeat"
crop_name="m20_crops_"+digest([weight_id,CACHE_VERSION,FIXED_BOX,evaluation])
X=array_cache(crop_name,evaluation,(len(evaluation),FRAMES,HEIGHT,WIDTH),np.uint8,read_many)
indices={k:i for i,k in enumerate(evaluation)}
def raw_batch(ks):
    return torch.from_numpy(X[[indices[k] for k in ks]]).to(DEVICE)
''',s[16][a:])
c[17]=s[17].replace("## 6 /","## 6 / Validation only /").replace("### Matched fine-tuning controls","### Both profiles / Matched fine-tuning controls")
c[18]=s[18].replace('for m in ["M17","M19"]+METHODS[-5:]','for m in (["M17"] if BENCHMARK else ["M17","M19"])+METHODS[-5:]')
for fn in ('def jitter','def tuned_logits','def tune(','def full_decode'):
    assert c[18][c[18].index(fn):c[18].index('def run_tuning()')]==s[18][s[18].index(fn):s[18].index('def run_tuning()')]
c[19]="## 7 / Compare matched corrections and errors"
c[27]=s[27].replace('All clips are validation data. The subset excludes the earlier pilot.','See the evaluation profile below.').replace('All validation clips','All clips')
i=c[27].index('    lines+=["","## Remaining')
j=c[27].index('    for before,table')
c[27]=c[27][:i]+'    if not BENCHMARK:\n'+textwrap.indent(c[27][i:j],"    ")+c[27][j:]
c[29]=s[29].replace("draw in (1,2)","draw in range(1,DRAWS+1)").replace('"s14")','people[0])')
folder=R/"m20_repeat"
folder.mkdir(exist_ok=True)
for i,(x,t) in enumerate(zip(doc["cells"],c)):
    if x["cell_type"]=="code":compile(t,x["id"],"exec")
    x["source"]=t.splitlines(keepends=True)
for dest,stage in [(folder,True),(R.parent,False)]:
    doc["cells"][1]["source"][0]=f"BENCHMARK={stage}\n"
    (dest/file).write_text(json.dumps(doc,ensure_ascii=False,indent=1),encoding="utf8")
meta=json.loads((R/"m20_validation"/"kernel-metadata.json").read_text())
meta.update(id="alekhya7gangopadhyay/m20-grid-repeat",title="M20 GRID Repeat",
     kernel_sources=["alekhya7gangopadhyay/m17-grid-benchmark","alekhya7gangopadhyay/m20-grid-validation"])
(folder/"kernel-metadata.json").write_text(json.dumps(meta,indent=2))
