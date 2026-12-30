import os, tempfile, nbformat
from pathlib import Path
os.environ["MPLBACKEND"]="Agg"
os.environ["OMP_NUM_THREADS"]="2"
doc=nbformat.read("M20_GRID_Kaggle.ipynb",as_version=4)
nbformat.validate(doc)
tmp=tempfile.TemporaryDirectory()
root=Path(tmp.name)
for idx,cell in enumerate(doc.cells):
    if cell.cell_type!="code":continue
    print("smoke",idx,flush=True)
    code=cell.source.replace("from IPython.display import display","display=lambda a:None")
    if idx==18:
        # Synthetic images deliberately differ from real GRID. Test the replay guard with the real exports separately.
        code=code.replace('<=.002','<=1.').replace('>=.998','>=0.').replace("x=normalize(raw_batch(keys));y=labels(keys)","x=normalize(raw_batch(keys[:2]));y=labels(keys[:2])").replace("order=list(range(len(keys)))","order=list(range(2))")

    if idx==8 and not REBUILD_PREVIOUS:
        code=code.replace('config["selection"]==settings["selection"]','config["selection"]==settings["selection"]').replace('X=np.load(prior/cache/"values.npy",mmap_mode="r",allow_pickle=False)','X=np.stack([crop(k) for k in evaluation])')
    exec(compile(code,"cell"+str(idx),"exec"))
    if idx==1:
        INPUT=root/"input";WORK=root/"work";DATA_ROOT=INPUT/"data"
        (DATA_ROOT/"s14_processed").mkdir(parents=True,exist_ok=True)
        BASE_SOURCE=Path("M10_GRID_weights.zip")
        TEACHER_SOURCE=next(Path("kaggle_runs/m17_study/output").glob("*.zip"))
        LETTER_SOURCE=next(Path("kaggle_runs/m18_pilot/output").glob("*.zip"))
        SPEC.update(batch=4,epochs=2,steps=2)
        SEQ_STEPS=4
        M19_SOURCE=Path("kaggle_runs/m19_validation/output")
        TRAIN.update(batch=2,micro=1,epochs=1)
        if "rebuild" in __import__("sys").argv:REBUILD_PREVIOUS=True
    if idx==6:
        print("source",len(source_keys),"evaluation",len(evaluation))
        try:binary=labels([next(iter(query_keys))])
        except ValueError:pass
        else:raise AssertionError("Leaked label")
        people=people[:1]
        who=people[0];DRAWS=1
        plans[who]["query"]=[plans[who]["query"][i] for i in [0,1,80,81]]
        query_keys=set(plans[who]["query"])
        evaluation=sorted(query_keys|set(plans[who]["support"][1]))
        source_keys=[k for a in ["at","in"] for k in [v for v in source_keys if ref(v).split()[2]==a][:4]]
        FIXED_BOX=(.1,.1,.8,.8)
        vid=root/'clip.avi'
        writer=cv2.VideoWriter(str(vid),cv2.VideoWriter_fourcc(*'MJPG'),25,(120,60))
        assert writer.isOpened()
        for frame in range(75):
            pic=np.full((60,120,3),135,np.uint8)
            cv2.ellipse(pic,(58,30),(35,2+frame%12),0,0,360,(30,60,90),-1)
            writer.write(pic)
        writer.release()
        for k in evaluation+source_keys:
            (DATA_ROOT/k).parent.mkdir(parents=True,exist_ok=True)
            os.link(vid,DATA_ROOT/k)

        source_set=set(source_keys)
    if idx==8 and not REBUILD_PREVIOUS:prior_predictions=prior_predictions[prior_predictions.video.isin(query_keys)&prior_predictions.draw.eq(1)]
    if idx==18:
        assert len(METHODS)==15
        for a in TRAIN["arms"]:
            net_,_=tune(people[0],1,a)
            assert not torch.equal(net_.head[-1].weight,base.head[-1].weight)
            assert (torch.equal(net_.stem.weight,base.stem.weight))==(a=="late")
            assert (torch.equal(net_.body[0].running_mean,base.body[0].running_mean))==(a!="stats")
assert predict_video(vid,people[0])==predictions.M20.iloc[0]
if hasattr(X,"_mmap"):X._mmap.close()
print("M20 smoke passed")
