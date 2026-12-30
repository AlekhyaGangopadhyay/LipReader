import os, tempfile, nbformat
from pathlib import Path
os.environ["MPLBACKEND"]="Agg"
os.environ["OMP_NUM_THREADS"]="2"
doc=nbformat.read("M19_GRID_Kaggle.ipynb",as_version=4)
nbformat.validate(doc)
tmp=tempfile.TemporaryDirectory()
root=Path(tmp.name)
for idx,cell in enumerate(doc.cells):
    if cell.cell_type!="code":continue
    print("smoke",idx,flush=True)
    code=cell.source.replace("from IPython.display import display","display=lambda a:None")
    if idx==18:code=code.replace('<=.002','<=1.')
    exec(compile(code,"cell"+str(idx),"exec"))
    if idx==1:
        INPUT=root/"input";WORK=root/"work";DATA_ROOT=INPUT/"data"
        (DATA_ROOT/"s14_processed").mkdir(parents=True,exist_ok=True)
        BASE_SOURCE=Path("M10_GRID_weights.zip")
        TEACHER_SOURCE=next(Path("kaggle_runs/m17_study/output").glob("*.zip"))
        LETTER_SOURCE=next(Path("kaggle_runs/m18_pilot/output").glob("*.zip"))
        SPEC.update(batch=4,epochs=2,steps=2)
        SEQ_STEPS=4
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
    if idx==16:assert len(METHODS)==10
    if idx==12:
        try:binary_labels(list(query_keys),query_keys)
        except ValueError:pass
        else:raise AssertionError("Query passed label guard")
    if idx==18:
        model_,_=adapt(people[0],1)
        assert any(not torch.equal(a,b) for a,b in zip(source_model.parameters(),model_[0].parameters()))
        assert predictions[METHODS].equals(pd.read_csv(OUT/"predictions.csv")[METHODS])
        a="bin white at k four again";b="set blue in a zero now"
        assert combine(a,b,.5,-1,2)["M19"]=="bin white in a four again"
        z=torch.zeros((1,6,len(VOCAB)))
        z[0,2,WORD_ID["in"]]=2.
        assert abs(float(evidence(z,[a]))-2.)<1e-4
assert predict_video(vid,people[0])["M19"]==predictions.M19.iloc[0]
X._mmap.close()
print("M19 smoke passed")
