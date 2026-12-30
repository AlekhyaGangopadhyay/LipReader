"""Reduced synthetic run. Uses the real M1 and M17 study and benchmark archives."""
from pathlib import Path
import os, tempfile, nbformat, sys
os.environ["MPLBACKEND"]="Agg"
os.environ["OMP_NUM_THREADS"]="1"
os.environ["MKL_NUM_THREADS"]="1"
doc=nbformat.read("M18_GRID_Kaggle.ipynb",as_version=4)
nbformat.validate(doc)
tmp=tempfile.TemporaryDirectory()
root=Path(tmp.name)
for profile in (["pilot"] if "pilot" in sys.argv else ["study","test"]):
    for idx,cell in enumerate(doc.cells):
        if cell.cell_type!="code":continue
        print(profile,idx,flush=True)
        code=cell.source.replace("from IPython.display import display","display=lambda a:None")
        if idx==1:code=code.replace('PROFILE = "pilot"',f'PROFILE = "{profile}"')
        if idx==2:code=code.replace('min(4,os.cpu_count() or 2)','1')
        if idx==16:code=code.replace("x=fetch(ks);y=labels(ks)","ks2=ks[:2];x=fetch(ks2);y=labels(ks2)").replace("order=list(range(len(ks)))","order=list(range(len(ks2)))").replace("metrics/len(ks)","metrics/len(ks2)")
        if idx==18:code=code.replace("for row in rows)<=.002","for row in rows)<=1.")
        exec(compile(code,"cell"+str(idx),"exec"))
        if idx==1:
            INPUT=root/"input";WORK=root/"work"
            DATA_ROOT=INPUT/"data"
            (DATA_ROOT/"s14_processed").mkdir(parents=True,exist_ok=True)
            BASE_SOURCE=Path("M10_GRID_weights.zip")
            kind="m17_benchmark" if profile=="test" else "m17_study"
            TEACHER_SOURCE=next((Path("kaggle_runs")/kind/"output").glob("*.zip"))
            if profile=="test":STUDY_SOURCE=studyfile
            MICRO_BATCH=1;BATCH=2;VIS_BATCH=2
            WARM_EPOCHS=BRANCH_EPOCHS=1
        if idx==6:
            print("membership",len(evaluation),len(query_keys),teacher_id)
            DRAWS=1
            # Keep real enrollment lists for all M17 verification. Shorten optimization only.
            people=people[:1]
            for who in people:plans[who]["query"]=plans[who]["query"][:2]
            query_keys={v for who in people for v in plans[who]['query']}
            evaluation=sorted(query_keys|{v for who in people for v in plans[who]['support'][1][:2]})
            FIXED_BOX=(.1,.1,.8,.8)
            vid=root/'clip.avi'
            if not vid.exists():
                writer=cv2.VideoWriter(str(vid),cv2.VideoWriter_fourcc(*'MJPG'),25,(120,60))
                assert writer.isOpened()
                for frame in range(75):
                    pic=np.full((60,120,3),135,np.uint8)
                    cv2.ellipse(pic,(58,30),(35,2+frame%12),0,0,360,(30,60,90),-1)
                    writer.write(pic)
                writer.release()
            for k in evaluation:
                (DATA_ROOT/k).parent.mkdir(parents=True,exist_ok=True)
                if not (DATA_ROOT/k).exists():os.link(vid,DATA_ROOT/k)
            try:labels(list(query_keys))
            except ValueError:pass
            else:raise RuntimeError("Leakage guard failed")
        if idx==18:
            items_=trial(people[0],1)
            for a_ in ("control","focus"):
                assert any(not torch.equal(v,items_["warm"]["state"][k]) for k,v in items_[a_]["state"].items())
            assert any(not torch.equal(v,items_["control"]["state"][k]) for k,v in items_["focus"]["state"].items())
            assert any(k.endswith("up") and v.norm()>0 for k,v in items_['focus']['state'].items())
            assert items_['focus']['state']['attn.out.weight'].norm()>0
            replay,_,_=run_all()
            assert predictions[METHODS].equals(replay[METHODS])
            print("resume and gradients passed")
    if profile=="study":studyfile=archive
    result_=predict_video(vid,people[0])
    assert result_["M18"]==predictions.M18.iloc[0]
    print("video passed")
    X._mmap.close()
print("M18 smoke test passed")
