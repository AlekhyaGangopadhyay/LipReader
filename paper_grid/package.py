from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import shutil
p=Path('paper_grid')
dst='Lip2Speech_GRID_Source.zip'
with ZipFile(dst,'w',compression=ZIP_DEFLATED) as z:
    for x in (p/'source').iterdir():
        if x.name in ['main.tex','README.txt','crops.png'] or (x.suffix=='.pdf' and x.stem!='main'):z.write(x,x.name)
    for x in ['figures.py','verify.py','fewshot.csv','m8_grid_trials.csv','m8_test_grid_trials.csv','literature.csv']:z.write(p/x,'reproduce/paper_grid/'+x)
    for r,extra in [('m17_benchmark',['all_enrollments','within_clip_exposure','all_comparisons']),('m20_validation',['enrollment','family_intervals','subset_scores']),('m20_repeat',['enrollment','paired','tuning_trace','audited_by_draw','slot_transitions','speaker_means','conditional_intervals','paired_vs_original','all_comparisons'])]:
        for v in ['predictions','macro']+extra:
            x=Path("kaggle_runs")/r/'output'/(v+'.csv')
            z.write(x,'reproduce/'+x.as_posix())
with ZipFile(dst) as z:
    assert z.testzip() is None
    assert z.read('main.tex') == (p/'source'/'main.tex').read_bytes()
compiled=p/'source'/'main.pdf'
if compiled.is_file():
    shutil.copyfile(compiled,'Lip2Speech_GRID_Paper.pdf')
else:
    print("Source ZIP verified. No local build found. The existing paper PDF is unchanged.")
