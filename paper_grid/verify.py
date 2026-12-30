"""Recompute the manuscript's constrained recognition scores and paired counts."""
from pathlib import Path
from statistics import mean
from collections import defaultdict,Counter
import csv
root=Path(__file__).resolve().parent.parent/'kaggle_runs'
def load(name):
    with (folder/(name+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def dist(a,b):
    if a==b:return 0
    d=list(range(len(a)+1))
    for i,y in enumerate(b,1):
        t=[i]
        for j,x in enumerate(a,1):
            t.append(min(d[j]+1,t[-1]+1,d[j-1]+int(y!=x)))
        d=t
    return d[-1]
for run,clips,draws in [('m17_benchmark',1995,5),('m20_validation',1499,2),('m20_repeat',1995,5)]:
    folder=root/run/'output'
    records=load('predictions')
    videos={r['video'] for r in records}
    assert len(videos)==clips
    assert len(set((r['video'],r['draw']) for r in records))==len(records)==clips*draws
    if run=='m17_benchmark':
        previous={(r['video'],r['draw']):r['M17'] for r in records}
        coverage=defaultdict(list)
        for r in load('all_enrollments'):
            assert r['video'] not in videos
            coverage[r['design'],r['speaker'],r['draw']].append(tuple(r['ref'].split()[2:4]))
        for s in ['original','redistribute','cover']:
            sub=[v for k,v in coverage.items() if k[0]==s]
            assert len(sub)==20 and all(len(v)==100 and set(Counter(p for p,l in v).values())=={25} and set(Counter(l for p,l in v).values())=={4} for v in sub)
            print(s,mean(len(set(v)) for v in sub))
    else:
        enrollment=load('enrollment')
        assert not videos.intersection(r['video'] for r in enrollment)
        g=Counter((r['speaker'],r['draw']) for r in enrollment)
        assert set(g.values())=={100}
    groups=defaultdict(list)
    for r in records:groups[r['speaker'],r['draw']].append(r)
    print(run,len(groups),len(videos))
    for row in load('macro'):
        key=row['method']
        rates=[]
        for sub in groups.values():
            n=len(sub)
            pairs=[(r[key],r['ref']) for r in sub]
            assert all(len(a.split())==len(b.split())==6 for a,b in pairs)
            rates.append((100*sum(dist(a.split(),b.split()) for a,b in pairs)/(6*n),100*sum(dist(a,b) for a,b in pairs)/sum(len(b) for a,b in pairs),100*sum(a==b for a,b in pairs)/n))
        for j,m in enumerate(['wer','cer','exact']):
            actual=mean(p[j] for p in rates)
            assert abs(actual-float(row[m]))<1e-6,(key,m,actual,row[m])
    if run=='m20_repeat':
        counts=Counter()
        for r in records:
            assert previous[r['video'],r['draw']]==r['M17']==r['Replay']
            a,b,t=r['M17'],r['M20'],r['ref']
            counts['fixed']+=a!=t and b==t
            counts['lost']+=a==t and b!=t
            counts['changed']+=a!=b
            counts['correct']+=b==t
            errors=[x!=y for x,y in zip(b.split(),t.split())]
            counts['errors']+=sum(errors)
            counts['single']+=sum(errors)==1
            counts['ambiguous']+=sum(errors[2:4])
        print(dict(counts))
        assert counts==dict(fixed=333,lost=240,changed=866,correct=7225,errors=3255,single=2317,ambiguous=2784)
        agreements=Counter((r['M17']==r['ref'],r['Tuned ensemble']==r['ref'],r['M20']==r['ref']) for r in records)
        assert [agreements[a,b,c] for a,b in [(True,True),(True,False),(False,True),(False,False)] for c in [True,False]]==[6502,2,390,238,315,308,18,2202]
        print("Matched prediction groups",agreements)
        assert sum(r['M20'].split()[2]=='in' and r['ref'].split()[2]=='at' for r in records)==701
        assert sum(r['M20'].split()[2]=='at' and r['ref'].split()[2]=='in' for r in records)==509
def archived(file):
    with (Path(__file__).parent/file).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
earlier=archived('m8_test_grid_trials.csv')
for method,wer,exact in [('zero',16.396,35.689),('M7',10.002,55.767),('M8-D',6.919,65.900)]:
    g=[r for r in earlier if r['method']==method]
    assert len(g)==(4 if method=='zero' else 20)
    for field,value in [('wer_pct',wer),('exact_pct',exact)]:
        x=mean(float(r[field]) for r in g)
        assert abs(x-value)<.00051,(method,field,x,value)
valid=archived('m8_grid_trials.csv')
for r in archived('fewshot.csv'):
    for name,key in [('M8-E',''),('M7','fixed_')]:
        trial=[t for t in valid if t['shots']==r['shots'] and t['method']==(name if r['shots']!='0' else 'zero')]
        assert len(trial)==(3 if r['shots']=='0' else 15)
        for field in ['wer','exact']:
            assert abs(mean(float(t[field+'_pct']) for t in trial)-float(r[key+field]))<.00051
print("All scores agree with the recorded summaries.")
