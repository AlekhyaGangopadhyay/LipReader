from pathlib import Path
import csv,statistics as st
from collections import Counter
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,Rectangle,FancyArrowPatch
from matplotlib.colors import ListedColormap
D=Path(__file__).resolve().parent
src=D/'source'; src.mkdir(exist_ok=True)
log=D.parent/'kaggle_runs'
def rows(tag,n):
    with (log/tag/'output'/(n+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
R='m20_repeat'
ink='#29373f';muted='#53616a';blue='#445f7c';teal='#216657';purple='#785f7b';orange='#a14c30'; grid='#dadbd7'
mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','Liberation Sans','DejaVu Sans'],'font.size':8,'text.color':ink,'xtick.color':ink,'ytick.color':ink,'axes.labelcolor':ink,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.55,'axes.edgecolor':'#8195a4','xtick.major.width':.5,'ytick.major.width':.5,'xtick.major.size':2,'ytick.major.size':2,'legend.frameon':False,'axes.axisbelow':True})
def save(f,name):
    f.savefig(src/(name+'.pdf'),bbox_inches='tight',pad_inches=.025);plt.close(f)
from matplotlib.patches import Circle, Ellipse, Polygon
from matplotlib.path import Path as MPath
from matplotlib.patches import PathPatch
def canvas(w,h):
    f=plt.figure(figsize=(w/72,h/72));a=f.add_axes((0,0,1,1));a.set(xlim=(0,w),ylim=(0,h));a.axis('off')
    return f,a
def area(x,y,w,h,co,fill,r=3,lw=.72):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle=f'round,pad=0,rounding_size={r}',ec=co,fc=fill,lw=lw))
def txt(x,y,s,c=ink,size=8,b=False,ha='center'):
    ax.text(x,y,s,ha=ha,va='center',fontsize=size,fontweight='bold' if b else 'normal',color=c,linespacing=1.27)
def arr(p,q,c=muted):
    ax.add_patch(FancyArrowPatch(p,q,arrowstyle='-|>',mutation_scale=8.2,lw=.95,color=c,shrinkA=0,shrinkB=.25))
def line(pts,c=muted,lw=.85):
    ax.plot(*zip(*pts),color=c,lw=lw,solid_capstyle='round')
def dot(x,y,c,r=2): ax.add_patch(Circle((x,y),r,fc=c,ec='none'))
pale='#eff3f7';mint='#e8f0eb';lav='#f8eee5';warm='#f6f3ed'
f,ax=canvas(510,240)
def part(x,y,n,s):
    txt(x,y,n,orange,8.3,True,'left')
    txt(x+15,y,s,ink,9,True,'left')
part(1,233,'A','One video through the base recognizer')
txt(509,233,'75 frames at 25 Hz',muted,8,False,'right')
line([(1,223),(509,223)],grid,.8)
for x,w,k,sz,desc in [(1,80,'Mouth frames','75 × 48 × 96','grayscale'),(96,87,'3-D convolution','3 × 7 × 7','64 filters'),(198,81,'ResNet-18','75 × 512','spatial pooling'),(294,107,'Projection + BiLSTM','75 × 256','2 layers, 2 directions'),(416,93,'CTC classifier','75 × 52','51 words + blank')]:
    area(x,167,w,49,'none',pale if x<285 else warm,1)
    txt(x+w/2,206,k,ink,8,True);txt(x+w/2,191,sz,blue if x<285 else orange,8.7,True);txt(x+w/2,177,desc,muted,7.55)
    if x<416:arr((x+w,191),(x+w+14,191))
part(1,151,'B','Fit seven copies on the same 100 labeled clips')
part(340,151,'C','Recognize an unseen clip')
line([(1,141),(317,141)],grid);line([(341,141),(509,141)],grid)
for yy,cc,bg,tag,desc,items in [(105,blue,pale,'Fixed encoder','4 copies',['Residual adapter with CTC','Residual adapter with sentence loss','BiLSTM update on original features','BiLSTM update on masked features']),(37,teal,mint,'Tuned encoder','3 copies',['Last residual stage + BiLSTM','Full model, fixed BN statistics','Full model, updated BN statistics'])]:
    area(1,yy-29,316,58,'none',bg,1)
    area(1,yy-29,2,58,cc,cc,0,0)
    txt(10,yy+10,tag,cc,8.4,True,'left');txt(10,yy-3,desc,ink,8,False,'left');txt(10,yy-16,'Mean logits',muted,7.75,False,'left')
    line([(87,yy-21),(87,yy+21)],'#c8d2d4',.8)
    for j,name in enumerate(items):
        y=yy+(len(items)-1)*6.45-j*12.9
        dot(96,y,cc,1.45);txt(102,y,name,ink,7.85,False,'left')
    txt(298,yy,'50%',cc,8.9,True)
    line([(317,yy),(328,yy),(328,116)],cc,.9)
arr((328,116),(341,116),muted)
for y,k,n in [(116,'Equal-weight fusion','Average the two groups'),(70,'CTC prefix beam','Width 8, legal GRID slots'),(24,'Six-word output','lay blue at q four soon')]:
    area(342,y-17,167,34,ink if y==24 else '#c9c4bc',ink if y==24 else warm,1,.68)
    txt(425.5,y+6,k,'white' if y==24 else ink,8.5,True)
    txt(425.5,y-6,n,'#f3d9a8' if y==24 else muted,8.4,y==24)
    if y>24:arr((425.5,y-17),(425.5,y-28.8))
save(f,'architecture')

r=rows("m17_benchmark","all_enrollments")
f,axs=plt.subplots(3,1,figsize=(3.39,2.45),gridspec_kw={'hspace':.67})
letters=list('abcdefghijklmnopqrstuvxyz')
for i,(ax,mode,name) in enumerate(zip(axs,['original','redistribute','cover'],['Original','Redistributed','Coverage'])):
    cnt=Counter(tuple(t['ref'].split()[2:4]) for t in r if t['speaker']=='s1' and t['draw']=='1' and t['design']==mode)
    a=np.array([[cnt[p,l] for l in letters] for p in ['at','by','in','with']])
    assert (a.sum(0)==4).all() and (a.sum(1)==25).all()
    ax.pcolormesh(a,cmap=ListedColormap(['#eeede7','#88ada0','#364b63']),vmin=0,vmax=2,edgecolors='white',linewidth=.45)
    ax.set_ylim(4,0);ax.set_yticks(np.arange(.5,4),['at','by','in','with'],fontsize=6.55);ax.tick_params(length=0,pad=2)
    ax.set_xticks(np.arange(.5,25),letters if i==2 else ['']*25,fontsize=6.85)
    for sp in ax.spines.values():sp.set_visible(False)
    ax.set_title(name,fontsize=7.8,fontweight='bold',loc='left',pad=3)
    ax.set_title(f'{len(cnt)} of 100 pairs',fontsize=7.55,loc='right',pad=3)
save(f,'coverage')
# Distributions of draw-level loss, across 20 fits of each architecture.
r=rows(R,'tuning_trace')
f,axes=plt.subplots(1,3,figsize=(3.51,1.62),sharey=True,gridspec_kw={'wspace':.16})
for ax,(arm,label,col) in zip(axes,[('late','Last stage',blue),('full','Full',orange),('stats','Full + BN',teal)]):
    z=np.array([[float(t['loss']) for t in r if t['arm']==arm and int(t['epoch'])==ep] for ep in range(1,13)])
    assert z.shape==(12,20)
    t=np.arange(1,13);lo,hi=np.percentile(z,[25,75],axis=1)
    ax.fill_between(t,lo,hi,color=col,alpha=.22,lw=0)
    ax.plot(t,z.mean(1),color=col,lw=1.3,marker='o',ms=1.95)
    ax.set(xticks=[1,6,12],ylim=(0,1.75),yticks=[0,.5,1,1.5])
    ax.tick_params(labelsize=7.2)
    ax.grid(axis='y',color=grid,lw=.55)
    ax.set_title(label,color=col,fontweight='bold',size=7.8,pad=4)
    if arm!='late':
        ax.spines['left'].set_visible(False)
        ax.tick_params(axis='y',length=0)
axes[0].set_ylabel('CTC loss')
axes[1].set_xlabel('Adaptation epoch')
save(f,'loss')

f,ax=plt.subplots(figsize=(3.30,1.83))
r=rows(R,'audited_by_draw')
for i,sp in enumerate(['s1','s2','s20','s22']):
    vals=[]
    for d in range(1,6):
        pair={t['method']:float(t['exact']) for t in r if t['speaker']==sp and t['draw']==str(d)}
        vals.append(pair['M20']-pair['M17'])
    ax.plot([min(vals),max(vals)],[i,i],lw=.95,color='#7893a2')
    for v,dy in zip(vals,np.linspace(-.135,.135,5)):ax.plot(v,i+dy,'o',color=blue if v>=0 else orange,mfc='white',ms=3.9,mew=.95)
    ax.scatter(np.mean(vals),i,s=23,marker='D',color=teal,zorder=4)
    ax.text(3.85,i,f'{np.mean(vals):+.2f}',va='center',ha='right',color=teal,fontsize=7.7,fontweight="bold")
ax.axvline(0,ls='--',lw=.7,color=muted);ax.set(yticks=range(4),yticklabels=['S1','S2','S20','S22'],xlim=(-2.35,3.92),ylim=(3.5,-.5),xlabel='Change in exact accuracy (percentage points)',xticks=[-2,-1,0,1,2])
ax.tick_params(axis='y',length=0);ax.grid(axis='x',lw=.5,color=grid);ax.spines["left"].set_visible(False)
save(f,'draws')
f,ax=plt.subplots(figsize=(3.34,1.9))
r=[t for t in rows(R,'slot_transitions') if t['control']=='M17']
for j,row in enumerate(r):
    for k,col,sgn in [('fixed',teal,1),('broken',orange,-1)]:
        v=int(row[k]);ax.barh(j,v*sgn,height=.61,color=col)
        ax.text((v+5)*sgn,j,str(v),ha='left' if sgn>0 else 'right',va='center',color=col,fontsize=7.35)
ax.set(xlim=(-193,278),ylim=(5.5,-.54),yticks=range(6),yticklabels=[t['slot'] for t in r],xticks=[])
ax.tick_params(length=0);ax.axvline(0,color=ink,lw=.6)
ax.text(-94,-.8,'New errors',ha='center',color=orange,fontweight='bold',fontsize=7.5)
ax.text(129,-.8,'Corrections',ha='center',color=teal,fontweight='bold',fontsize=7.5)
for sp in ax.spines.values():sp.set_visible(False)
save(f,"transitions")

f,ax=canvas(250,102)
area(1,73,248,28,ink,ink)
txt(125,87,'Eligible clips from five enrollment draws','white',8,True)
line([(125,73),(125,64)]);line([(39,64),(211,64)])
for x,co,bg,name,task in [(39,blue,pale,'Original','Keep both\nword totals'),(125,purple,lav,'Redistributed','Also preserve\nclip counts'),(211,teal,mint,'Coverage','Maximize\ndistinct pairs')]:
    arr((x,64),(x,56.5),co);area(x-38,14,76,42,co,bg)
    txt(x,46,name,co,8,True);txt(x,29.5,task,ink,7.6)
txt(125,5,'100 clips per draw   |   25 per preposition   |   4 per letter',muted,7.55,True)
save(f,'schedule')
f,ax=canvas(250,131)
p=rows(R,'paired')
a=next(v for v in p if v['control']=='M17')
both=int(a["both_right"]);fixed=int(a["fixed"]);lost=int(a["broken"]);bad=int(a["both_wrong"])
n=int(a['n']);good=both+lost
area(1,106,248,24,ink,ink);txt(125,118,f'{n:,} paired sentence predictions','white',8.4,True)
line([(125,106),(125,99)]);line([(60,99),(190,99)])
for x,title in [(60,f'{good:,} initially correct'),(190,f'{n-good:,} initially wrong')]:
    arr((x,99),(x,92),ink);area(x-59,71,118,21,blue,pale)
    txt(x,81.5,title,blue,7.9,True)
    line([(x,71),(x,63)]);line([(x-30,63),(x+30,63)])
for x,count,name,c,bg in [(30,both,'Retained',blue,pale),(90,lost,'Lost',orange,'#f8eee5'),(160,fixed,'Recovered',teal,mint),(220,bad,'Still wrong',muted,'#f3f5f7')]:
    arr((x,63),(x,55),c);area(x-29,25,58,30,c,bg)
    txt(x,45,count if count<1000 else f'{count:,}',c,9.6,True);txt(x,32.5,name,ink,7.3)
txt(125,10,f'{both+fixed:,} correct after fusion    |    +{fixed-lost} net sentences',teal,8.2,True)
save(f,'outcomes')
# Actual S2 example and matched prediction diagnostics.
cases=rows(R,'predictions')
sample=next(r for r in cases if r['draw']=='4' and r['video']=='s2_processed/lbaq4s.mpg')
f,ax=canvas(253,105)
cols=['lay','blue','at','q','four','soon']
assert cols==sample['ref'].split()==sample['M20'].split()
for j,key in enumerate(['Fixed','Tuned','Fused','Reference']):
    method=['M17','Tuned ensemble','M20','ref'][j];y=71-20*j
    txt(1,y,key,teal if j==2 else ink,7.7,True,'left')
    for i,w in enumerate(sample[method].split()):
        x=55+i*33.2
        bad=w!=cols[i];rescued=i in [2,3] and j==2
        area(x,y-8,31,16,'none',lav if bad else '#d6e8df' if rescued else warm if j==3 else pale,1)
        txt(x+15.5,y,w,orange if bad else teal if rescued else ink,8.2,bad or rescued)
for i,k in enumerate(['Action','Color','Prep.','Letter','Digit','End']):
    txt(70.5+i*33.2,93,k,muted,7.1,True)
line([(0,83),(252,83)],grid,.7)
save(f,'example')
# The speaker means are averaged over all five draws, except at zero shots.
with (D/'fewshot.csv').open() as data: budgets=list(csv.DictReader(data))
with (D/'m8_grid_trials.csv').open() as data: detail=list(csv.DictReader(data))
f,ax=plt.subplots(figsize=(3.32,1.88))
x=np.arange(8)
for i,sp in enumerate(['s14','s25','s4']):
    vals=[st.mean(float(t['exact_pct']) for t in detail if t['speaker']==sp and t['shots']==r['shots'] and t['method'] in ('zero','M8-E')) for r in budgets]
    ax.plot(x,vals,lw=.8,marker=('o','s','^')[i],ms=2.8,color='#9c9b91',zorder=1,alpha=.9)
for fld,tag,c,s,ls in [('fixed_exact','Affine, 50 steps',orange,'s','--'),('exact','Selected adapter',teal,'o','-')]:
    ax.plot(x,[float(r[fld]) for r in budgets],lw=1.5,marker=s,ms=3.9,ls=ls,label=tag,color=c,mfc='white' if ls=='--' else c,zorder=3)
ax.set(xticks=x,xticklabels=[r['shots'] for r in budgets],yticks=[20,40,60,80],xlabel='Labeled clips per speaker',ylabel='Exact accuracy (%)',ylim=(12,90))
ax.grid(axis='y',color=grid,lw=.52)
ax.legend(fontsize=7.15,loc='upper left',handlelength=1.6,handletextpad=.5,labelspacing=.2,borderaxespad=.18)
save(f,'fewshot')
# Per-speaker values as published in the GRID adaptation experiments.
with (D/'literature.csv').open() as data: literature=list(csv.DictReader(data))
fig,ax=plt.subplots(figsize=(3.35,2.0))
ours={r['speaker']:float(r['wer']) for r in rows(R,'speaker_means') if r['method']=='M20'}
for i,r in enumerate(literature+[{'short':'Lip2Speech',**ours}]):
    for j,s in enumerate(['s1','s2','s20','s22']):
        val=float(r[s]);y=j+(i-1.5)*.155
        ax.plot(val,y,marker=['s','^','o','D'][i],color=[blue,purple,orange,teal][i],ms=4.4 if i==3 else 4,mew=1,mfc=teal if i==3 else 'white',ls='',label=r['short'] if j==0 else '')
    if i==3:
        for j,s in enumerate(['s1','s2','s20','s22']):ax.text(9.22,j,f"{ours[s]:.2f}",ha='left',va='center',color=teal,size=7.4,fontweight='bold')
ax.set(xlim=(1.5,10.6),xticks=[2,3,4,5,6,7,8,9],yticks=range(4),yticklabels=['S1','S2','S20','S22'],ylim=(3.5,-.5),xlabel='Word error rate (%)')
for y in [.5,1.5,2.5]:ax.axhline(y,color=grid,lw=.65)
ax.tick_params(axis='y',length=0);ax.spines['left'].set_visible(False);ax.grid(axis='x',lw=.5,color=grid)
ax.legend(loc='lower left',bbox_to_anchor=(-.07,.99),ncol=2,handlelength=.85,columnspacing=1.3,handletextpad=.45,fontsize=7.2)
save(fig,'external')

