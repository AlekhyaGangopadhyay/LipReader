from pathlib import Path
import json,ast,csv,re
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle
from openpyxl import Workbook
from openpyxl.styles import Font,Alignment,PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.page import PageMargins
from openpyxl.formatting.rule import DataBarRule
base=Path(__file__).resolve().parent
root=base.parent
out=root
mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','Liberation Sans','DejaVu Sans'],'pdf.fonttype':42})
def read(run,n='macro'):
    with (root/'kaggle_runs'/run/'output'/(n+'.csv')).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def collect(run,labels):
    x={r['method']:r for r in read(run)}
    return [record(name,x[k]) for k,name in labels]
def record(name,r):return [name]+[float(r[k]) for k in ('wer','cer','exact')]
def log(stem):
    nb=json.loads((root/(stem+'.ipynb')).read_text(encoding='utf8'))
    return ''.join(''.join(o.get('text',[])) for c in nb['cells'] for o in c.get('outputs',[]))
early=[ast.literal_eval(l) for l in log('l2s2-1').splitlines() if l.startswith("{'arch'") and "'split': 'val'" in l]
assert [t['arch'] for t in early]==['gru','bilstm'] and all(t['n']==2998 for t in early)
A=[record(n,r) for n,r in zip(['3-D convolution + ResNet-18 + GRU','3-D convolution + ResNet-18 + BiLSTM'],early)]
b=log('l2s6-0-c').split('grid_beam 0')[-1].split('100   BiLSTM')[-1].splitlines()[:4]
assert 'Transformer' in b[-1]
raw=[list(map(float,re.findall(r'[0-9]+\.[0-9]+',l)[:3])) for l in b]
B=[[n]+raw[i] for i,n in [(3,'Transformer with four attention heads'),(0,'Two-layer BiLSTM'),(1,'Conformer with four attention heads'),(2,'Original jointly trained BiLSTM + residual adapter')]]
C=collect('m15b_benchmark',[('Beam50','Low-rank visual + temporal residual adapter'),('Risk','Residual adapter with sentence loss'),('Sequence','BiLSTM with updated projection and classifier'),('Robust','BiLSTM with temporal and channel masking'),('Mean logits','Two adapters + two BiLSTMs')])
D=collect('m20_repeat',[('Late tuning','Final residual stage + BiLSTM'),('Full tuning','Full ResNet-18 + BiLSTM, fixed BN statistics'),('Full BN','Full ResNet-18 + BiLSTM, updated BN statistics'),('Tuned ensemble','Three visually tuned networks'),('M17','Two adapters + two BiLSTMs'),('M20','Four fixed-encoder + three visually tuned networks')])
E=collect('m20_validation',list(zip([r['method'] for r in read('m20_validation')],['Two residual adapters + two BiLSTMs','Local attention + low-rank visual residuals','Local attention applied to the letter slot','Source-trained 3-D CNN for prepositions','Speaker-adapted 3-D CNN for prepositions','Speaker-adapted BiGRU for prepositions','3-D CNN + BiGRU for prepositions','Additional masked BiLSTMs','Masked BiLSTMs + CNN and BiGRU specialists','Letter attention + adapted 3-D CNN','Final residual stage + BiLSTM','Full ResNet-18 + BiLSTM, fixed BN statistics','Full ResNet-18 + BiLSTM, updated BN statistics','Three visually tuned networks','Four fixed-encoder + three visually tuned networks'])))
assert read('m20_validation')[-1]['method']=='M20' and abs(E[-1][3]-79.786)<.001
F=[]
for sp in ['s1','s2','s20','s22']:
    rows={r['method']:r for r in read('m20_repeat','speaker_means') if r['speaker']==sp}
    F.append([sp.upper()]+[float(rows[k][metric]) for metric in ['wer','exact'] for k in ('M17','M20')])
G=collect('m17_benchmark',[('Mean logits','Original balanced enrollment'),('Redistributed','Redistributed enrollment'),('M17','Enrollment with maximum pair coverage')])
navy='#132e44';blue='#11649a';teal='#006d67';muted='#405c71';grey='#f0f5f8';mint='#ddf4ed';line='#d6e2ea'
def rect(x,y,w,h,c):ax.add_patch(Rectangle((x,y),w,h,ec='none',fc=c))
def txt(x,y,t,size=10,c=navy,b=False,right=False):
    item=ax.text(x,y,t,va='center',ha='right' if right else 'left',color=c,fontweight='bold' if b else 'normal',fontsize=size)
    return item
def start(title,sub,num):
    global f,ax
    f=plt.figure(figsize=(8.5,11));ax=f.add_axes((0,0,1,1));ax.set(xlim=(0,612),ylim=(792,0));ax.axis('off')
    rect(0,0,612,6,teal);txt(33,29,'LIP2SPEECH     /     GRID     /     ARCHITECTURE COMPARISON',9,teal,True)
    txt(579,29,f'{num:02d}   /   03',9,teal,True,True)
    txt(33,57,title,22,navy,True);txt(33,81,sub,10.3,muted)
    rect(33,744,546,1,line)
    txt(33,758,'WER = word error rate.   CER = character error rate.   Exact = all six words correct.   BN = batch normalization.',8.75,muted)
    txt(33,772,'Lower error rates and higher exact accuracy are better. Compare scores within each block. Scores are percentages.',8.75,muted)
def section(y,title,note):
    txt(33,y,title,12.5,navy,True);txt(33,y+16,note,9.55,muted)
def table(y,rows,h=18):
    rect(33,y,546,h,navy)
    txt(41,y+h/2,'Architecture or component',9.2,'white',True)
    for x,label in zip([391,452,569],['WER','CER','Exact accuracy']):txt(x,y+h/2,label,9.1,'white',True,True)
    best=max(r[-1] for r in rows)
    for j,(name,w,c,e) in enumerate(rows):
        Y=y+(j+1)*h
        b=e==best
        rect(33,Y,546,h,mint if b else 'white' if j%2==0 else grey)
        txt(41,Y+h/2,name,9.5,teal if b else navy,b)
        for x,v in [(391,w),(452,c)]:txt(x,Y+h/2,f'{v:.3f}',9.45,teal if b else navy,b,True)
        rect(466,Y+h/2-2.5,57,5,line);rect(466,Y+h/2-2.5,.57*e,5,teal if b else blue)
        txt(569,Y+h/2,f'{e:.3f}',9.6,teal if b else navy,True,True)
    return Y+h
def insight(y,lead,body):
    rect(33,y,546,48,mint);rect(33,y,3,48,teal)
    txt(44,y+15,lead,10.5,teal,True);txt(44,y+32,body,9.6,navy)
with PdfPages(out/'GRID_Architecture_Comparison.pdf',metadata={'Title':'Lip2Speech | GRID architecture comparison'}) as pdf:
    start('Which architectures recognized more sentences?','All systems use a 3-D convolutional stem and ResNet-18. Each comparison holds its evaluation protocol fixed.',1)
    section(108,'Recurrent networks without enrollment','Validation on 2,998 clips from three speakers. Both models use greedy CTC decoding and 30 training epochs.')
    table(132,A,18)
    section(207,'Temporal encoders on frozen visual features','Validation on 1,499 clips, 100 labels per speaker, five draws and a GRID beam. Each model uses an adapter.')
    table(231,B,18)
    txt(33,334,'The Conformer led the three freshly trained encoders, scoring 3.12 points above the fresh BiLSTM. The last row uses',9.4,muted)
    txt(33,347,'the original BiLSTM trained jointly with its visual encoder, so the training history also differs.',9.4,muted)
    section(373,'Fixed visual encoder with balanced enrollment','Repeated benchmark on 1,995 clips from four speakers. Five draws of 100 examples and GRID beam decoding.')
    table(397,C,17)
    section(523,'Fixed and tuned visual encoders with broader word-pair coverage','Same four speakers and queries. All six rows use identical enrollment sets within each of the five draws.')
    table(547,D,17)
    insight(683,'Seven-network fusion reached 72.43% exact accuracy and 5.44% WER.','Fusion gained 0.93 percentage points over the four-network ensemble using exactly the same labeled videos.')
    pdf.savefig(f);plt.close(f)
    start('How consistently did fusion help?','The validation screen selected the architecture. A separate, previously evaluated cohort measured the paired gain.',2)
    section(108,'Architecture selection on three validation speakers','1,499 clips, two draws and 100 labels per speaker. Specialist rows add a component to the fixed-encoder ensemble.')
    table(132,E,17)
    txt(33,417,'The strongest validation configuration combined four networks with a fixed visual encoder and three with visual',9.45,muted)
    txt(33,430,'fine-tuning. Its 79.79% exact score is a validation result. The four-speaker benchmark follows below.',9.45,muted)
    section(459,'Speaker results on the repeated benchmark','Five draws per speaker. The fixed group combines two adapters and two BiLSTMs. Fusion adds three tuned networks.')
    for j,row in enumerate([['Speaker','Fixed WER','Fused WER','Fixed exact','Fused exact','Gain (points)']]+F):
        y=485+j*21;rect(33,y,546,21,navy if j==0 else grey if j%2==0 else 'white')
        if j:row=[row[0]]+[f'{e:.2f}' for e in row[1:]]+[f'{row[4]-row[3]:+.2f}']
        for k,(x,v) in enumerate(zip([42,181,275,374,472,569],row)):txt(x,y+10.5,v,9.45,'white' if not j else teal if k==5 else navy,k==5 or not j,k>0)
    insight(605,'All four speakers improved on average.','The fused architecture returned 93 additional correct sentences across 9,975 paired predictions from 1,995 videos.')
    txt(33,676,'What changed between comparisons?',11.3,navy,True)
    txt(33,693,'Broader pair coverage alone raised exact accuracy from 70.69% to 71.50% for the same four-network ensemble.',9.5,muted)
    txt(33,707,'Fusion raised it to 72.43%. The 1.735-point total gain combines enrollment and model changes. The five draws',9.5,muted)
    txt(33,721,'reuse the same query videos. These results describe six-word GRID commands after labeled speaker enrollment.',9.5,muted)
    pdf.savefig(f);plt.close(f)

    start('Few-shot speaker adaptation','One shot is one labeled six-word video from the target speaker. At zero shots, we use the pretrained model alone.',3)
    with (base/'fewshot.csv').open() as inp: shots=list(csv.DictReader(inp))
    section(108,'How much does enrollment help?', 'The same 1,499 validation clips from three speakers were decoded with a GRID beam at every budget.')
    for x,co,marker,style,label in [(97,teal,'o','-','Adapter selected per budget'),(322,blue,'s','--','Single affine adapter, 50 training steps')]:
        ax.plot([x,x+24],[144,144],color=co,lw=1.6,ls=style)
        ax.plot(x+12,144,color=co,marker=marker,ms=4.5,mec=co,mfc=co if marker=='o' else 'white')
        txt(x+29,144,label,9,navy)
    for x,key,ttl,yt,limits in [(33,'exact','Exact sentence accuracy (%)',[40,50,60,70,80],(38,80)),(314,'wer','Word error rate (%)',[4,7,10,13,16],(3,16))]:
        txt(x,170,ttl,10.6,navy,True)
        chart=f.add_axes([(x+23)/612,(792-299)/792,233/612,114/792])
        for fld,co,m,ls in [('fixed_'+key,blue,'s','--'),(key,teal,'o','-')]:
            chart.plot(range(8),[float(z[fld]) for z in shots],color=co,lw=1.65,marker=m,ms=4.6,ls=ls,mfc='white' if m=='s' else co)
        chart.set(xlim=(-.24,7.27),ylim=limits,yticks=yt,xticks=range(8),xticklabels=[s['shots'] for s in shots])
        chart.tick_params(axis='both',length=0,pad=4,colors=muted,labelsize=8.7)
        chart.set_axisbelow(True);chart.grid(axis='y',lw=.68,color=line)
        for spine in chart.spines.values():spine.set_visible(False)
        chart.set_xlabel('Labeled clips per speaker',color=muted,fontsize=8.8,labelpad=4)
    section(355,'Adapter selected for each enrollment budget','Five draws per speaker at each positive budget. Each score gives equal weight to the three speakers.')
    rect(33,380,546,21,navy)
    for x,lab in zip([42,95,351,426,491,569],['Shots','Adapter configuration','Steps','Parameters','WER','Exact']):
        txt(x,391,lab,9.5,'white',True,x>95)
    for j,r in enumerate(shots):
        y=401+21*j;b=j==7
        rect(33,y,546,21,mint if b else grey if j%2==0 else 'white')
        vals=[r['shots'],r['adapter'],r['steps'],format(int(r['parameters']),','),r['wer']+'%',r['exact']+'%']
        for x,val in zip([42,95,351,426,491,569],vals):txt(x,y+10.5,val,9.55,teal if b else navy,b or x==569,x>95)
    insight(581,'Five clips raised exact accuracy by 14.59 percentage points over zero shots.','At 100 clips, the selected adapter reached 73.59% exact accuracy, compared with 66.28% for the fixed adapter.')
    txt(33,650,'How to interpret the curves',11.2,navy,True)
    for k,info in enumerate(['The base ResNet-18 and BiLSTM stayed frozen. For each budget, 100 separate tuning clips per validation speaker',
        'guided the choice of adapter and update count. The curves show the eight tested budgets at equal spacing.',
        'The final seven-network fusion was evaluated only at 100 shots. It reached 79.79% exact accuracy on validation',
        'and 72.43% on the repeated four-speaker benchmark. These fusion results use a different enrollment schedule.']):
        txt(33,669+14*k,info,9.5,muted)
    pdf.savefig(f);plt.close(f)

wb=Workbook();wb.remove(wb.active)
def sheet(tab,title,detail,data,notes,sp=False):
    sh=wb.create_sheet(tab)
    sh.sheet_view.showGridLines=False;sh.sheet_view.zoomScale=90
    widths=[19,16,16,16,16,16] if sp else [61,15,15,19,17]
    for k,w in enumerate(widths):sh.column_dimensions[get_column_letter(k+1)].width=w
    sh.sheet_properties.pageSetUpPr.fitToPage=True
    sh.page_setup.orientation='landscape';sh.page_setup.fitToWidth=1;sh.page_setup.fitToHeight=1
    sh.sheet_properties.tabColor=teal[1:] if 'Benchmark' in tab or sp else blue[1:]
    sh.page_margins=PageMargins(left=.3,right=.3,top=.35,bottom=.35,header=.1,footer=.1)
    def bar(r,value,fg,bg,size,h):
        sh.merge_cells(start_row=r,end_row=r,start_column=1,end_column=len(widths))
        z=sh.cell(r,1,value);z.font=Font(name='Calibri',size=size,color=fg.lstrip('#'),bold=r==1)
        z.fill=PatternFill('solid',fgColor=bg[1:]);z.alignment=Alignment(vertical='center',indent=1,wrap_text=True);sh.row_dimensions[r].height=h
    bar(1,title,'#ffffff',navy,16,33);bar(2,detail,teal,mint,11,35)
    headers=['Speaker','Fixed WER','Fused WER','Fixed exact','Fused exact','Gain (pp)'] if sp else ['Architecture or schedule','WER','CER','Exact accuracy','Sentence error']
    for j,v in enumerate(headers,1):
        c=sh.cell(4,j,v);c.font=Font(name='Calibri',bold=True,color='ffffff');c.fill=PatternFill('solid',fgColor=blue[1:]);c.alignment=Alignment(vertical='center',horizontal='center')
    sh.row_dimensions[4].height=25
    for i,row in enumerate(data,5):
        vals=[row[0]]+[x/100 for x in row[1:]]+[f'=(E{i}-D{i})*100' if sp else f'=1-D{i}']
        best=not sp and row[-1]==max(a[-1] for a in data)
        for j,val in enumerate(vals,1):
            c=sh.cell(i,j,val);c.font=Font(name='Calibri',size=11,bold=best or j==(6 if sp else 4),color=(teal if best or (sp and j==6) else navy)[1:])
            c.fill=PatternFill('solid',fgColor=(mint if best else grey if i%2 else '#ffffff')[1:])
            c.alignment=Alignment(vertical='center',horizontal='left' if j==1 else 'right',indent=1)
            if j>1:c.number_format='0.000%' if j!=6 else '+0.000;-0.000;0.000'
        sh.row_dimensions[i].height=23
    last=4+len(data);sh.freeze_panes='B5';sh.auto_filter.ref=f'A4:{get_column_letter(len(widths))}{last}'
    bar(last+2,notes,navy,grey,11,38)
    bar(last+3,'WER measures word errors. CER measures character errors. Exact accuracy requires all six words to match. Gains use percentage points (pp).',muted,grey,10,31)
sheet('Benchmark fusion','GRID  /  Fixed and tuned visual encoders','Repeated benchmark on four speakers. 1,995 queries, five draws, 100 labeled examples and the same pair-coverage sets for every row.',D,'All networks use a 3-D stem, ResNet-18 and BiLSTM. The fixed group has two adapters and two sequence updates. Fusion assigns equal weight to the two groups.')
sheet('Speakers','GRID  /  Paired speaker results','Benchmark speaker means across five enrollment draws. Fixed refers to four fixed-encoder networks and fused refers to the full seven-network ensemble.',F,'The same 1,995 query videos appear in every draw. Mean exact accuracy improved for all four speakers. The gain column uses unrounded values.',True)
sheet('Benchmark enrollment','GRID  /  Enrollment design','Fixed four-network architecture and four benchmark speakers. All schedules balance prepositions and letters individually. Each uses 100 clips per draw.',G,'The original, redistributed and coverage schedules represented 69.00, 81.55 and 97.25 distinct pairs on average. This sheet varies the schedule only.')
sheet('Benchmark fixed','GRID  /  Fixed visual encoder','Four speakers and 1,995 benchmark queries. Original balanced enrollment with 100 clips per draw, five draws per speaker and GRID beam decoding.',C,'The 3-D stem and ResNet-18 stay fixed. The final row averages logits from the first four networks before decoding.')
sheet('Validation fusion','GRID  /  Validation for architecture selection','Three speakers and 1,499 validation queries. Two matched coverage draws with 100 labels per speaker. All variants share the same base model.',E,'The specialists distinguish at from in. BN means batch normalization. This sheet was used to select the architecture and is separate from the four-speaker benchmark.')
sheet('Validation encoders','GRID  /  Frozen visual features','Three validation speakers and 1,499 queries. Five balanced draws and 100 labels per speaker. GRID beam decoding and a common residual adapter.',B,'The first three temporal encoders were freshly trained on the same frozen features. The last row uses an earlier jointly trained BiLSTM with its original visual encoder.')
sheet('Validation recurrent','GRID  /  GRU and BiLSTM without enrollment','Three speakers, 2,998 validation videos, greedy CTC decoding, no enrollment. Both models trained for 30 epochs.',A,'The GRU runs forward in time. The BiLSTM uses both directions and sees the complete clip. This evaluation uses a different query set from the personalized experiments.')
sh=wb.create_sheet('Few-shot adaptation')
sh.sheet_view.showGridLines=False
sh.sheet_view.zoomScale=90
sh.freeze_panes='C5'
sh.sheet_properties.tabColor=teal[1:]
sh.sheet_properties.pageSetUpPr.fitToPage=True
sh.page_setup.orientation='landscape';sh.page_setup.fitToWidth=1;sh.page_setup.fitToHeight=1
def merged(row,txt,fg,bg,h):
    sh.merge_cells(start_row=row,start_column=1,end_row=row,end_column=8)
    c=sh.cell(row,1,txt);c.font=Font(name='Calibri',bold=row==1,size=15 if row==1 else 11,color=fg[1:])
    c.alignment=Alignment(vertical='center',wrap_text=True,indent=1)
    c.fill=PatternFill('solid',fgColor=bg[1:]);sh.row_dimensions[row].height=h
merged(1,'GRID  /  Few-shot speaker adaptation','#ffffff',navy,34)
merged(2,'Validation on 1,499 videos from three speakers. One shot is one labeled clip. Each positive budget uses five draws per speaker. The backbone stays frozen.',teal,mint,34)
for i,w in enumerate([11,43,10,16,18,18,16,17],1):sh.column_dimensions[get_column_letter(i)].width=w
for idx,row in enumerate([['Shots','Selected adapter','Steps','Parameters','Selected WER','Selected exact','Fixed WER','Fixed exact']]+[[int(r['shots']),r['adapter'],int(r['steps']),int(r['parameters'])]+[float(r[k])/100 for k in ['wer','exact','fixed_wer','fixed_exact']] for r in shots],4):
    sh.row_dimensions[idx].height=24
    for j,v in enumerate(row,1):
        c=sh.cell(idx,j,v)
        c.font=Font(name='Calibri',size=10.5,bold=idx in (4,12) or j==6,color='FFFFFF' if idx==4 else navy[1:])
        c.fill=PatternFill('solid',fgColor=(blue if idx==4 else mint if idx==12 else grey if idx%2 else '#ffffff')[1:])
        c.alignment=Alignment(vertical='center',horizontal='left' if j==2 else 'center')
        if j>4:c.number_format='0.000%'
sh.auto_filter.ref='A4:H12'
merged(14,'The fixed comparison uses a single affine adapter. The selected configuration uses 100 additional tuning clips per speaker to choose the adapter and step count at each budget. These clips are separate from adaptation and query sets.',navy,grey,40)
merged(15,'The final seven-network ensemble was evaluated at 100 shots only. Its validation and benchmark results are on the fusion sheets.',teal,mint,30)
wb.save(out/'GRID_Architecture_Comparison.xlsx')
