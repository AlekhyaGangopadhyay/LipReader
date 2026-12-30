"""Build printable research notes from audited GRID runs. No service credentials needed."""
from pathlib import Path
from statistics import mean
import csv,html,json,math,sys
ROOT=Path(__file__).resolve().parent
HOME=ROOT.parent
def read(run,name):
    with (ROOT/run/"output"/(name+".csv")).open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def pick(rows,**values):return next(r for r in rows if all(r[k]==v for k,v in values.items()))
def num(x):return f"{float(x):.2f}"
def sign(x):return f"{float(x):+.2f}".replace("-","−")
def interval(r):return sign(r["estimate"])+" ["+sign(r["conditional_low"])+", "+sign(r["conditional_high"])+"]"
def table(header,rows,highlight=()):
    h="<table><thead><tr>"+"".join("<th>"+str(x)+"</th>" for x in header)+"</tr></thead><tbody>"
    for row in rows:
        h+=('<tr class="accent">' if row[0] in highlight else "<tr>")+"".join("<td>"+str(x)+"</td>" for x in row)+"</tr>"
    return h+"</tbody></table>"
style="""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Enrollment coverage and sentence recognition on GRID</title>
<style>
@page{size:A4;margin:0}
*{box-sizing:border-box}body{margin:0;background:#e8eff0;color:#182e3d;font:10.65pt/1.45 'Segoe UI',Arial,sans-serif;font-variant-numeric:tabular-nums}
section{width:210mm;min-height:297mm;padding:15mm 17mm 19mm;position:relative;background:white;margin:18px auto;break-after:page}
section:last-of-type{break-after:auto}
header,footer{display:flex;justify-content:space-between;color:#426070;letter-spacing:1.35px;font-weight:650;font-size:8pt}
header{padding-bottom:9px;border-bottom:2px solid #006e68;margin-bottom:19px}footer{position:absolute;bottom:11mm;left:17mm;right:17mm;border-top:1px solid #aac3cb;padding-top:7px}
h1,h2{font:normal 26pt/1.09 Georgia,serif;letter-spacing:-.5px;color:#122f42;margin:0 0 13px}h1{font-size:29pt}
h3{font-size:12.5pt;color:#086c65;margin:17px 0 5px}p{margin:6px 0 10px}
a{color:#006d70}b{font-weight:650}table{border-collapse:collapse;width:100%;font-size:9.8pt;margin:10px 0 8px}
th,td{text-align:right;padding:5px 7px;border-bottom:1px solid #d6e3e5}th{background:#14394b;color:white;font-weight:600}
td:first-child,th:first-child{text-align:left}.accent{background:#e2f4ee;font-weight:650;color:#045b52}
.note{font-size:9pt;color:#485f70;line-height:1.4}
.call{border-left:4px solid #087e72;background:#eef7f5;padding:11px 14px;margin:14px 0}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:22px}
svg{font-family:'Segoe UI',Arial;font-size:13px;width:100%;display:block}
.refs p{font-size:9.1pt;padding-left:18px;text-indent:-18px}
@media print{body{background:white;print-color-adjust:exact;-webkit-print-color-adjust:exact}section{margin:0}}
@media screen and (max-width:800px){section{width:100%;padding:5vw 4vw 18mm;overflow-x:auto}table{font-size:9pt}footer{left:4vw;right:4vw}.grid{display:block}}
</style><body>"""
pages=[]
def page(title,body):
    pages.append(f'<section><header><span>VISUAL SPEECH  /  GRID</span><span>{title.upper()}</span></header>{body}<footer><span>RESEARCH DRAFT  ·  CLOSED VOCABULARY</span><span>{len(pages)+1:02d}</span></footer></section>')
val="m17_study";test="m17_benchmark";new="m19_validation"
def scores(run):
    a=read(run,"macro")
    b=read(run,"designs")
    return [[title,f"{mean(float(r['coverage']) for r in b if r['design']==design):.1f}",*[num(pick(a,method=m)[k]) for k in ("wer","cer","exact")]]
        for title,design,m in [("Original","original","Mean logits"),("Redistributed","redistribute","Redistributed"),("Coverage","cover","M17")]]
summary=table(["Enrollment design","Pairs","WER %","CER %","Exact %"],scores(test),["Coverage"])
page("Research question",f"""
<h1>Enrollment coverage and model fusion for personalized GRID lipreading</h1>
<p class="note">A paired study of silent video, speaker adaptation and exact sentence recognition</p>
<h3>Abstract</h3>
<p>When speakers record five minutes of commands for a visual speech recognizer, the choice of prompts determines which word combinations the model sees. We study whether covering combinations of the third and fourth words improves recognition of a complete command. We compare three enrollment schedules while keeping 100 labeled clips and the frequency of every preposition and letter fixed within each draw.</p>
<p>On a previously evaluated four-speaker benchmark, mean exact accuracy increased from 70.69% to 71.50%. The paired change was +0.80 percentage points, with a conditional 95% interval of +0.04 to +1.56. The corresponding reduction in word error rate (WER) was 0.13 points, with an interval spanning zero. The difference from a control that redistributed the same recordings was also uncertain. A within-clip analysis suggests that context coverage matters most for the words <i>at</i> and <i>in</i>.</p>
<h3>Four-speaker repeat benchmark</h3>
{summary}
<p class="note">Pairs is the mean number of distinct preposition–letter combinations per 100 prompts. Scores are means over speakers. All methods use the same six-word grammar. CER counts spaces.</p>
<div class="call"><b>Why sentence accuracy matters.</b> The coverage model missed 2,843 sentence predictions across five draws. Of those, 2,386 missed a single word. Correcting a lone error determines whether the full instruction is usable.</div>
<h3>Scope and contribution</h3>
<p>GRID has 51 words distributed across six positions. The example “bin blue at a two now” combines a command, color, preposition, letter, digit and ending. The proposed contribution is an evaluation of how prompt coverage affects recognition at a fixed recording budget. The study measures performance for enrolled speakers on recorded GRID commands. Unrestricted English, continuous streaming and webcam performance require separate experiments.</p>
""")
page("Study design","""
<h2>Holding the recording budget fixed</h2>
<p>The base reader uses a 26-speaker training partition. Validation uses S14, S25 and S4. The repeat benchmark uses S1, S2, S20 and S22. These later speakers are disjoint from the base training partition. Each supplies labeled adaptation clips, so this is a personalized recognition protocol.</p>
<h3>One hundred prompts per draw</h3>
<p>Each prompt includes one of four prepositions and one of 25 spoken letters. Every draw has 25 examples of each preposition and four of each letter. Different assignments can satisfy both quotas while leaving many of the 100 possible pairs absent.</p>
<p><b>Original.</b> Use the existing five balanced enrollment lists per speaker. This is the original four-model ensemble, labeled “Mean logits” in the output files.</p>
<p><b>Redistributed.</b> Reassign recordings across five draws while preserving how often every individual clip appears in total. This control tests the effect of changing which recordings appear together.</p>
<p><b>Coverage (M17).</b> Use minimum-cost flow over prepositions and letters. Penalize repeated pairs first, then reuse of the same clip across draws. Choose only from the union of the original enrollment lists. Each model fits on exactly one draw. The scheduler knows eligible prompt identities in advance. It does not use query scores or labels.</p>
<div class="call">The coverage design changes some recording frequencies across draws. The redistributed control preserves total exposure. The gap between these controls limits what the study can attribute to pair coverage alone.</div>
<h3>Recognition and evaluation</h3>
<p>A 3D convolution and ResNet-18 encode 75 grayscale mouth frames of 48 × 96 pixels. The model projects features into a two-layer bidirectional LSTM. It predicts whole words with connectionist temporal classification (CTC). The ensemble averages the logits of two small adaptation models and two sequence models, then decodes with a width-eight GRID beam.</p>
<p>Exact accuracy requires all six words in order. WER divides word edits by reference words. Within each speaker we average over enrollment draws, then weight speakers equally. The unit of resampling is a unique query clip. We average its paired differences over draws before bootstrapping within each speaker.</p>
<p class="note">The enrollment experiment uses 1,499 validation clips and 1,995 benchmark clips. Five draws produce 7,495 and 9,975 predictions per model. Repeated predictions are correlated. Intervals use 3,000 resamples and condition on the observed speakers and draws.</p>""")
def exposure_fig():
    rows=[]
    for group,label in [("at-in","at / in"),("by-with","by / with"),("all","All pairs")]:
        for run,split,color in [(val,"Validation","#077c71"),(test,"Benchmark","#345584")]:
            r=pick(read(run,"within_clip_exposure"),group=group,metric="exact")
            rows.append((label,split,color,r))
    xt=lambda t:208+(float(t)+3)*16
    svg='<svg viewBox="0 0 660 234" role="img" aria-label="Within-clip gain associated with pair coverage and conditional intervals">'
    for tick in [0,5,10,15]:
        x=xt(tick)
        svg+=f'<line x1="{x}" y1="6" x2="{x}" y2="205" stroke="{"#608491" if tick==0 else "#d9e6e7"}"/><text x="{x}" y="224" text-anchor="middle" fill="#455e70">{tick}</text>'
    for j,(label,split,col,r) in enumerate(rows):
        y=20+j*33
        a,b,x=[xt(r[k]) for k in ("low","high","gain")]
        svg+=f'<g fill="{col}"><text x="4" y="{y+4}">{label}</text><text x="88" y="{y+4}">{split}</text><path d="M{a} {y} H{b} M{a} {y-5}v10 M{b} {y-5}v10" stroke="{col}" stroke-width="2"/><circle cx="{x}" cy="{y}" r="5"/><text x="655" y="{y+4}" text-anchor="end">{sign(r["gain"])} pp</text></g>'
    return svg+'</svg>'
page("Enrollment analysis",f"""
<h2>Context coverage and recognition</h2>
<p>For each query we examined whether its true preposition–letter pair appeared in each original enrollment draw. We included only queries observed with the pair both present and absent. For each clip we subtracted mean exact accuracy when absent from mean exact accuracy when present, then averaged within and across speakers.</p>
<h3>Difference in exact accuracy, percentage points</h3>
{exposure_fig()}
<p class="note">Points show speaker means. Whiskers are conditional 95% intervals from 4,000 within-speaker clip resamples. The analysis includes 1,107 validation clips and 1,506 benchmark clips with both exposure conditions. The reference pair was used only for retrospective analysis.</p>
<p>For the 759 benchmark clips containing <i>at</i> or <i>in</i> with both exposure conditions, exact accuracy was 52.41% without coverage and 64.32% with coverage. The difference was +11.92 points [9.33, 14.48]. Other enrollment recordings also change across draws, so this association cannot identify a causal effect.</p>
<h3>How much does changing the schedule help?</h3>
{table(["M17 compared with","Validation Δ exact","Benchmark Δ exact"],[[a,interval(pick(read(val,"all_comparisons"),control=m,metric="exact_gain_pp")),interval(pick(read(test,"all_comparisons"),control=m,metric="exact_gain_pp"))] for a,m in [("Original","Mean logits"),("Redistributed","Redistributed")]])}
<p class="note">Differences in percentage points with conditional 95% intervals. Positive values favor M17.</p>
<p>Under redistribution, benchmark clips gaining coverage improved by 5.47 points on average. Clips losing coverage fell by 5.90 points. Other changes in the support sets and the restriction to clips with a given transition can affect these comparisons. Improvements in one group can coexist with a small overall change.</p>""")
t=read(test,"speaker_means")
sp=[]
for speaker in ["s1","s2","s20","s22"]:
    a,b=[pick(t,speaker=speaker,method=m) for m in ["Mean logits","M17"]]
    sp.append([speaker.upper(),num(a["exact"]),num(b["exact"]),sign(float(b["exact"])-float(a["exact"])),num(b["wer"])])
page("Error analysis",f"""
<h2>What still goes wrong?</h2>
<h3>Repeat benchmark by speaker</h3>
{table(["Speaker","Original exact %","M17 exact %","Δ exact (pp)","M17 WER %"],sp)}
<p>All four speaker means improved. The range between speakers remained large, from 63.08% to 79.56% exact. Across all draws M17 fixed 960 incorrect predictions and changed 880 correct predictions into errors. The change in correct count was 80 across 9,975 predictions.</p>
<h3>Word errors by position</h3>
{table(["Position","Original errors","M17 errors","Errors removed"],[[r["slot"],r["errors"],(after:=pick(read(test,"slot_errors"),method="M17",slot=r["slot"]))["errors"],str(int(r["errors"])-int(after["errors"]))] for r in read(test,"slot_errors") if r["method"]=="Mean logits"],["Preposition","Letter"])}
<p>Prepositions and letters account for 2,898 of 3,377 M17 word errors (85.82%). The model swapped <i>at</i> and <i>in</i> 1,237 times. These counts motivate a classifier that looks directly at the mouth movement near the preposition.</p>
<h3>Why try a separate classifier?</h3>
<p>The M18 pilot used low-rank changes to visual filters, local temporal attention and a loss that contrasted the target sentence with competing prepositions and letters. On 240 validation clips scored twice, M18 and M17 each recognized 382 of 480 predictions exactly. M18 reduced letter errors from 40 to 36 but increased preposition errors from 40 to 46.</p>
<div class="call">Replacing only the fourth word after examining the pilot improved the count to 386. This observation motivated the letter rule. The next experiment separates these 240 clips from the remaining 1,259 validation clips.</div>
""")
def new_page():
    rows=read(new,"audited_results")
    bounds=read(new,"subset_intervals")
    count=sum(not r["error"] for r in read(new,"source_clips"))
    names={"M17":"M17 reference","M18":"M18 full reader","Letter only":"M18 letter only","Source only":"3D CNN, source only",
        "Adapted only":"3D CNN, adapted","GRU only":"BiGRU, adapted","Two specialists":"CNN + BiGRU",
        "Sequence ensemble":"BiLSTM ensemble","Combined":"Ensemble + CNN + BiGRU","M19":"M19, CNN + letter"}
    lines=[]
    for m,name in names.items():
        x,y=[pick(rows,subset=g,method=m) for g in ["remaining","all"]]
        lines.append([name,num(x["macro_exact"]),num(x["macro_wer"]),x["fixed"]+" / "+x["broken"],num(y["macro_exact"]),num(y["macro_wer"])])
    chosen=max((r for r in rows if r["subset"]=="remaining"),key=lambda r:(float(r["macro_exact"]),-float(r["macro_wer"])))
    page("Specialist models",f"""
<h2>Do local visual cues help?</h2>
<p>M1 locates the frame with the highest total preposition probability. A 3D CNN reads 19 frames from a 23-frame window using normalized intensity and motion. A separate bidirectional GRU reads frozen visual embeddings. The source set retains {count:,} of 3,900 planned clips from the training speakers. Each specialist then trains for 32 updates using equal numbers of source clips and personal examples sampled from the 50 relevant enrollment clips.</p>
<p>For predictions of <i>at</i> or <i>in</i>, the binary rule adds 0.75 times the specialist log odds to the CTC log probability ratio of the two complete candidate sentences. M19 pairs this adapted CNN rule with the M18 letter. The BiLSTM ensemble averages M17 logits with the mean of two independently trained recurrent readers.</p>
<h3>Two draws per validation clip</h3>
{table(["Method","Exact¹","WER¹","Fixed / lost¹","Exact²","WER²"],lines,["M17 reference","M19, CNN + letter"])}
<p class="note">¹ Remaining 1,259 clips after excluding the earlier pilot. Fixed and lost count pooled predictions relative to M17. ² All 1,499 clips, including the pilot. All rates are percentages averaged over the three speakers.</p>
<h3>Primary comparison on the remaining clips</h3>
<p>Compared with M17, M19 changed exact accuracy by {interval(pick(bounds,subset="remaining",metric="exact_gain_pp"))} points. The WER reduction was {interval(pick(bounds,subset="remaining",metric="wer_reduction_pp"))} points. Brackets give conditional 95% intervals.</p>
<div class="call">The highest observed exact score on this subset was {num(chosen["macro_exact"])}% for <b>{names[chosen["method"]]}</b>. This is a descriptive ranking of ten methods. Model selection across variants requires separate confirmation.</div>
<p class="note">S14, S25 and S4 have been used for validation throughout. The remaining clips evaluate transfer beyond the pilot within those same speakers. M19 was evaluated on the validation speakers only.</p>""")
if (ROOT/new/"output"/"audited_results.csv").is_file():new_page()
def family_page():
    rows=[r for r in read(new,"family_intervals") if r["subset"]=="remaining"]
    methods=list(dict.fromkeys(r["method"] for r in rows))
    def fig(metric,title):
        stats=[pick(rows,metric=metric,method=m) for m in methods]
        width=max(0.01,max(abs(float(x[k])) for x in stats for k in ["family_low","family_high"]))
        xt=lambda t:333+float(t)*156/width
        svg=f'<svg viewBox="0 0 660 246" role="img" aria-label="{title}"><text x="0" y="16" fill="#123c51" font-weight="600">{title} (pp)</text><path d="M333 23V221" stroke="#678090" stroke-dasharray="4 3"/>'
        for j,r in enumerate(stats):
            a,b,x=map(xt,[r["family_low"],r["family_high"],r["estimate"]])
            col="#087568" if r["method"]=="M19" else "#36547a"
            y=36+22*j
            svg+=f'<g fill="{col}"><text x="0" y="{y+4}">{r["method"]}</text><path d="M{a} {y}H{b} M{a} {y-4}v8 M{b} {y-4}v8" stroke="{col}" stroke-width="1.6"/><circle cx="{x}" cy="{y}" r="4"/><text text-anchor="end" x="658" y="{y+4}">{sign(r["estimate"])} [{sign(r["family_low"])}, {sign(r["family_high"])}]</text></g>'
        return svg+'<text x="333" y="239" text-anchor="middle">0</text></svg>'
    favorable=[x["method"] for x in rows if x["metric"]=="exact_gain" and float(x["family_low"])>0]
    claim="Methods with a positive lower bound for exact accuracy include "+", ".join(favorable)+"." if favorable else "No exact accuracy contrast has a lower bound above zero after this adjustment."
    page("Sensitivity analysis",f"""
<h2>Changes relative to M17</h2>
<p>Each dot is the speaker-mean change on the remaining 1,259 clips. Positive values favor the candidate on both scales. Lines show approximate simultaneous 95% intervals across the nine comparisons and two outcomes on this subset.</p>
{fig("exact_gain","Exact sentence accuracy gain")}
{fig("wer_reduction","Word error rate reduction")}
<div class="call">{claim} All intervals condition on the three observed speakers and the two enrollment draws.</div>
<p class="note">For each speaker, average the two paired effects per query and resample clips with replacement 5,000 times. Use identical resamples for all methods. Compute the maximum absolute centered deviation across the 18 estimates after scaling by their bootstrap standard errors. The 95th percentile gives a common multiplier for each standard error. This adjustment covers this comparison family only. It does not adjust for previous development decisions.</p>""")
if (ROOT/new/"output"/"family_intervals.csv").is_file():family_page()

def tuning_page():
    tag="m20_validation"
    stats=[r for r in read(tag,"audited_results") if r["subset"]=="all"]
    family=[r for r in read(tag,"family_intervals") if r["subset"]=="all"]
    comparisons=read(tag,"conditional_intervals")
    rows=[]
    for m in ["M17","M19","Late tuning","Full tuning","Full BN","Tuned ensemble","M20"]:
        r=pick(stats,method=m)
        if m=="M17":bounds="Reference"
        else:
            t=pick(family,method=m,metric="exact_gain")
            bounds=f'{sign(t["estimate"])} [{sign(t["family_low"])}, {sign(t["family_high"])}]'
        rows.append([m,num(r["macro_exact"]),num(r["macro_wer"]),r["fixed"]+" / "+r["broken"],bounds])
    top=max(stats,key=lambda r:(float(r["macro_exact"]),-float(r["macro_wer"])))
    bestwer=min(stats,key=lambda r:float(r["macro_wer"]))
    trace=read(tag,"tuning_trace")
    skips=sum(int(r["skips"]) for r in trace)
    sp=read(tag,"scores_by_speaker")
    def line(who):
        return [who.upper()]+[num(pick(sp,subset="all",method=m,speaker=who)["exact"]) for m in ["M17","M19","Full tuning","Full BN","M20"]]
    page("Matched fine-tuning",f"""
<h2>Does updating more layers help?</h2>
<p>We reused the same 2,998 predictions per earlier method and the same 2,064 cached clips for three additional adaptation trials per speaker and draw. Each trial started from M1, used all 100 enrollment clips and ran for 12 epochs with AdamW. We matched translations, mirroring and temporal masks. The final model averages weights from epochs 7 to 12. The optimizer skipped {skips} of 2,160 scheduled updates.</p>
<p><b>Late tuning</b> updates the last residual stage and sequence model. <b>Full tuning</b> updates every parameter. Both keep the batch normalization statistics fixed. <b>Full BN</b> updates those statistics too. The tuned ensemble averages the three logits. M20 mixes that ensemble equally with M17.</p>
<h3>Full validation set, two draws</h3>
{table(["Method","Exact %","WER %","Fixed / lost","Δ exact, pp [95%]"],rows,["M17","M20"])}
<p class="note">Counts are relative to M17. The bounds use the simultaneous procedure on the previous page, expanded to 28 contrasts across all 15 methods on the full validation set. The follow-up was motivated by the limited gains in the earlier comparisons. All results here are exploratory.</p>
<h3>Exact accuracy by validation speaker (%)</h3>
{table(["Speaker","M17","M19","Full tuning","Full BN","M20"],[line(x) for x in ("s14","s25","s4")])}
<div class="call">Across all 15 methods, the highest observed sentence accuracy was <b>{num(top["macro_exact"])}%</b> ({top["method"]}). The lowest observed WER was <b>{num(bestwer["macro_wer"])}%</b> ({bestwer["method"]}). Model selection on these observations may overestimate performance on new speakers.</div>
<p class="note">“Source only” describes the preposition classifier. Its underlying M17 reader still uses speaker enrollment. The four-speaker repeat benchmark on page 1 evaluates M17 only among these newer designs.</p>""")
if (ROOT/"m20_validation"/"output"/"family_intervals.csv").is_file():tuning_page()

def repeat_page():
    run="m20_repeat"
    agg=read(run,"macro")
    tests=read(run,"speaker_diagnostics")
    draws=read(run,"audited_by_draw")
    ic=read(run,"conditional_intervals")
    rows=[]
    wins=ties=0
    for sp in ["s1","s2","s20","s22"]:
        a,b=[pick(tests,speaker=sp,method=m) for m in ["M17","M20"]]
        count=0
        for d in "12345":
            x,y=[int(pick(draws,speaker=sp,draw=d,method=m)["correct"]) for m in ["M17","M20"]]
            count+=int(y>x);ties+=int(y==x)
        wins+=count
        rows.append([sp.upper(),num(a["exact"]),num(b["exact"]),sign(float(b["exact"])-float(a["exact"])),num(a["wer"]),num(b["wer"]),str(count)+"/5"])
    pair=pick(read(run,"paired"),control="M17")
    n=pick(agg,method="M20")
    base=pick(agg,method="M17")
    rows.append(["Mean",num(base["exact"]),num(n["exact"]),sign(float(n["exact"])-float(base["exact"])),num(base["wer"]),num(n["wer"]),str(wins)+"/20"])
    slots=read(run,"slot_transitions")
    notes=", ".join(r["slot"].lower()+" "+format(int(r["net"]),"+d") for r in slots if r["control"]=="M17")
    page("Repeat evaluation",f"""
<h2>Does the validation choice transfer?</h2>
<p>The validation comparison selected M20 before the repeat run. The training parameters, fusion weights and decoder were fixed. We refitted each model independently on the same 100 clips as M17 per speaker and draw, then scored the same 1,995 queries. </p>
<h3>M20 against the enrollment coverage baseline</h3>
{table(["Speaker","M17 exact","M20 exact","Δ (pp)","M17 WER","M20 WER","Wins"],rows,["Mean"])}
<p class="note">Rates are percentages. A win means that M20 produced more exact sentences in that draw. The comparison included {ties} tied draws. Totals count draws, with repeated clips. They do not represent independent experiments.</p>
<div class="call"><b>Paired change.</b> Exact accuracy changed by {interval(pick(ic,metric="exact_gain_pp"))} points. The reduction in WER was {interval(pick(ic,metric="wer_reduction_pp"))} points. These 95% intervals condition on the same four speakers and five draws.</div>
<p>M20 corrected {pair["fixed"]} predictions and turned {pair["broken"]} previously correct predictions into errors. This gave a net change of {int(pair["net"]):+d} out of 9,975. Changes in correct words by position were {notes}.</p>
<h3>Secondary model comparisons</h3>
{table(["Method","WER %","CER %","Sentence error %","Exact %"],[[r["method"],num(r["wer"]),num(r["cer"]),num(r["ser"]),num(r["exact"])] for r in agg],["M20"])}
<p class="note">We report the prespecified M20 fusion regardless of the secondary rankings. The four speakers have appeared in earlier evaluations. Validation and benchmark scores concern different people and draw counts. A future independent assessment should use a fresh speaker split.</p>
""")
    return n
if (ROOT/"m20_repeat"/"output"/"independent_audit.csv").is_file():
    repeat_score=repeat_page()
    pages[0]=pages[0].replace("A within-clip analysis suggests",f'The subsequent M20 fusion reached {num(repeat_score["exact"])}% exact and {num(repeat_score["wer"])}% WER on the repeat benchmark. A within-clip analysis suggests')
    full=read("m20_repeat","paired_vs_original")
    a,b=[pick(full,control="Mean logits",metric=m) for m in ("exact_gain","wer_reduction")]
    pages[-1]=pages[-1].replace("<h3>Secondary model comparisons",f"""<p><b>Both changes together.</b> Against the original enrollment and ensemble, M20 improved exact accuracy by {sign(a['estimate'])} points [{num(a['lower'])}, {num(a['upper'])}] and reduced WER by {num(b['estimate'])} points [{num(b['lower'])}, {num(b['upper'])}]. This combines scheduling and fusion effects (4,000 paired clip resamples within speakers).</p><h3>Secondary model comparisons""")
    pages[-2]=pages[-2].replace("The four-speaker repeat benchmark on page 1 evaluates M17 only among these newer designs.","The next page reports the separate four-speaker repeat evaluation of M20.")

page("Discussion and sources","""
<h2>How the findings compare with prior work</h2>
<p>The lipreading literature distinguishes overlapping speakers, unseen speakers and speaker adaptation. LipNet [1] established a sentence-level visual recognition baseline. Its word accuracy does not state the fraction of complete commands predicted correctly. The closer comparisons for this study use five minutes of labeled adaptation data per target speaker.</p>
<h3>Published GRID results at five minutes per speaker</h3>
<table><thead><tr><th>Source</th><th>Method</th><th>WER</th></tr></thead>
<tbody><tr><td>Kim et al. [2], Table 5</td><td>Combined prompts</td><td>3.80%</td></tr>
<tr><td>He et al. [3], Table 2</td><td>Spatial and temporal adaptation</td><td>2.73%</td></tr>
<tr><td>He et al. [3], Table 2</td><td>Full fine-tuning</td><td>2.51%</td></tr>
<tr class="accent"><td>Current repeat benchmark</td><td>M17 coverage</td><td>5.64%</td></tr></tbody></table>
<p class="note">All rows concern S1, S2, S20 and S22. Training speaker counts, cropping, base models, decoding and support selection differ. Published WER cannot be converted to exact sentence accuracy without the error distribution.</p>
<h3>Interpretation</h3>
<p>The observed association between pair exposure and recognition justifies studying which sentences to request from a new speaker. The scheduling experiment shows a modest gain over the original design. Its advantage over redistribution remains uncertain. M20 gained exact matches for every benchmark speaker relative to M17. Letter errors fell by 90, while color errors rose by 14. The seven-reader fusion costs additional computation and remains above the published WERs in this table.</p>
<p>Only four previously evaluated speakers contribute to the benchmark. The cohort influenced later exploratory work. A stronger confirmation would freeze the approach before changing the speaker split, retrain the backbone without the new evaluation speakers and evaluate full fine-tuning on that same fresh split. Randomized prompt assignments with identical aggregate exposure would help distinguish context effects from variation in recording quality.</p>
<h3>References</h3>
<div class="refs">
<p>[1] Assael, Y. M., Shillingford, B., Whiteson, S. and de Freitas, N. <a href="https://arxiv.org/pdf/1611.01599">LipNet&#58; End-to-End Sentence-Level Lipreading</a>. arXiv 1611.01599.</p>
<p>[2] Kim, M., Kim, H. and Ro, Y. M. <a href="https://arxiv.org/pdf/2302.08102">Prompt Tuning of Deep Neural Networks for Speaker-adaptive Visual Speech Recognition</a>. Section 4.1.1 and Table 5 of arXiv 2302.08102.</p>
<p>[3] He, Y., Yang, L., Wang, H., Zhu, Y. and Wang, S. <a href="https://magiclabsjtu.github.io/publication/conference/2024-icassp-heyi-speaker-adaptive-lipreading-via/2024-icassp-heyi-speaker-adaptive-lipreading-via.pdf">Speaker-Adaptive Lipreading via Spatio-Temporal Information Learning</a>. ICASSP 2024, Section 3 and Table 2.</p></div>
""")
if "repeat_score" in globals():
    pages[-1]=pages[-1].replace('</tbody>',f'<tr class="accent"><td>Current repeat benchmark</td><td>M20 fusion</td><td>{num(repeat_score["wer"])}%</td></tr></tbody>',1)
(HOME/"GRID_research_findings.html").write_text(style+"".join(pages)+"</body></html>",encoding="utf8")
print("Pages",len(pages))
