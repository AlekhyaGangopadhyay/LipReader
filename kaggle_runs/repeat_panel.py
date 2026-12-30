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
<p>The validation comparison selected M20 before the repeat run. The training parameters, fusion weights and decoder were fixed. We refitted each model independently on the same 100 clips as M17 per speaker and draw, then scored the same 1,995 queries. This is the comparison to use for M20 on this four-speaker cohort.</p>
<h3>M20 against the enrollment coverage baseline</h3>
{table(["Speaker","M17 exact","M20 exact","Δ (pp)","M17 WER","M20 WER","Wins"],rows,["Mean"])}
<p class="note">Rates are percentages. A win means that M20 produced more exact sentences in that draw. The comparison included {ties} tied draws. Totals count draws, with repeated clips. They do not represent independent experiments.</p>
<div class="call"><b>Paired change.</b> Exact accuracy changed by {interval(pick(ic,metric="exact_gain_pp"))} points. The reduction in WER was {interval(pick(ic,metric="wer_reduction_pp"))} points. These 95% intervals condition on the same four speakers and five draws.</div>
<p>M20 corrected {pair["fixed"]} predictions and turned {pair["broken"]} previously correct predictions into errors. This gave a net change of {int(pair["net"]):+d} out of 9,975. Changes in correct words by position were {notes}.</p>
<h3>Secondary model comparisons</h3>
{table(["Method","WER %","CER %","Sentence error %","Exact %"],[[r["method"],num(r["wer"]),num(r["cer"]),num(r["ser"]),num(r["exact"])] for r in agg],["M20"])}
<p class="note">We report the prespecified M20 fusion regardless of the secondary rankings. The M17 model alone was evaluated earlier on this cohort. Validation and benchmark scores concern different people and draw counts. A future independent assessment should use a fresh speaker split.</p>
""")
    return n
if (ROOT/"m20_repeat"/"output"/"independent_audit.csv").is_file():
    repeat_score=repeat_page()
    pages[0]=pages[0].replace("A within-clip analysis suggests",f'The subsequent M20 fusion reached {num(repeat_score["exact"])}% exact and {num(repeat_score["wer"])}% WER on the repeat benchmark. A within-clip analysis suggests')
    pages[-2]=pages[-2].replace("The four-speaker repeat benchmark on page 1 evaluates M17 only among these newer designs.","The next page reports the separate four-speaker repeat evaluation of M20.")
