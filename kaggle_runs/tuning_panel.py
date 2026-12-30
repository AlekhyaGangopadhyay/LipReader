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
