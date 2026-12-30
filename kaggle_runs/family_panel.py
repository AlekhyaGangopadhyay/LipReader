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
