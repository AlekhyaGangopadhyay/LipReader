"""Rebuild an offline GRID report from independently checked Kaggle outputs."""
from collections import defaultdict
from pathlib import Path
import base64
import csv
import random
import statistics
import sys
from audit_m15b import ROOT, METHODS, read_csv, run


def compare(rows, seed=155, repeats=3000):
    # Greedy can have arbitrary length. The two methods compared here obey the GRID grammar.
    units = defaultdict(lambda: defaultdict(list))
    for r in rows:
        ref = r["ref"].split()
        a, b = r["Beam50"].split(), r["Mean logits"].split()
        gain = 100 * (int(b == ref) - int(a == ref))
        saved = sum((x != t) - (y != t) for x, y, t in zip(a, b, ref))
        units[r["speaker"]][r["video"]].append((gain, saved*100/6))
    rng = random.Random(seed)
    stats = [[0.]*repeats for _ in range(2)]
    for clips in units.values():
        points = [tuple(map(statistics.mean, zip(*x))) for x in clips.values()]
        denominator = len(points)*len(units)
        for i in range(repeats):
            sample = rng.choices(points, k=len(points))
            sx, sy = zip(*sample)
            stats[0][i] += sum(sx)/denominator
            stats[1][i] += sum(sy)/denominator
    return [(sorted(samples)[74], sorted(samples)[2924]) for samples in stats]


def table(header, rows):
    head = "".join(f"<th>{x}</th>" for x in header)
    body = "".join("<tr>"+"".join(f"<td>{x}</td>" for x in row)+"</tr>" for row in rows)
    return f"<div class='scroll'><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>"


def section(folder):
    run(folder)
    out = ROOT/folder/"output"
    validation = folder.endswith("study")
    title = "Validation" if validation else "Repeat benchmark"
    audit = {r["method"]: r for r in read_csv(out/"independent_audit.csv")}
    rows = read_csv(out/"predictions.csv")
    scores = {m: (float(r["macro_exact"]), float(r["macro_wer"])) for m,r in audit.items()}
    speakers = sorted(set(r["speaker"] for r in rows), key=lambda s:int(s[1:]))
    base, selected = scores["Beam50"], scores["Mean logits"]
    diff = [selected[0]-base[0], base[1]-selected[1]]
    intervals = compare(rows)
    fixed = sum(r["Mean logits"]==r["ref"] and r["Beam50"]!=r["ref"] for r in rows)
    broken = sum(r["Mean logits"]!=r["ref"] and r["Beam50"]==r["ref"] for r in rows)
    archive = next(out.glob("*.zip"))
    is_hit = selected[0] >= 85 and selected[1] < 2.7
    study_name = title+" · "+", ".join(s.upper() for s in speakers)
    parts = [f"""<section><h2>{study_name}</h2>
        <p>{len(set(r['video'] for r in rows)):,} unique videos across {len(speakers)} speakers.
        Each method produced {len(rows):,} predictions across five draws.</p>
        <div class="metrics">
        <div><b>{selected[0]:.2f}%</b>Mean logits · exact</div>
        <div><b>{selected[1]:.2f}%</b>Mean logits · WER</div>
        <div><b>{fixed-broken:+,}</b>Net correct vs Beam50</div></div>
        <p>Mean logits fixed {fixed} incorrect predictions and lost {broken} correct predictions.
        It {'met' if is_hit else 'missed'} the combined goal of at least 85% exact and below 2.7% WER.</p>
        <h3>Speaker means and pooled counts</h3>"""]
    ordered = sorted(METHODS, key=lambda m:(-scores[m][0],scores[m][1]))
    parts.append(table(["Method","Exact %","WER %","Sentence error %","Correct","Word edits"],
        [[m, f"{scores[m][0]:.3f}",f"{scores[m][1]:.3f}",f"{100-scores[m][0]:.3f}",
          audit[m]["correct"],audit[m]["edits"]] for m in ordered]))
    parts.append("<h3>Mean logits compared with Beam50</h3>")
    effect = [[label,f"{x:+.3f}", f"{lo:+.3f} to {hi:+.3f}"]
              for label,x,(lo,hi) in zip(["Exact gain","WER reduction"],diff,intervals)]
    parts.append(table(["Metric","Change (pp)","Conditional 95% interval (pp)"],effect))
    with (out/"mean_logits_comparison.csv").open("w",encoding="utf8",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["metric","estimate_pp","interval_pp"])
        writer.writerows(effect)
    by = {(r["speaker"],r["method"]):r for r in read_csv(out/"speaker_means.csv")}
    parts.append(table(["Speaker","Baseline exact %","Mean logits exact %","Gain (pp)","Mean logits WER %"],
        [[sp.upper(),f"{float(by[sp,'Beam50']['exact']):.2f}",f"{float(by[sp,'Mean logits']['exact']):.2f}",
          f"{float(by[sp,'Mean logits']['exact'])-float(by[sp,'Beam50']['exact']):+.2f}",
          f"{float(by[sp,'Mean logits']['wer']):.2f}"] for sp in speakers]))
    if validation:
        subset = audit["Mean logits"]
        parts.append(f"""<p>Excluding the 240 pilot videos, Mean logits scored
          {float(subset['outside_pilot_exact']):.2f}% exact and {float(subset['outside_pilot_wer']):.2f}% WER.
          These clips share speakers with the pilot.</p>""")
    slots = [r for r in read_csv(out/"slot_errors.csv") if r["method"]=="Mean logits"]
    total = sum(int(r["errors"]) for r in slots)
    hard = sum(int(r["errors"]) for r in slots if r["slot"] in ["Preposition","Letter"])
    parts.append(f"<h3>Where Mean logits missed words</h3><p>Letters and prepositions accounted for {hard:,} of {total:,} word edits ({100*hard/total:.1f}%).</p>")
    for row in sorted(slots,key=lambda r:-int(r["errors"])):
        parts.append(f"""<div class='bar'><span>{row['slot']}</span>
            <div><i style="width:{100*int(row['errors'])/total:.1f}%"></i></div>
            <strong>{row['errors']}</strong></div>""")
    parts.append("<small>Bar length is the share of all word errors.</small>")
    for name, caption in [("03_rates","Method comparison"),("07_paired_changes","M15B effects by speaker and draw"),
                          ("05_preposition","Preposition errors"),("06_letter","Letter errors")]:
        encoded=base64.b64encode((out/(name+".png")).read_bytes()).decode()
        parts.append(f"<details><summary>{caption}</summary><img src='data:image/png;base64,{encoded}' alt='{caption}'></details>")
    parts.append(f"""<p><a href='kaggle_runs/{folder}/output/{archive.name}'>Kaggle archive</a>
       · <a href='kaggle_runs/{folder}/output/independent_audit.csv'>Verified metrics</a>
       · <a href='kaggle_runs/{folder}/output/predictions.csv'>Predictions</a></p></section>""")
    return "\n".join(parts)


if __name__ == "__main__":
    sections = [section(name) for name in sys.argv[1:]]
    html = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <title>GRID · M15B research results</title><style>
    *{box-sizing:border-box}body{font:16px/1.6 system-ui;color:#153449;margin:0;background:#f3f6f7}
    main{max-width:990px;margin:auto;padding:3vw}h1,h2,h3{line-height:1.2}h1{font-size:2.2rem}h3{margin-top:2rem}
    section{background:white;padding:3vw;margin:2rem 0;border-top:5px solid #10786b}small,a,summary{color:#08685f}
    .metrics{display:flex;gap:1rem;flex-wrap:wrap;margin:2rem 0}.metrics div{flex:1;min-width:160px;background:#e8f4f0;padding:1rem}
    b{display:block;font-size:2rem;line-height:1.3}.scroll{overflow:auto}table{width:100%;border-collapse:collapse;margin:1rem 0}
    td,th{text-align:right;white-space:nowrap;padding:.5rem;border-bottom:1px solid #dae4e8;font-variant-numeric:tabular-nums}
    th{background:#193b51;color:white}td:first-child,th:first-child{text-align:left}
    .bar{display:grid;align-items:center;grid-template-columns:112px 1fr 50px;gap:1rem;margin:.4rem 0}
    .bar div{background:#edf3f5}.bar i{display:block;height:14px;background:#077b70}.bar strong{text-align:right}
    details{padding:.6rem 0;border-bottom:1px solid #dae4e8}summary{cursor:pointer}img{max-width:100%}
    </style><main><small>VISUAL SPEECH RECOGNITION &nbsp; / &nbsp; GRID CORPUS</small>
    <h1>Adapting a lip reader to a new speaker</h1>
    <p>Each speaker supplies 100 labeled enrollment clips per draw. The task is to recover all six words of a silent GRID command.
    Every prediction must match the full reference to count as an exact sentence. Rates give equal weight to each speaker.</p>
    <p>Beam50 adapts the frozen M1 reader with a small speaker module. Risk adds a sentence objective.
    Sequence fine-tunes the projection, bidirectional LSTM and word classifier. Robust also masks selected channels and frames during enrollment.
    Mean logits averages the four readers' frame scores before beam search. M15B averages word probabilities conditional on GRID grammar.</p>
    <p>M15B versus Beam50 was the planned comparison. Mean logits ranked first in validation and is the validation-selected candidate.
    The validation choice is exploratory. Query predictions do not participate in fitting.</p>"""
    html += "".join(sections)
    html += """<h2>Interpretation and limitations</h2>
    <p>Each video is evaluated under five enrollment draws. Intervals average the five paired differences per clip and resample
    clips within each speaker 3,000 times. They are conditional on these speakers and draws. They cannot establish population-level
    gains on new speakers. Absolute counts include all draws.</p>
    <p>The corpus limits the vocabulary to 51 words in six positions. The benchmark speakers have appeared in earlier project evaluations.
    The validation decoder emitted MPEG warnings. Frame count and motion checks passed, but compression artifacts may remain.
    Open-vocabulary speech and webcam performance require separate evaluations.</p></main></html>"""
    (ROOT.parent/"M15B_results.html").write_text(html, encoding="utf-8")
