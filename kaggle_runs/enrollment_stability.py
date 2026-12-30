"""Measure the dependence of sentence and word accuracy on the enrollment draw."""
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
import csv
from audit_m15b import ROOT, read_csv, reference, require


def save(name, rows):
    with (ROOT / name).open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def measure(folder, split):
    out = ROOT / folder / "output"
    records = read_csv(out / "predictions.csv")
    groups = defaultdict(list)
    support = defaultdict(set)
    for r in read_csv(out / "enrollment.csv"):
        support[r["speaker"],int(r["draw"])].add(r["video"])
    for r in records:
        require(r["ref"] == reference(r["video"]), "Wrong reference")
        groups[r["speaker"], r["video"]].append(r)
    draws = sorted({d for _,d in support})
    require(len(draws)==5 and all(len(v)==100 for v in support.values()),"Expected five 100-shot draws")
    for (sp,k), g in groups.items():
        require(sorted(int(r['draw']) for r in g)==draws,"Incomplete repeated-measures data")
        require(all(k not in support[sp,d] for d in draws),"Support overlap")
    speakers=sorted({sp for sp,k in groups})
    overlap=[]
    for sp in speakers:
        sets=[support[sp,d] for d in draws]
        pair_sizes=[len(a & b) for a,b in combinations(sets,2)]
        overlap.append(dict(split=split,speaker=sp,unique_enrollment=len(set.union(*sets)),
                in_all_draws=len(set.intersection(*sets)),min_shared=min(pair_sizes),
                mean_shared=sum(pair_sizes)/len(pair_sizes),max_shared=max(pair_sizes)))
    summary=[]
    for sp in speakers+["pooled"]:
        clips=[g for (who,k),g in groups.items() if sp in ("pooled",who)]
        for method in ["Beam50","Robust","Mean logits","M15B"]:
            for target, slot in [("sentence",None),("preposition",2),("letter",3)]:
                def get(s):
                    return s if slot is None else s.split()[slot]
                counts=Counter(sum(get(r["ref"])==get(r[method]) for r in g) for g in clips)
                variable=sum(counts[i] for i in range(1,5))
                errors=sum((5-i)*counts[i] for i in range(6))
                different=sum(i*(5-i)*counts[i] for i in range(6))
                require(counts[0]+variable+counts[5]==len(clips),"Incorrect sum")
                summary.append(dict(split=split,speaker=sp,method=method,target=target,
                    clips=len(clips),always_correct=counts[5],mixed=variable,never_correct=counts[0],
                    pairwise_outcome_change_pct=100*different/(len(clips)*10),
                    total_failed_predictions=errors,failures_on_mixed_clips=errors-5*counts[0],
                    **{f"correct_{i}_of_5":counts[i] for i in range(1,5)}))
    return summary,overlap


def main():
    stats=[];support=[]
    for folder,split in [("m15b_study","Validation"),("m15b_benchmark","Benchmark")]:
        summary,overlap=measure(folder,split)
        stats.extend(summary)
        support.extend(overlap)
    save("enrollment_stability.csv",stats)
    save("enrollment_overlap.csv",support)
    lines=["# How often does a change of enrollment clips change the outcome?","",
           "Each clip was scored five times, with a different 100-video enrollment set in each draw. "
           "This analysis counts each query video once. The same word or sentence is correct in all five draws, "
           "some draws, or none. Counts are pooled across speakers.","",
           "| Split | Method | Target | Always correct | Mixed | Never correct | Pairwise change |",
           "|---|---|---|---:|---:|---:|---:|"]
    for row in stats:
        if row["speaker"]!="pooled" or (row["method"]!="Mean logits" and row["target"]!="sentence"):
            continue
        lines.append("| {split} | {method} | {target} | {always_correct} | {mixed} | {never_correct} | {pairwise_outcome_change_pct:.2f}% |".format(**row))
    lines.extend(["","Pairwise change measures how often exactly one of two draws produced a correct answer, "
                  "averaged over all ten pairs per clip. An incorrect prediction changing into another incorrect prediction counts as unchanged.",
                  "","## Dependence between draws","",
                  "| Split | Speaker | Unique enrollment clips across draws | Shared per pair, min–max |",
                  "|---|---|---:|---:|"])
    for row in support:
        lines.append("| {split} | {speaker} | {unique_enrollment} | {min_shared}–{max_shared} |".format(**row))
    lines.extend(["","Enrollment samples overlap across draws. Each fitted reader uses only its own 100 clips. "
                  "These results include variability from optimization and changing enrollment data. "
                  "They do not isolate a causal effect of clip selection. They also do not measure the accuracy of an ensemble across draws.",
                  "","[Per-speaker results](kaggle_runs/enrollment_stability.csv) · [Enrollment overlap](kaggle_runs/enrollment_overlap.csv)"])
    (ROOT.parent/"GRID_enrollment_stability.md").write_text("\n".join(lines)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
