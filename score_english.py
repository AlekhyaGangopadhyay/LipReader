"""Score short English clips on CPU with optional references kept out of inference."""
import argparse
import csv
import json
import re
from pathlib import Path
from english_vsr import EnglishReader, MODELS

VIDEO_EXTENSIONS={".mp4",".avi",".mov",".mpg",".mkv",".webm"}


def words(text):
    return re.findall(r"[A-Z0-9]+(?:'[A-Z0-9]+)*",text.upper().replace("\u2019","'"))


def edits(ref,hyp):
    line=list(range(len(hyp)+1))
    for i,a in enumerate(ref,1):
        prev,line=line,[i]
        for j,b in enumerate(hyp,1):
            line.append(min(line[-1]+1,prev[j]+1,prev[j-1]+(a!=b)))
    return line[-1]


def entries(source):
    if source.is_file() and source.suffix.lower()==".csv":
        with source.open(encoding="utf-8-sig",newline="") as handle:
            for r in csv.DictReader(handle):
                file=Path(r["video"])
                if not file.is_absolute():
                    file=source.parent/file
                yield file,r.get("reference","") or ""
    elif source.is_dir():
        for file in sorted(source.iterdir()):
            if file.is_file() and file.suffix.lower() in VIDEO_EXTENSIONS:
                yield file,""
    elif source.is_file() and source.suffix.lower() in VIDEO_EXTENSIONS:
        yield source,""
    else:
        raise ValueError("Choose a single video, a folder of clips, or a CSV with video and reference columns.")


def evaluate(source,out,folder=MODELS):
    items=list(entries(source))
    if not items:
        raise ValueError("No short videos found in the selected folder.")
    out.mkdir(parents=True,exist_ok=True)
    rows=[]
    reader=EnglishReader(folder)
    try:
        with (out/"english_predictions.csv").open("w",encoding="utf8",newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=["video","reference","prediction","error","seconds",
                "compute_seconds","detection_rate","ref_words","word_edits","exact"])
            writer.writeheader()
            for i,(file,ref) in enumerate(items,1):
                row=dict(video=str(file),reference=ref,prediction="",error="")
                try:
                    result=reader.file(file)
                    row.update(prediction=result.text,seconds=round(result.seconds,3),
                               compute_seconds=round(result.compute,3),detection_rate=round(result.detection_rate,4))
                except (ValueError,OSError) as e:
                    row["error"]=str(e)
                # Include failures and blank predictions as empty outputs in the scored subset.
                a,b=words(ref),words(row["prediction"])
                if a:
                    row.update(ref_words=len(a),word_edits=edits(a,b),exact=int(a==b))
                rows.append(row)
                writer.writerow(row)
                stream.flush()
                print(f"{i}/{len(items)}",file.name,row["error"] or row["prediction"] or "(blank)",flush=True)
    finally:
        reader.close()
    labeled=[r for r in rows if "ref_words" in r]
    summary=dict(clips=len(rows),failed=sum(bool(r["error"]) for r in rows),
                 blank_without_error=sum(not r["error"] and not r["prediction"] for r in rows),
                 labeled=len(labeled))
    if labeled:
        summary.update(wer_pct=100*sum(r["word_edits"] for r in labeled)/sum(r["ref_words"] for r in labeled),
                       exact_pct=100*sum(r["exact"] for r in labeled)/len(labeled))
    (out/"english_metrics.json").write_text(json.dumps(summary,indent=2),encoding="utf8")
    print(summary)
    return summary


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("--out",type=Path,default=Path("english_results"))
    parser.add_argument("--models",type=Path,default=MODELS)
    args=parser.parse_args()
    evaluate(args.source,args.out,args.models)
