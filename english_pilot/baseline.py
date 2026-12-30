"""Score the second session with the project's existing video-only CPU model."""
import csv
from pathlib import Path
import sys
from statistics import median

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from score_english import evaluate


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def check_pairs(items):
    pairs = {}
    for row in items:
        pairs.setdefault(row["pair"], []).append(row)
    if not pairs or len(set(r["video"] for r in items)) != len(items):
        raise ValueError("Use unique video paths and at least one prompt.")
    for label, rows in pairs.items():
        if (len(rows) != 2 or {r["mode"] for r in rows} != {"spoken", "mouthed"}
                or len({(r["reference"], r["task"]) for r in rows}) != 1):
            raise ValueError(f"Check the spoken and mouthed pair {label}")


def summarize(items, predictions):
    if len(items) != len(predictions):
        raise ValueError("Prediction count mismatch")
    groups = {}
    for r, p in zip(items, predictions):
        if r["reference"] != p["reference"] or (HERE/r["video"]).resolve() != Path(p["video"]).resolve():
            raise ValueError("Prediction order mismatch")
        groups.setdefault((r["task"], r["mode"]), []).append(p)
    for (task, mode), rows in sorted(groups.items()):
        total = sum(int(r["ref_words"]) for r in rows)
        times = [float(r["compute_seconds"]) for r in rows if r["compute_seconds"]]
        yield dict(task=task, mode=mode, clips=len(rows), ref_words=total,
                   wer_pct=round(100*sum(int(r["word_edits"]) for r in rows)/total, 3),
                   exact_pct=round(100*sum(int(r["exact"]) for r in rows)/len(rows), 3),
                   failures=sum(bool(r["error"]) for r in rows),
                   empty_including_failures=sum(not r["prediction"].strip() for r in rows),
                   median_success_compute_seconds=round(median(times), 3) if times else "")


def main():
    manifest = HERE/"session2.csv"
    items = read_rows(manifest)
    check_pairs(items)
    missing = [r["video"] for r in items if not (HERE/r["video"]).is_file()]
    if missing:
        raise SystemExit(f"Missing {len(missing)} session 2 files. First missing file: {missing[0]}")
    out = HERE/"cpu_results"
    evaluate(manifest, out)
    summary = list(summarize(items, read_rows(out/"english_predictions.csv")))
    with (out/"by_mode.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=summary[0])
        writer.writeheader()
        writer.writerows(summary)
    print("Use these separate results for the pilot")
    for row in summary:
        print(row)


if __name__ == "__main__":
    main()
