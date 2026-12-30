"""Independent verification of speaker splits, enrollment and reported GRID scores."""
import base64
import ast
import csv
import json
import statistics
import sys
import zlib
from pathlib import Path
from collections import Counter, defaultdict


ROOT = Path(__file__).resolve().parent
SLOTS = ["bin lay place set".split(), "blue green red white".split(),
         "at by in with".split(), list("abcdefghijklmnopqrstuvxyz"),
         "zero one two three four five six seven eight nine".split(),
         "again now please soon".split()]
KEYS = ["blps", "bgrw", "abiw", "abcdefghijklmnopqrstuvxyz", "z123456789", "anps"]
METHODS = ["Greedy50", "Beam50", "Risk", "Sequence", "Robust", "Pair", "Mean logits", "M15B"]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def reference(path):
    code = Path(path).stem
    require(len(code) == 6, "Expected six positions")
    return " ".join(words[key.index(c)] for c, key, words in zip(code, KEYS, SLOTS))


def distance(ref, hyp):
    previous = list(range(len(hyp)+1))
    for i, a in enumerate(ref, 1):
        current = [i]
        for j, b in enumerate(hyp, 1):
            current.append(min(previous[j]+1, current[j-1]+1, previous[j-1]+(a != b)))
        previous = current
    return previous[-1]


def score(rows, method):
    hits = sum(row[method] == row["ref"] for row in rows)
    edits = sum(distance(row["ref"].split(), row[method].split()) for row in rows)
    return dict(n=len(rows), correct=hits, edits=edits, exact=100*hits/len(rows), wer=100*edits/(6*len(rows)))


def run(folder):
    work = ROOT / folder
    out = work / "output"
    notebook = json.loads((work / "M15B_GRID_Kaggle.ipynb").read_text(encoding="utf-8"))
    # Parse the embedded immutable split without executing any notebook code.
    code = "".join(notebook["cells"][5]["source"])
    data = max((n.value for n in ast.walk(ast.parse(code)) if isinstance(n, ast.Constant)
                and isinstance(n.value, str)), key=len)
    splits = json.loads(zlib.decompress(base64.b64decode(data)))
    cfg = json.loads((out / "config.json").read_text())
    profile = cfg["profile"]
    group = "test" if profile == "test" else "val"
    draws = 2 if profile == "pilot" else 5
    limit = 80 if profile == "pilot" else None
    data = splits[group]
    train = {v for clips in splits["train"].values() for v in clips}
    expected = set()
    support = defaultdict(set)
    keys = defaultdict(set)
    for sp, meta in data.items():
        for d in range(1, draws+1):
            expected.update((sp, d, f"{sp}_processed/{v}.mpg") for v in meta["query"][:limit])
            support[sp, d] = set(meta["plans"][d-1]["balanced"])
    enrollment = read_csv(out / "enrollment.csv")
    for row in enrollment:
        sp, d = row["speaker"], int(row["draw"])
        require(row["ref"] == reference(row["video"]) and row["video"].startswith(sp+"_processed/"),
                "Bad support label or speaker")
        keys[sp, d].add(Path(row["video"]).stem)
    require(keys == support and len(enrollment) == 100*len(support), "Enrollment mismatch")
    rows = read_csv(out / "predictions.csv")
    actual = {(r["speaker"], int(r["draw"]), r["video"]) for r in rows}
    require(expected == actual and len(actual) == len(rows), "Query mismatch")
    by_speaker = defaultdict(list)
    by_extra = defaultdict(list)
    outcomes = Counter()
    for row in rows:
        sp, k = row["speaker"], Path(row["video"]).stem
        require(row["ref"] == reference(row["video"]), "Invalid reference")
        require(k not in train and k not in keys[sp, int(row["draw"])] and k not in data[sp]["tune"],
                "Train, support or calibration overlap")
        by_speaker[sp].append(row)
        if k not in data[sp]["query"][:80]:
            by_extra[sp].append(row)
        for method in METHODS[1:]:
            pred = row[method].split()
            require(len(pred) == 6 and all(w in slot for w, slot in zip(pred, SLOTS)), "Invalid GRID output")
        a, b = (row[m] == row["ref"] for m in ("Beam50", "M15B"))
        outcomes["fixed" if b and not a else "broken" if a and not b else "unchanged_status"] += 1
    macro = {r["method"]: r for r in read_csv(out / "macro.csv")}
    verified = []
    for method in METHODS:
        result = score(rows, method)
        for part, grouped in [("macro", by_speaker), ("outside_pilot", by_extra)]:
            if not grouped:
                continue
            scores = [score(subset, method) for subset in grouped.values()]
            for metric in ("exact", "wer"):
                value = statistics.mean(s[metric] for s in scores)
                result[part+"_"+metric] = value
                if part == "macro":
                    require(abs(float(macro[method][metric])-value) < 1e-7, "Macro discrepancy")
        verified.append(dict(method=method, **result))
    with (out / "independent_audit.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(verified[0]))
        writer.writeheader()
        writer.writerows(verified)
    print(profile, len(rows), "paired rows", len({r["video"] for r in rows}), "unique clips")
    print("M15B vs Beam50", dict(outcomes))
    for row in sorted(verified, key=lambda r: (-r["macro_exact"], r["macro_wer"])):
        print(f"{row['method']:14} exact {row['macro_exact']:.3f}%   WER {row['macro_wer']:.3f}%")


if __name__ == "__main__":
    for name in sys.argv[1:]:
        run(name)
