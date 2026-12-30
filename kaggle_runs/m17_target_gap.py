"""Validation-only error budget for GRID. Oracle cases use references, never deploy them."""
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "m17_study" / "output"
SLOTS = ["Command", "Color", "Preposition", "Letter", "Digit", "Ending"]


def read(name):
    with (SOURCE / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main():
    config = json.loads((SOURCE / "config.json").read_text())
    assert config["profile"] == "study"
    rows = read("predictions.csv")
    groups = defaultdict(list)
    by_clip = defaultdict(dict)
    errors, singles, confusions = Counter(), Counter(), Counter()
    for r in rows:
        ref, pred = r["ref"].split(), r["M17"].split()
        assert len(ref) == len(pred) == 6
        wrong = {i for i in range(6) if ref[i] != pred[i]}
        swap = {ref[2], pred[2]} == {"at", "in"}
        errors.update(wrong)
        if len(wrong) == 1:
            singles.update(wrong)
            i = next(iter(wrong))
            confusions[i, tuple(sorted([ref[i], pred[i]]))] += 1
        groups[r["speaker"]].append((wrong, swap))
        clip = by_clip[r["video"]]
        assert r["draw"] not in clip
        clip[r["draw"]] = not wrong
    assert all(len(c) == config["draws"] for c in by_clip.values())
    assert set(groups) == {"s14", "s25", "s4"}
    stability = Counter(sum(c.values()) for c in by_clip.values())

    def score(ignore, correct_swaps=False):
        scores = []
        for cases in groups.values():
            counts = [len(err - ignore - ({2} if swap and correct_swaps else set()))
                      for err, swap in cases]
            scores.append((100 * counts.count(0) / len(counts), 100 * mean(counts) / 6))
        return tuple(map(mean, zip(*scores)))

    exact, wer = score(set())
    reported = next(r for r in read("macro.csv") if r["method"] == "M17")
    assert abs(exact - float(reported["exact"])) < 1e-7
    assert abs(wer - float(reported["wer"])) < 1e-7
    n = len(rows)
    target, limit = config["target_exact"], config["target_wer_strict"]
    wrong = sum(not ok for c in by_clip.values() for ok in c.values())
    lines = [
        "# M17 validation error budget", "",
        f"With {config['shots']} labeled clips per speaker per draw, M17 scored "
        f"**{exact:.3f}% exact** and **{wer:.3f}% WER**. The study targets are at least "
        f"{target:g}% exact and below {limit:g}% WER. The remaining gaps are "
        f"{target-exact:.3f} and {wer-limit:.3f} percentage points, respectively.", "",
        f"Rates give each speaker equal weight. Counts pool {n:,} predictions from "
        f"{len(by_clip):,} clips over {config['draws']} enrollment draws. "
        "Repeated predictions on the same clip are correlated.", "",
        f"Of {wrong:,} failed predictions, {sum(singles.values()):,} "
        f"({100*sum(singles.values())/wrong:.1f}%) missed one word. "
        f"{stability[0]} clips failed every draw, {stability[config['draws']]} succeeded every draw "
        f"and {len(by_clip)-stability[0]-stability[config['draws']]} had mixed outcomes.", "",
        "| Slot | All word errors | Only error in sentence |",
        "|---|---:|---:|",
        *[f"| {name} | {errors[i]} | {singles[i]} |" for i, name in enumerate(SLOTS)], "",
        "## Most frequent single mistakes in failed sentences", "",
        "| Word pair in either direction | Slot | Count |", "|---|---|---:|",
        *[f"| {a} / {b} | {SLOTS[i]} | {count} |"
          for (i, (a, b)), count in confusions.most_common(8)], "",
        "## Hypothetical ceilings using the correct answers", "",
        "Each row replaces every listed mistake with the reference and leaves all other predictions unchanged. "
        "These are diagnostic bounds only. They cannot be reported as model performance.", "",
        "| Perfect correction | Exact | WER |", "|---|---:|---:|"
    ]
    for name, remove, swaps in [("None (measured)", set(), False), ("at / in", set(), True),
                                ("Prepositions", {2}, False), ("Letters", {3}, False),
                                ("Prepositions and letters", {2, 3}, False)]:
        e, w = score(remove, swaps)
        lines.append(f"| {name} | {e:.3f}% | {w:.3f}% |")
    lines.extend(["", "## Variation by speaker", "",
                  "| Speaker | Failed predictions | at / in swaps | Letter errors |",
                  "|---|---:|---:|---:|"])
    for speaker, cases in sorted(groups.items()):
        failures = sum(bool(err) for err, _ in cases)
        swaps = sum(swap for _, swap in cases)
        letters = sum(3 in err for err, _ in cases)
        lines.append(f"| {speaker} | {failures} | {swaps} | {letters} |")
    lines.extend(["", "The last two columns can overlap. Each includes mistakes in multi-error predictions.",
        "", "## Next validation experiment", "",
        "Keep M17 enrollment clips and queries fixed. Compare the frozen M17 reader with a local visual "
        "adapter trained with CTC, then repeat with a loss penalizing competing preposition and letter "
        "sequences. Use identical initial weights, augmentation, training steps and decoding for the two new branches. "
        "Measure each reader alone and fused with M17. Train with enrollment labels only.", "",
        "Report paired gains and losses per speaker and draw, including errors introduced outside the targeted slots. "
        "Use all queries. Reserve a fresh speaker split with a retrained backbone for independent confirmation. "
        "The existing repeat benchmark has already been used in previous experiments.", "",
        "Source files are in [the validation output](kaggle_runs/m17_study/output/). "
        "Regenerate with `python kaggle_runs/m17_target_gap.py`.", ""])
    (ROOT.parent / "M17_target_gap.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
