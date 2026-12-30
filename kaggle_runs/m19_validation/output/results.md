# GRID M19 validation results

Run b172d6f6d600e419. Protocol 4e160524d9453ea9. Original M1 and 100 enrollment clips per speaker per draw.
3 speakers, 1499 unique queries, 2 draws and 2998 predictions per method.
All arms use identical M17 coverage clips. The primary subset excludes the earlier pilot. The primary control is M17.

## All validation clips, speaker means (%)

| Method | WER | CER | SER | Exact |
|---|---:|---:|---:|---:|
| M17 | 3.847 | 1.817 | 21.182 | 78.818 |
| M18 | 3.925 | 1.862 | 21.582 | 78.418 |
| Letter only | 3.825 | 1.812 | 21.015 | 78.985 |
| Source only | 3.747 | 1.769 | 20.682 | 79.318 |
| Adapted only | 3.775 | 1.782 | 20.782 | 79.218 |
| GRU only | 3.792 | 1.790 | 20.915 | 79.085 |
| Two specialists | 3.769 | 1.779 | 20.815 | 79.185 |
| Sequence ensemble | 3.875 | 1.835 | 21.215 | 78.785 |
| Combined | 3.764 | 1.781 | 20.749 | 79.251 |
| M19 | 3.753 | 1.777 | 20.615 | 79.385 |

## Remaining validation clips, speaker means (%)

| Method | WER | Exact | Fixed | Broken |
|---|---:|---:|---:|---:|
| M17 | 3.892 | 78.673 | 0 | 0 |
| M18 | 3.965 | 78.196 | 49 | 61 |
| Letter only | 3.892 | 78.713 | 23 | 22 |
| Source only | 3.786 | 79.189 | 46 | 33 |
| Adapted only | 3.832 | 78.991 | 35 | 27 |
| GRU only | 3.839 | 78.871 | 48 | 43 |
| Two specialists | 3.799 | 79.109 | 36 | 25 |
| Sequence ensemble | 3.945 | 78.276 | 45 | 55 |
| Combined | 3.833 | 78.831 | 76 | 72 |
| M19 | 3.832 | 79.031 | 58 | 49 |

exact_gain_pp +0.358 (conditional 95% interval -0.475 to +1.153)

wer_reduction_pp +0.060 (conditional 95% interval -0.079 to +0.199)

## All clips, M19 compared with M17

M19 fixed 73 incorrect predictions and broke 56 correct ones.
- Exact accuracy gain was +0.567 pp (conditional 95% interval -0.200 to +1.301).
- WER reduction was +0.095 pp (conditional 95% interval -0.039 to +0.223).

## All clips, M19 compared with M18

M19 fixed 73 incorrect predictions and broke 44 correct ones.
- Exact accuracy gain was +0.968 pp (conditional 95% interval +0.200 to +1.736).
- WER reduction was +0.172 pp (conditional 95% interval +0.033 to +0.311).

## All clips, M19 compared with Letter only

M19 fixed 44 incorrect predictions and broke 32 correct ones.
- Exact accuracy gain was +0.400 pp (conditional 95% interval -0.200 to +1.001).
- WER reduction was +0.072 pp (conditional 95% interval -0.033 to +0.178).

## All clips, M19 compared with Source only

M19 fixed 59 incorrect predictions and broke 57 correct ones.
- Exact accuracy gain was +0.067 pp (conditional 95% interval -0.700 to +0.800).
- WER reduction was -0.006 pp (conditional 95% interval -0.133 to +0.117).

## All clips, M19 compared with Adapted only

M19 fixed 29 incorrect predictions and broke 24 correct ones.
- Exact accuracy gain was +0.167 pp (conditional 95% interval -0.300 to +0.634).
- WER reduction was +0.022 pp (conditional 95% interval -0.061 to +0.106).

## All clips, M19 compared with GRU only

M19 fixed 89 incorrect predictions and broke 80 correct ones.
- Exact accuracy gain was +0.300 pp (conditional 95% interval -0.633 to +1.201).
- WER reduction was +0.039 pp (conditional 95% interval -0.117 to +0.195).

## All clips, M19 compared with Two specialists

M19 fixed 62 incorrect predictions and broke 56 correct ones.
- Exact accuracy gain was +0.201 pp (conditional 95% interval -0.533 to +0.935).
- WER reduction was +0.017 pp (conditional 95% interval -0.106 to +0.145).

## All clips, M19 compared with Sequence ensemble

M19 fixed 94 incorrect predictions and broke 76 correct ones.
- Exact accuracy gain was +0.601 pp (conditional 95% interval -0.267 to +1.468).
- WER reduction was +0.122 pp (conditional 95% interval -0.033 to +0.278).

## All clips, M19 compared with Combined

M19 fixed 89 incorrect predictions and broke 85 correct ones.
- Exact accuracy gain was +0.134 pp (conditional 95% interval -0.767 to +1.034).
- WER reduction was +0.011 pp (conditional 95% interval -0.145 to +0.172).

M19 reached both preset goals on this run — False.
Intervals condition on these speakers and enrollment draws. The resampling unit is the query clip within speaker.
Keep M10 weights and the M17 and M18 ZIP files for inference. CER includes spaces. All constrained methods use the GRID grammar.
Validation only.
The evaluation concerns six-word GRID commands with labeled speaker adaptation.