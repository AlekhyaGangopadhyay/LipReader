# GRID M20 validation results

Run 5f1804f9b708a03b. Protocol 5701b202739080f5. Original M1 and 100 enrollment clips per speaker per draw.
3 speakers, 1499 unique queries, 2 draws and 2998 predictions per method.
All arms use identical M17 coverage clips. All clips are validation data. The subset excludes the earlier pilot. The primary control is M17.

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
| Late tuning | 4.242 | 2.063 | 22.783 | 77.217 |
| Full tuning | 3.925 | 1.912 | 21.148 | 78.852 |
| Full BN | 3.741 | 1.848 | 20.481 | 79.519 |
| Tuned ensemble | 3.786 | 1.846 | 20.514 | 79.486 |
| M20 | 3.691 | 1.790 | 20.214 | 79.786 |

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
| Late tuning | 4.322 | 76.766 | 123 | 171 |
| Full tuning | 4.031 | 78.197 | 148 | 160 |
| Full BN | 3.793 | 79.229 | 174 | 160 |
| Tuned ensemble | 3.879 | 78.951 | 146 | 139 |
| M20 | 3.760 | 79.388 | 74 | 56 |

exact_gain_pp +0.715 (conditional 95% interval -0.237 to +1.629)

wer_reduction_pp +0.132 (conditional 95% interval -0.039 to +0.298)

## All clips, M20 compared with M17

M20 fixed 89 incorrect predictions and broke 60 correct ones.
- Exact accuracy gain was +0.968 pp (conditional 95% interval +0.133 to +1.768).
- WER reduction was +0.156 pp (conditional 95% interval +0.006 to +0.300).

## All clips, M20 compared with M18

M20 fixed 99 incorrect predictions and broke 58 correct ones.
- Exact accuracy gain was +1.368 pp (conditional 95% interval +0.534 to +2.235).
- WER reduction was +0.234 pp (conditional 95% interval +0.089 to +0.389).

## All clips, M20 compared with Letter only

M20 fixed 86 incorrect predictions and broke 62 correct ones.
- Exact accuracy gain was +0.801 pp (conditional 95% interval +0.000 to +1.635).
- WER reduction was +0.133 pp (conditional 95% interval -0.006 to +0.284).

## All clips, M20 compared with Source only

M20 fixed 117 incorrect predictions and broke 103 correct ones.
- Exact accuracy gain was +0.467 pp (conditional 95% interval -0.600 to +1.501).
- WER reduction was +0.056 pp (conditional 95% interval -0.128 to +0.239).

## All clips, M20 compared with Adapted only

M20 fixed 106 incorrect predictions and broke 89 correct ones.
- Exact accuracy gain was +0.567 pp (conditional 95% interval -0.400 to +1.535).
- WER reduction was +0.083 pp (conditional 95% interval -0.084 to +0.250).

## All clips, M20 compared with GRU only

M20 fixed 106 incorrect predictions and broke 85 correct ones.
- Exact accuracy gain was +0.701 pp (conditional 95% interval -0.300 to +1.635).
- WER reduction was +0.100 pp (conditional 95% interval -0.072 to +0.261).

## All clips, M20 compared with Two specialists

M20 fixed 99 incorrect predictions and broke 81 correct ones.
- Exact accuracy gain was +0.601 pp (conditional 95% interval -0.300 to +1.469).
- WER reduction was +0.078 pp (conditional 95% interval -0.083 to +0.234).

## All clips, M20 compared with Sequence ensemble

M20 fixed 84 incorrect predictions and broke 54 correct ones.
- Exact accuracy gain was +1.001 pp (conditional 95% interval +0.201 to +1.769).
- WER reduction was +0.183 pp (conditional 95% interval +0.045 to +0.328).

## All clips, M20 compared with Combined

M20 fixed 95 incorrect predictions and broke 79 correct ones.
- Exact accuracy gain was +0.534 pp (conditional 95% interval -0.367 to +1.435).
- WER reduction was +0.072 pp (conditional 95% interval -0.089 to +0.234).

## All clips, M20 compared with M19

M20 fixed 103 incorrect predictions and broke 91 correct ones.
- Exact accuracy gain was +0.400 pp (conditional 95% interval -0.533 to +1.335).
- WER reduction was +0.061 pp (conditional 95% interval -0.106 to +0.228).

## All clips, M20 compared with Late tuning

M20 fixed 164 incorrect predictions and broke 87 correct ones.
- Exact accuracy gain was +2.569 pp (conditional 95% interval +1.466 to +3.637).
- WER reduction was +0.550 pp (conditional 95% interval +0.350 to +0.756).

## All clips, M20 compared with Full tuning

M20 fixed 131 incorrect predictions and broke 103 correct ones.
- Exact accuracy gain was +0.934 pp (conditional 95% interval -0.133 to +2.001).
- WER reduction was +0.234 pp (conditional 95% interval +0.045 to +0.439).

## All clips, M20 compared with Full BN

M20 fixed 141 incorrect predictions and broke 133 correct ones.
- Exact accuracy gain was +0.267 pp (conditional 95% interval -0.967 to +1.501).
- WER reduction was +0.050 pp (conditional 95% interval -0.172 to +0.267).

## All clips, M20 compared with Tuned ensemble

M20 fixed 104 incorrect predictions and broke 95 correct ones.
- Exact accuracy gain was +0.300 pp (conditional 95% interval -0.668 to +1.299).
- WER reduction was +0.094 pp (conditional 95% interval -0.078 to +0.272).

M20 reached both preset goals on this run — False.
Intervals condition on these speakers and enrollment draws. The resampling unit is the query clip within speaker.
Keep the separate weights directory and source archives for inference. CER includes spaces. All constrained methods use the GRID grammar.
Validation only.
The evaluation concerns six-word GRID commands with labeled speaker adaptation.