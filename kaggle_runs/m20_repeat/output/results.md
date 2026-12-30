# GRID M20 repeat results

Run c6c72833a9218ff7. Protocol c82adb94b5c9e862. Original M1 and 100 enrollment clips per speaker per draw.
4 speakers, 1995 unique queries, 5 draws and 9975 predictions per method.
All arms use identical M17 coverage clips. See the evaluation profile below. The primary control is M17.

## All clips, speaker means (%)

| Method | WER | CER | SER | Exact |
|---|---:|---:|---:|---:|
| M17 | 5.644 | 2.673 | 28.505 | 71.495 |
| Late tuning | 6.258 | 3.040 | 31.208 | 68.792 |
| Full tuning | 5.748 | 2.795 | 28.969 | 71.031 |
| Full BN | 5.708 | 2.768 | 28.741 | 71.259 |
| Tuned ensemble | 5.659 | 2.746 | 28.558 | 71.442 |
| M20 | 5.440 | 2.617 | 27.573 | 72.427 |

## All clips, M20 compared with M17

M20 fixed 333 incorrect predictions and broke 240 correct ones.
- Exact accuracy gain was +0.932 pp (conditional 95% interval +0.389 to +1.443).
- WER reduction was +0.204 pp (conditional 95% interval +0.094 to +0.309).

## All clips, M20 compared with Late tuning

M20 fixed 678 incorrect predictions and broke 316 correct ones.
- Exact accuracy gain was +3.635 pp (conditional 95% interval +2.894 to +4.377).
- WER reduction was +0.818 pp (conditional 95% interval +0.671 to +0.967).

## All clips, M20 compared with Full tuning

M20 fixed 524 incorrect predictions and broke 385 correct ones.
- Exact accuracy gain was +1.396 pp (conditional 95% interval +0.665 to +2.128).
- WER reduction was +0.308 pp (conditional 95% interval +0.165 to +0.448).

## All clips, M20 compared with Full BN

M20 fixed 526 incorrect predictions and broke 410 correct ones.
- Exact accuracy gain was +1.168 pp (conditional 95% interval +0.453 to +1.880).
- WER reduction was +0.268 pp (conditional 95% interval +0.120 to +0.412).

## All clips, M20 compared with Tuned ensemble

M20 fixed 408 incorrect predictions and broke 310 correct ones.
- Exact accuracy gain was +0.985 pp (conditional 95% interval +0.373 to +1.587).
- WER reduction was +0.219 pp (conditional 95% interval +0.099 to +0.338).

M20 reached both preset goals on this run — False.
Intervals condition on these speakers and enrollment draws. The resampling unit is the query clip within speaker.
Keep the separate weights directory and source archives for inference. CER includes spaces. All constrained methods use the GRID grammar.
The benchmark speakers have been evaluated previously.
The evaluation concerns six-word GRID commands with labeled speaker adaptation.