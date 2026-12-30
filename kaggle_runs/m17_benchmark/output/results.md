# GRID M17 test results

Run 2aa83f749dcc4a6a. Protocol 9d5672bbe5b1c715. Original M1 and 100 enrollment clips per speaker per draw.
4 speakers, 1995 unique queries, 5 draws and 9975 predictions per method.
The enrollment budget is fixed at 100 labeled clips. The primary control is Mean logits with the original assignments.

## Speaker means (%)

| Method | WER | CER | SER | Exact |
|---|---:|---:|---:|---:|
| Mean logits | 5.776 | 2.728 | 29.308 | 70.692 |
| Redistributed | 5.779 | 2.753 | 28.977 | 71.023 |
| M17 | 5.644 | 2.673 | 28.505 | 71.495 |

## M17 compared with Mean logits

M17 fixed 960 incorrect predictions and broke 880 correct ones.
- Exact accuracy gain was +0.803 pp (conditional 95% interval +0.041 to +1.558).
- WER reduction was +0.132 pp (conditional 95% interval -0.012 to +0.279).

## M17 compared with Redistributed

M17 fixed 936 incorrect predictions and broke 889 correct ones.
- Exact accuracy gain was +0.473 pp (conditional 95% interval -0.268 to +1.195).
- WER reduction was +0.135 pp (conditional 95% interval -0.013 to +0.277).

M17 reached both preset goals on this run — False.
Intervals condition on these speakers and enrollment draws. The resampling unit is the query clip within speaker.
CER includes spaces. All constrained methods use the GRID grammar.
The benchmark speakers have been evaluated previously.
The evaluation concerns six-word GRID commands with labeled speaker adaptation.