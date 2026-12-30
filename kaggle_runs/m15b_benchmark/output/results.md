# GRID M15B test results

Run 9e76a0fb4e0ab030. Protocol dd68dd27af04a926. Original M1 and 100 enrollment clips per speaker per draw.
4 speakers, 1995 unique queries, 5 draws and 9975 predictions per method.
All arms use identical enrollment clips. The primary control is Beam50.

## Speaker means (%)

| Method | WER | CER | SER | Exact |
|---|---:|---:|---:|---:|
| Greedy50 | 7.409 | 3.973 | 35.307 | 64.693 |
| Beam50 | 6.642 | 3.134 | 33.020 | 66.980 |
| Risk | 6.668 | 3.149 | 32.779 | 67.221 |
| Sequence | 6.069 | 2.880 | 30.594 | 69.406 |
| Robust | 5.942 | 2.808 | 29.971 | 70.029 |
| Pair | 6.632 | 3.149 | 32.879 | 67.121 |
| Mean logits | 5.776 | 2.728 | 29.308 | 70.692 |
| M15B | 5.818 | 2.770 | 29.449 | 70.551 |

## M15B compared with Sequence

M15B fixed 505 incorrect predictions and broke 391 correct ones.
- Exact accuracy gain was +1.145 pp (conditional 95% interval +0.512 to +1.767).
- WER reduction was +0.251 pp (conditional 95% interval +0.111 to +0.389).

## M15B compared with Robust

M15B fixed 517 incorrect predictions and broke 465 correct ones.
- Exact accuracy gain was +0.522 pp (conditional 95% interval -0.190 to +1.194).
- WER reduction was +0.124 pp (conditional 95% interval -0.028 to +0.271).

## M15B compared with Risk

M15B fixed 580 incorrect predictions and broke 248 correct ones.
- Exact accuracy gain was +3.330 pp (conditional 95% interval +2.717 to +3.941).
- WER reduction was +0.851 pp (conditional 95% interval +0.722 to +0.976).

## M15B compared with Pair

M15B fixed 550 incorrect predictions and broke 208 correct ones.
- Exact accuracy gain was +3.430 pp (conditional 95% interval +2.840 to +4.032).
- WER reduction was +0.814 pp (conditional 95% interval +0.692 to +0.943).

## M15B compared with Mean logits

M15B fixed 71 incorrect predictions and broke 85 correct ones.
- Exact accuracy gain was -0.141 pp (conditional 95% interval -0.392 to +0.109).
- WER reduction was -0.042 pp (conditional 95% interval -0.096 to +0.016).

## M15B compared with Beam50

M15B fixed 599 incorrect predictions and broke 243 correct ones.
- Exact accuracy gain was +3.571 pp (conditional 95% interval +2.919 to +4.243).
- WER reduction was +0.824 pp (conditional 95% interval +0.697 to +0.953).

M15B reached both preset goals on this run — False.
Intervals condition on these speakers and enrollment draws. The resampling unit is the query clip within speaker.
CER includes spaces. All constrained methods use the GRID grammar.
The benchmark speakers have been evaluated previously.
The evaluation concerns six-word GRID commands with labeled speaker adaptation.