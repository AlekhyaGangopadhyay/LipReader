# GRID M15B study results

Run 958d3fe5b8411f95. Protocol dd68dd27af04a926. Original M1 and 100 enrollment clips per speaker per draw.
3 speakers, 1499 unique queries, 5 draws and 7495 predictions per method.
All arms use identical enrollment clips. The primary control is Beam50.

## Speaker means (%)

| Method | WER | CER | SER | Exact |
|---|---:|---:|---:|---:|
| Greedy50 | 5.223 | 2.904 | 26.845 | 73.155 |
| Beam50 | 4.654 | 2.249 | 24.751 | 75.249 |
| Risk | 4.726 | 2.320 | 25.112 | 74.888 |
| Sequence | 4.199 | 1.983 | 22.843 | 77.157 |
| Robust | 4.101 | 1.908 | 22.389 | 77.611 |
| Pair | 4.646 | 2.262 | 24.738 | 75.262 |
| Mean logits | 3.987 | 1.900 | 21.775 | 78.225 |
| M15B | 4.016 | 1.926 | 21.909 | 78.091 |

## M15B compared with Sequence

M15B fixed 324 incorrect predictions and broke 254 correct ones.
- Exact accuracy gain was +0.934 pp (conditional 95% interval +0.226 to +1.629).
- WER reduction was +0.182 pp (conditional 95% interval +0.042 to +0.318).

## M15B compared with Robust

M15B fixed 341 incorrect predictions and broke 305 correct ones.
- Exact accuracy gain was +0.480 pp (conditional 95% interval -0.241 to +1.214).
- WER reduction was +0.084 pp (conditional 95% interval -0.056 to +0.222).

## M15B compared with Risk

M15B fixed 388 incorrect predictions and broke 148 correct ones.
- Exact accuracy gain was +3.203 pp (conditional 95% interval +2.563 to +3.870).
- WER reduction was +0.709 pp (conditional 95% interval +0.581 to +0.838).

## M15B compared with Pair

M15B fixed 339 incorrect predictions and broke 127 correct ones.
- Exact accuracy gain was +2.829 pp (conditional 95% interval +2.228 to +3.470).
- WER reduction was +0.629 pp (conditional 95% interval +0.509 to +0.747).

## M15B compared with Mean logits

M15B fixed 46 incorrect predictions and broke 56 correct ones.
- Exact accuracy gain was -0.134 pp (conditional 95% interval -0.400 to +0.133).
- WER reduction was -0.029 pp (conditional 95% interval -0.080 to +0.022).

## M15B compared with Beam50

M15B fixed 372 incorrect predictions and broke 159 correct ones.
- Exact accuracy gain was +2.842 pp (conditional 95% interval +2.188 to +3.509).
- WER reduction was +0.638 pp (conditional 95% interval +0.509 to +0.763).

M15B reached both preset goals on this run — False.
Intervals condition on these speakers and enrollment draws. The resampling unit is the query clip within speaker.
CER includes spaces. All constrained methods use the GRID grammar.
Validation only.
The evaluation concerns six-word GRID commands with labeled speaker adaptation.