# GRID M17 study results

Run 511a162f63bde634. Protocol 9d5672bbe5b1c715. Original M1 and 100 enrollment clips per speaker per draw.
3 speakers, 1499 unique queries, 5 draws and 7495 predictions per method.
The enrollment budget is fixed at 100 labeled clips. The primary control is Mean logits with the original assignments.

## Speaker means (%)

| Method | WER | CER | SER | Exact |
|---|---:|---:|---:|---:|
| Mean logits | 3.987 | 1.900 | 21.775 | 78.225 |
| Redistributed | 3.852 | 1.833 | 20.828 | 79.172 |
| M17 | 3.769 | 1.792 | 20.614 | 79.386 |

## M17 compared with Mean logits

M17 fixed 636 incorrect predictions and broke 549 correct ones.
- Exact accuracy gain was +1.161 pp (conditional 95% interval +0.280 to +2.000).
- WER reduction was +0.218 pp (conditional 95% interval +0.062 to +0.378).

## M17 compared with Redistributed

M17 fixed 610 incorrect predictions and broke 594 correct ones.
- Exact accuracy gain was +0.214 pp (conditional 95% interval -0.654 to +1.134).
- WER reduction was +0.082 pp (conditional 95% interval -0.080 to +0.249).

M17 reached both preset goals on this run — False.
Intervals condition on these speakers and enrollment draws. The resampling unit is the query clip within speaker.
CER includes spaces. All constrained methods use the GRID grammar.
Validation only.
The evaluation concerns six-word GRID commands with labeled speaker adaptation.