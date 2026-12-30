# GRID M18 pilot results

Run 55b15151ff51bd87. Protocol a3cde6c09d94c313. Original M1 and 100 enrollment clips per speaker per draw.
3 speakers, 240 unique queries, 2 draws and 480 predictions per method.
All arms use identical M17 coverage clips. Reranked is a secondary analysis. The primary control is M17.

## Speaker means (%)

| Method | WER | CER | SER | Exact |
|---|---:|---:|---:|---:|
| Beam50 | 4.479 | 2.275 | 25.000 | 75.000 |
| Robust | 3.924 | 1.879 | 21.458 | 78.542 |
| M17 | 3.611 | 1.828 | 20.417 | 79.583 |
| Attention CTC | 4.271 | 2.098 | 22.708 | 77.292 |
| Attention contrast | 4.236 | 2.089 | 22.500 | 77.500 |
| CTC fusion | 3.750 | 1.938 | 20.417 | 79.583 |
| Reranked | 3.715 | 1.930 | 20.417 | 79.583 |
| M18 | 3.715 | 1.930 | 20.417 | 79.583 |

## M18 compared with Beam50

M18 fixed 40 incorrect predictions and broke 18 correct ones.
- Exact accuracy gain was +4.583 pp (conditional 95% interval +1.250 to +7.708).
- WER reduction was +0.764 pp (conditional 95% interval +0.174 to +1.354).

## M18 compared with Robust

M18 fixed 14 incorrect predictions and broke 9 correct ones.
- Exact accuracy gain was +1.042 pp (conditional 95% interval -1.250 to +3.125).
- WER reduction was +0.208 pp (conditional 95% interval -0.243 to +0.625).

## M18 compared with M17

M18 fixed 12 incorrect predictions and broke 12 correct ones.
- Exact accuracy gain was +0.000 pp (conditional 95% interval -1.875 to +1.875).
- WER reduction was -0.104 pp (conditional 95% interval -0.451 to +0.243).

## M18 compared with Attention CTC

M18 fixed 16 incorrect predictions and broke 5 correct ones.
- Exact accuracy gain was +2.292 pp (conditional 95% interval +0.208 to +4.583).
- WER reduction was +0.556 pp (conditional 95% interval +0.174 to +0.972).

## M18 compared with Attention contrast

M18 fixed 15 incorrect predictions and broke 5 correct ones.
- Exact accuracy gain was +2.083 pp (conditional 95% interval +0.208 to +4.167).
- WER reduction was +0.521 pp (conditional 95% interval +0.139 to +0.903).

## M18 compared with CTC fusion

M18 fixed 0 incorrect predictions and broke 0 correct ones.
- Exact accuracy gain was +0.000 pp (conditional 95% interval +0.000 to +0.000).
- WER reduction was +0.035 pp (conditional 95% interval +0.000 to +0.104).

## M18 compared with Reranked

M18 fixed 0 incorrect predictions and broke 0 correct ones.
- Exact accuracy gain was +0.000 pp (conditional 95% interval +0.000 to +0.000).
- WER reduction was +0.000 pp (conditional 95% interval +0.000 to +0.000).

M18 reached both preset goals on this run — False.
Intervals condition on these speakers and enrollment draws. The resampling unit is the query clip within speaker.
Keep M10 weights and the source M17 ZIP for inference. CER includes spaces. All constrained methods use the GRID grammar.
Validation only.
The evaluation concerns six-word GRID commands with labeled speaker adaptation.