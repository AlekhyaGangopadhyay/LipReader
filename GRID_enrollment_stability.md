# How often does a change of enrollment clips change the outcome?

Each clip was scored five times, with a different 100-video enrollment set in each draw. This analysis counts each query video once. The same word or sentence is correct in all five draws, some draws, or none. Counts are pooled across speakers.

| Split | Method | Target | Always correct | Mixed | Never correct | Pairwise change |
|---|---|---|---:|---:|---:|---:|
| Validation | Beam50 | sentence | 768 | 647 | 84 | 21.36% |
| Validation | Robust | sentence | 824 | 590 | 85 | 19.35% |
| Validation | Mean logits | sentence | 860 | 549 | 90 | 18.00% |
| Validation | Mean logits | preposition | 1174 | 305 | 20 | 10.22% |
| Validation | Mean logits | letter | 1210 | 239 | 50 | 7.67% |
| Validation | M15B | sentence | 856 | 549 | 94 | 17.99% |
| Benchmark | Beam50 | sentence | 837 | 929 | 229 | 22.89% |
| Benchmark | Robust | sentence | 963 | 809 | 223 | 20.19% |
| Benchmark | Mean logits | sentence | 966 | 818 | 211 | 20.11% |
| Benchmark | Mean logits | preposition | 1395 | 514 | 86 | 12.78% |
| Benchmark | Mean logits | letter | 1439 | 470 | 86 | 11.32% |
| Benchmark | M15B | sentence | 962 | 821 | 212 | 20.18% |

Pairwise change measures how often exactly one of two draws produced a correct answer, averaged over all ten pairs per clip. An incorrect prediction changing into another incorrect prediction counts as unchanged.

## Dependence between draws

| Split | Speaker | Unique enrollment clips across draws | Shared per pair, min–max |
|---|---|---:|---:|
| Validation | s14 | 321 | 19–28 |
| Validation | s25 | 318 | 16–35 |
| Validation | s4 | 310 | 22–30 |
| Benchmark | s1 | 341 | 12–29 |
| Benchmark | s2 | 323 | 18–28 |
| Benchmark | s20 | 325 | 20–28 |
| Benchmark | s22 | 333 | 15–26 |

Enrollment samples overlap across draws. Each fitted reader uses only its own 100 clips. These results include variability from optimization and changing enrollment data. They do not isolate a causal effect of clip selection. They also do not measure the accuracy of an ensemble across draws.

[Per-speaker results](kaggle_runs/enrollment_stability.csv) · [Enrollment overlap](kaggle_runs/enrollment_overlap.csv)
