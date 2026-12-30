# M17 validation error budget

With 100 labeled clips per speaker per draw, M17 scored **79.386% exact** and **3.769% WER**. The study targets are at least 85% exact and below 2.7% WER. The remaining gaps are 5.614 and 1.069 percentage points, respectively.

Rates give each speaker equal weight. Counts pool 7,495 predictions from 1,499 clips over 5 enrollment draws. Repeated predictions on the same clip are correlated.

Of 1,545 failed predictions, 1,407 (91.1%) missed one word. 90 clips failed every draw, 903 succeeded every draw and 506 had mixed outcomes.

| Slot | All word errors | Only error in sentence |
|---|---:|---:|
| Command | 20 | 4 |
| Color | 142 | 109 |
| Preposition | 683 | 605 |
| Letter | 724 | 609 |
| Digit | 79 | 43 |
| Ending | 47 | 37 |

## Most frequent single mistakes in failed sentences

| Word pair in either direction | Slot | Count |
|---|---|---:|
| at / in | Preposition | 566 |
| a / n | Letter | 81 |
| red / white | Color | 64 |
| c / d | Letter | 60 |
| h / n | Letter | 54 |
| green / red | Color | 41 |
| b / p | Letter | 32 |
| g / t | Letter | 31 |

## Hypothetical ceilings using the correct answers

Each row replaces every listed mistake with the reference and leaves all other predictions unchanged. These are diagnostic bounds only. They cannot be reported as model performance.

| Perfect correction | Exact | WER |
|---|---:|---:|
| None (measured) | 79.386% | 3.769% |
| at / in | 86.938% | 2.355% |
| Prepositions | 87.458% | 2.250% |
| Letters | 87.512% | 2.159% |
| Prepositions and letters | 96.265% | 0.640% |

## Variation by speaker

| Speaker | Failed predictions | at / in swaps | Letter errors |
|---|---:|---:|---:|
| s14 | 565 | 132 | 285 |
| s25 | 438 | 274 | 152 |
| s4 | 542 | 230 | 287 |

The last two columns can overlap. Each includes mistakes in multi-error predictions.

## Next validation experiment

Keep M17 enrollment clips and queries fixed. Compare the frozen M17 reader with a local visual adapter trained with CTC, then repeat with a loss penalizing competing preposition and letter sequences. Use identical initial weights, augmentation, training steps and decoding for the two new branches. Measure each reader alone and fused with M17. Train with enrollment labels only.

Report paired gains and losses per speaker and draw, including errors introduced outside the targeted slots. Use all queries. Reserve a fresh speaker split with a retrained backbone for independent confirmation. The existing repeat benchmark has already been used in previous experiments.

Source files are in [the validation output](kaggle_runs/m17_study/output/). Regenerate with `python kaggle_runs/m17_target_gap.py`.
