# GRID visual speech experiments

## Evaluation plan

One Kaggle request at a time, including queued requests. Use the validation set for development. Use the previously evaluated four-speaker cohort only for a frozen repeat benchmark. Keep the same labeled speaker support and queries across all methods within a comparison. Never pool predictions from multiple enrollment draws to raise the effective number of enrollment clips.

The primary outcome is mean per-speaker exact six-word sentence accuracy. Also report WER, CER, per-speaker changes, newly broken sentences and trainable parameters. The exploratory targets are 85% exact accuracy and less than 2.7% WER. No metric alone guarantees acceptance.

## Reference measurements

The M15B Mean logits ensemble averages scores from Beam50, Risk, Sequence and Robust. Each reader receives the same 100 labels. Full validation covers three speakers, 1,499 clips and five draws. The benchmark covers four speakers, 1,995 clips and five draws. Repeated predictions of a clip are correlated.

| Evaluation | Exact | WER | Correct / predictions |
|---|---:|---:|---:|
| M15B Mean logits, validation | 78.225% | 3.987% | 5,863 / 7,495 |
| M15B Mean logits, repeat benchmark | 70.692% | 5.776% | 7,052 / 9,975 |
| M15B Mean logits, matched pilot subset | 81.458% | 3.299% | 391 / 480 |

The pilot is 80 queries per validation speaker, using the first two draws. For all 480 rows, offline replay from saved validation features reproduced the original Beam50, Robust and Mean logits outputs exactly. The lowest-margin fifth of pilot predictions captured 31/40 preposition errors and 27/35 letter errors. Margins compare the CTC probability of the predicted sentence to its strongest rival when one word is changed. This association is descriptive and does not justify discarding uncertain clips.

## Timing sensitivity

An inference-only diagnostic resampled the frozen 75-frame visual sequence to 64 and 86 frames, mapped output logits back to 75 frames, and averaged with weights of 0.25, 0.50 and 0.25. Every method was evaluated on all eligible clips. On the pilot the change fixed 7 sentences and broke 5. On the other 1,259 validation clips across five draws it fixed 69 and broke 90. Accuracy changed from 77.839% to 77.505% and WER from 4.069% to 4.136%. This change is excluded from M16.

## M16

The [pilot](https://www.kaggle.com/code/alekhya7gangopadhyay/m16-grid-pilot) tests rank-two spatial adaptation and local temporal attention. Each new reader trains 46,720 parameters. The M16 ensemble also uses the four existing M15B readers. Report the additional inference cost separately from parameter efficiency.

The primary comparison is M16 against Mean logits. Compare M16 with CTC fusion to isolate the effect of the additional loss. Compare Attention contrast with Attention CTC for the same ablation without fusion. The M16 and control branches use matched augmentation, initial weights, update counts and beam widths. A gain over Mean logits alone cannot establish that the extra loss helps. Keep negative and inconclusive outcomes. Pilot results alone cannot support a generalization claim.

## Reproducibility

- [M16 notebook](M16_GRID_Kaggle.ipynb) and [submission record](kaggle_runs/m16_pilot/submitted.json)
- [Matched reference](kaggle_runs/m16_pilot/reference/independent_audit.csv) and [margin diagnostics](kaggle_runs/m16_pilot/reference/ctc_margins.csv)
- [Timing pilot](kaggle_runs/m16_pilot/reference/timing_pilot/independent_audit.csv) and [remaining validation clips](kaggle_runs/m16_pilot/reference/timing_other_clips/independent_audit.csv)
- [M15B validation and repeat benchmark](M15B_results.html)
- [M16 audit script](kaggle_runs/audit_m16.py) and [reduced synthetic smoke test](kaggle_runs/smoke_m16.py)
