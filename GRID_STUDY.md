# Silent sentence prediction on GRID

## Recommended experiment

Train the **causal ResNet-18 + GRU** first for live predictions. Then train the **ResNet-18 + BiLSTM** on the same split to measure the benefit or cost of using future frames. The two systems differ in both directionality and recurrent cell type. Add a unidirectional LSTM or a BiGRU before attributing differences to either factor alone.

| Model | Trainable parameters | Context at inference | Intended use |
|---|---:|---|---|
| ResNet-18 + two-layer GRU | 12,111,732 | Current and earlier frames | Incremental predictions |
| ResNet-18 + two-layer BiLSTM | 12,112,756 | Whole utterance | Offline comparison |

Both use a three-frame causal convolution, a ResNet-18 body, a 256-dimensional projection and a word-level CTC output. These counts come from the local models. No accuracy ranking has been measured. ResNet-18 keeps the compute budget manageable for 75 frames. Consider a deeper backbone only after establishing accuracy and latency with these models. A temporal convolutional network is another useful later comparison. [Martinez et al.](https://arxiv.org/abs/2001.08702) evaluated that approach on isolated words.

The [GRID corpus](https://spandh.dcs.shef.ac.uk/gridcorpus/) contains controlled commands. [LipNet](https://arxiv.org/abs/1611.01599) describes the grammar, 25 fps sampling and unseen-speaker protocol. This experiment uses **51 words plus CTC blank**. A valid example is “place red at c zero soon”. The decoder can emit too few or too many words. This matters when scoring sentences. Even a good GRID result cannot establish unrestricted English transcription.

## Audit of l2s2-0.ipynb

All seven code cells have null execution counts and no outputs. The training settings and descriptive labels like “FASTEST” provide no measured results. The separate lipreading_model.pth has a feature_extractor and a 51-output classifier. Its keys and dimensions differ from the proposed systems. It cannot fill in the missing results.

| Original issue | Effect and change in grid_kaggle.ipynb |
|---|---|
| Vocabulary includes sil but omits soon, then skips unknown words | Sentences ending in soon lose a target. The new parser validates all six slots and logs invalid rows. |
| Alignment lookup and cache use only the video stem | Repeated filenames can share another speaker's timings or pixels. Pair by speaker and stem and key the cache by full file identity and crop settings. |
| Random clip split after an 8,000-clip cap | Speaker overlap is possible and there is no separate final test. Save explicit train, validation and test assignments. |
| 36 sampled frames and independent augmentation on each frame | Downsampling removes motion and independent transforms add jitter. Retain 75 samples and apply each random transform once per clip. |
| Centered temporal convolution and middle-frame crop | Future information enters a supposedly streaming system. Use left padding, forward-only crop updates, two previous frames and persistent GRU state. |
| Best WAR and minimum loss may come from different epochs. Skips create zero histories | Select by validation WER, break ties with validation CTC, reload the selected weights and retain the real history. |
| Word prototypes and CTC results share an accuracy axis | Five-way isolated-word classification and sentence recognition answer different questions. Defer prototypes. For few-shot speaker adaptation, use 1, 5 or 10 labeled support utterances per held-out speaker, keep queries disjoint, and compare against zero-shot on the same queries. |

## Kaggle workflow

1. Upload **grid_kaggle.ipynb** alone. Attach the [dataset from the original project](https://www.kaggle.com/datasets/jedidiahangekouakou/grid-corpus-dataset-for-training-lipnet) and enable a GPU. If several datasets are present, set ROOT to the common parent of the video and alignment folders.
2. Start with PILOT = True to check indexing, crops, training and export. The pilot lists filenames once, opens at most 96 paired labels and selects up to 48 clips. It can run on CPU. Check the speaker counts and actual mouth previews. If automatic detection fails for a static camera, supply FIXED_BOX as fractions of width and height. Do not tune this setting using the test speakers.
3. Switch PILOT back to False. The default is two sequential 30-epoch runs, batch 8, AMP on GPU and no external weights. For one session per model set ARCHES to ("gru",) or ("bilstm",). Try IMAGENET = True as a controlled initialization comparison if weights are available. Use the same initialization policy for each architecture.
4. For a large subset set STOP_AFTER_EPOCH to a reachable epoch. Save the full Kaggle output directory, attach that output in a later session, set RESUME_DIR to its grid_* directory and raise or clear STOP_AFTER_EPOCH. Keep EPOCHS and the other experiment settings unchanged. Temporary crops may need to be rebuilt. The downloadable ZIP excludes optimizer state.
5. Inspect validation curves and empty predictions. Leave RUN_TEST = False during development. Once hyperparameters are fixed, set it to True and run the evaluation cell. The ZIP contains selected weights, split manifest, configuration, validation history, prediction CSVs, per-speaker results and comparison.csv.

### Startup logs

The notebook checks the standard Kaggle mounts first. Set ROOT explicitly if your copy lives elsewhere. The logs separate filename listing, speaker matching, parallel label reads and video crops. LABEL_THREADS controls concurrent annotation reads. WORKERS controls video preprocessing and training data loading. Both steps run on CPU.

Parsed labels are cached in the session and saved as labels_*.json in the full run directory. RESUME_DIR can reuse these labels if the paths and annotation settings match. Crops are temporary. If you replace data under identical paths, change DATA_VERSION to avoid stale cache entries.

## Research question and reporting

**How much sentence accuracy does a causal model retain when it processes GRID one frame at a time?** Compare both models with AUX = 0.4 and repeat with AUX = 0 for pure CTC. The auxiliary training loss maps annotation spans to frame labels, assuming the last silence ends at the end of the clip. Check a few actual alignments. Neither inference path reads timestamps or audio.

- Keep SPLIT_SEED fixed. Repeat with several training seeds, for example 42, 43 and 44. Report mean and standard deviation across runs, along with the number of speakers and clips actually used. Document any exclusions.
- Use corpus word error rate as the primary metric. Include exact sentence accuracy, character error rate including spaces, and per-speaker results. Report validation and test separately. If only one speaker is present, describe the experiment as within-speaker. For full GRID the notebook reserves s1, s2, s20 and s22 for testing and removes additional validation speakers from training, so the training pool differs from LipNet.
- Evaluate separate consented webcam recordings of held-out people reading unseen GRID prompts. Vary lighting, pose and speaking rate. Record how long it takes after the last spoken word for a correct transcript to appear. Keep webcam scores separate from the corpus scores.

## Laptop use after training

Extract the ZIP into a folder named grid_run alongside grid_infer.py. With the project dependencies installed, run the following commands from the project directory.

```powershell
python grid_infer.py grid_run/gru_best.pt --video sample.mpg
python grid_infer.py grid_run/bilstm_best.pt --video sample.mpg
python grid_infer.py grid_run/gru_best.pt --camera 0
```

Use one roughly three-second utterance per clip. Press Space to start a webcam utterance and Q to quit. Camera mode uses automatic face detection unless you supply --box. Watch the crop preview and repeated-frame count. A 25 fps stream has a 40 ms frame budget. The video command times GRU inference only. Measure camera capture, tracking and display as well before claiming real-time performance. The webcam demo has manual boundaries and no automatic speech detector.

Run `python smoke_grid.py` for the synthetic CPU integration check. It uses generated pixel arrays, manual boxes and dummy labels. It tests code execution, not recognition quality or face detection.
