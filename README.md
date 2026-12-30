# Lip2Speech

## Project files

- [Super Lip2Speech study plan](Super%20Lip2Speech/IMPLEMENTATION_PLAN.md) and [experiment register](Super%20Lip2Speech/EXPERIMENT_REGISTER.csv)
- [GRID paper](Lip2Speech_GRID_Paper.pdf), [architecture comparison](GRID_Architecture_Comparison.pdf) and [editable paper source](paper_grid/source/main.tex)
- [Kaggle GPU guide](KAGGLE_GPU_GUIDE.md) and [experiment outputs](kaggle_runs/)

Large models, feature arrays and training archives use Git LFS. Install Git LFS and run `git lfs install` before cloning. For an existing clone, run `git lfs pull` from the repository root. Third-party assets retain their original terms. See the English model attribution below.

## Everyday English from silent video

Double-click [Start English Lip Reading.cmd](<Start English Lip Reading.cmd>) on this laptop. This is a separate pretrained English model. It has no GRID sentence template or fixed sentence list. It runs locally on CPU and uses no microphone. The camera starts only when you click **Start camera**.

1. Face the camera in even light, with only one face visible. Aim for a steady 25–30 fps and speak naturally.
2. Press **Space**, wait for **Speak now**, say one short English sentence, then press **Space** again. **Esc** discards a take. The maximum is 12 seconds. Prediction starts at the end of the recording.
3. Alternatively, select **Open a video** for one 0.6–12 second clip. Use constant frame rate video if possible. The app ignores audio. Webcam frames stay in memory and the app does not save clips.
4. Check the six mouth snapshots and the predicted words. Lip movements can be ambiguous. The model can miss words or generate plausible incorrect text, even on a silent face. It has no speech activity detector. It is not a reliable substitute for a verified transcript.

### Reproduce the English setup on Windows

The existing laptop setup uses a separate Python 3.14 environment. Only the first setup needs internet access.

```powershell
python -m venv .english_env
.\.english_env\Scripts\python.exe -m pip install -r requirements_english.txt
.\.english_env\Scripts\python.exe setup_english.py
.\.english_env\Scripts\python.exe english_live.py
```

For local batch scoring, run `.\.english_env\Scripts\python.exe score_english.py clips.csv`. Use columns `video,reference` with one row per clip. Relative paths start from the CSV folder. The output folder `english_results` includes predictions, error counts, tracking rates and timing. Scoring ignores case and punctuation except internal apostrophes. Failed labeled clips count as empty predictions. Keep these outputs private.

For Kaggle, upload [english_lipreading_kaggle.ipynb](english_lipreading_kaggle.ipynb), attach your own short clips or a reference CSV and the clips, set SOURCE and enable Internet for setup. The notebook runs pretrained inference and evaluation. It does not fit a new model. Keep development speakers separate from final evaluation speakers. Report WER, exact sentence accuracy, failed inputs and processing time separately from GRID.

**Model and attribution.** This uses the [research-only, non-commercial English INT8 ONNX export](https://huggingface.co/eschmechel/auto-avsr-lrs3-vsr-int8-onnx) of [Auto-AVSR](https://github.com/mpc001/auto_avsr) by Ma et al. It uses greedy CTC and subword tokens. It does not include the full system's language model. The [upstream MediaPipe alignment method and mean face](https://github.com/mpc001/auto_avsr/tree/main/preparation/detectors/mediapipe) are from Imperial College London, Pingchuan Ma, under [Apache 2.0](https://github.com/mpc001/auto_avsr/blob/main/LICENSE). The local implementation uses [MediaPipe Face Detector](https://ai.google.dev/edge/mediapipe/solutions/vision/face_detector), checks for multiple faces and processes the mouth crops at 25 fps. The downloader checks all four asset hashes. The separate GRID scripts and checkpoints remain available below.

## GRID sentence prediction

### Live webcam test on your laptop

Double-click [Start M8 Webcam.cmd](<Start M8 Webcam.cmd>) on Windows, or run `python m8_live.py` from this directory. Keep `m8_val_f03e4563ebce.zip` next to the script. An M8 generalization ZIP also works. The app uses the CPU, OpenCV video capture, Pillow and Tkinter. It never opens the microphone. No network connection is needed.

1. Click **Start camera**. Face the camera in even light. Check that the small grayscale preview shows your mouth and that your lips stay inside the green box. If the crop drifts, click the middle of your lips in the main preview and use the mouse wheel to resize the box. Keep your head still for a fixed crop. Right-click to return to tracking.
2. In **Practice**, press **Space**. Wait for **Speak now** and say the entire phrase during the three-second bar. Try “bin blue at a two now”. Read the letter as its English name. The prompt is used only for scoring. **Next prompt** changes the phrase. **Esc** cancels a take or stops repeat mode.
3. In **Free**, use a six-word GRID sentence. Choose a command (bin, lay, place, set), a color (blue, green, red, white), a preposition (at, by, in, with), a letter (A–Z except W), a digit (zero through nine) and an ending (again, now, please, soon). For example, “place green by z seven please”. The model cannot transcribe unrestricted conversation.
4. The bidirectional model finishes a sentence after each capture. **Repeat** takes successive separate clips with a pause. **Greedy** shows the unconstrained output. **GRID beam** forces six words and may produce plausible guesses for silence. When Greedy returns fewer than four words, the app hides the forced sentence, pauses Repeat and asks you to retry. Check that your lips remain centered in the six snapshots and press Space to try the same prompt. The word count is a warning heuristic. Even a full six-word output can be wrong.

**Raw beam scores** include every decoded Practice take, even when the display asks for a retry or Greedy is blank. Edits refer to the latest take. Exact and WER cover the session since the last reset. A forced guess can match words by chance. The same scoring rule applies to both personal and base predictions.

**Troubleshooting wrong words.** Check the six snapshots and camera frame rate after each take. The preview is mirrored, but the standard model input uses the original image. The optional **Also check mirrored view** averages frame probabilities from both orientations, which costs extra CPU time and may help or hurt. Very dark, washed-out, low-detail or nearly motionless clips are rejected by simple heuristics. Rejected takes do not count toward the practice score.

The webcam requests 30 fps and displays the measured delivery rate. GRID uses 25 fps. At 15 fps, a three-second take supplies about 45 frames, so the app repeats frames to reach the 75 model inputs. If the rate is low, try even front lighting and move bright windows out of the background. Use the marks on the green box to center your lips. The lighting hint uses a rough brightness and contrast check. Check the preview yourself before saving enrollment clips.

For a quick personal check, save five good examples in **Enroll**, fit the five-clip adapter, then use **Next prompt** to try several distinct Practice clips. With a personal adapter enabled, the app reports both base and personal word error rates on the same Practice takes. Lower is better. The prompt is used for scoring only. Switching adapters or mirror settings resets the score. If the personal model performs worse, uncheck it. Five clips use a FiLM adapter, while the 100-clip recipe uses M8-D.

**Personalization** is optional. The initial mode is zero-shot. Never use another speaker's GRID adapter for a webcam user. In **Enroll**, record the displayed phrase, then **Save example** only if you said it correctly, or discard the take. The app stores the phrase and its encoded visual features under `.m8_profiles/<name>/` on this computer. Treat those features as personal data. Practice and Free do not save recordings. You can close and resume enrollment. **Fit** uses the largest completed label budget among 1, 5, 10, 20, 50, 60 and 100, using the earliest examples. The saved settings select M8-D at 100 clips. The app saves the fitted adapter locally and reloads it next time. Switch it off to compare the base model. Use a different `--profile` for each person. The GRID test WER is not an estimate of accuracy for a new webcam user.

Additional commands

```powershell
python m8_live.py --check
python m8_live.py --camera 1 --profile second_user
python m8_live.py --video my_three_second_clip.mp4
python smoke_m8_live.py
```

If the camera is busy, close other camera apps. On Windows check that desktop apps can access the camera. If tracking fails with a fixed camera, use `--box X Y WIDTH HEIGHT` as fractions of the unmirrored image. Keep your mouth centered in the preview. The older `realtime_webcam.py` expects a different model family.

### Confirm M8 on held-out speakers

For the primary result from `l2s5-0.ipynb`, upload [m8_heldout_test_kaggle.ipynb](m8_heldout_test_kaggle.ipynb) to Kaggle. Attach the complete `m8_val_f03e4563ebce.zip` or extracted folder, plus GRID or the matching crops. Enable a GPU and run all cells. The notebook detects the original bundle by default. Set `VALIDATION_RUN` to the ZIP or the directory containing `selection.json` if necessary.

This focused evaluation uses S1, S2, S20 and S22. It checks recognition without personalization, then compares M7 and M8-D using 100 labeled clips each and five matched draws. It skips all tuning. Read `generalization.csv` for the test and validation scores, and `paired_comparison.csv` for individual speaker effects. Keep the test speakers out of further tuning. For the full ablation across all label budgets, the original M8 notebook supports the same locked test split. Both evaluations use the same speakers, so they constitute one test set.

### M8 · Visual and temporal speaker adaptation

Upload [m8_spatiotemporal_kaggle.ipynb](m8_spatiotemporal_kaggle.ipynb) to Kaggle with a GPU. Attach the saved `m7_val_db11f990cf86.zip` or its extracted folder and either the original GRID videos or the matching prepared crops. A matching M6 or M1 base run also works. Use `BASE_RUN` for an explicit checkpoint location. Keep `INPUT` at `/kaggle/input`. Printed notebook scores alone do not contain the model.

1. For a small workflow test use `QUICK_CHECK = True`. The default full validation run uses five draws per speaker and preserves M7's query, tuning and support samples. M8 compares M7 against dual FiLM (A), a low-rank projection update (B), FiLM with a temporal adapter (C) and the combined architecture (D). The base network stays frozen.
2. M8-E chooses an architecture and step count per label budget on separate validation prompts. The original M7 recipe can win. Check `paired_comparison.csv` for WER reduction and sentence accuracy gain against M7 at equal budgets. The main comparison uses 100 shots. The experiment takes more compute than M7. It reuses completed feature batches by speaker, saved fits by draw and budget, and completed evaluation draws in the same working directory with unchanged inputs.
3. Save the full `m8_val_…zip`. For the held-out experiment set `RUN_TEST = True` and `VALIDATION_RUN` to the attached M8 validation ZIP or extracted folder. Attach the videos or crops as before. This uses locked choices and trains fresh adapters for the test speakers. Keep both sets of results.

Run `python smoke_m8.py` for a CPU check with synthetic data and a shortened training schedule.

### M7 · Optimize speaker adaptation without retraining M1

Upload [m7_adapter_kaggle.ipynb](m7_adapter_kaggle.ipynb) to Kaggle and select a GPU. Attach the saved `m6_M1_val_cd3964f89f51.zip` or its extracted folder, plus either the matching crop folder or the original extracted GRID videos. The corresponding M1 run also works. A notebook with printed results alone does not include trained weights. Set `BASE_RUN` if several checkpoints are attached. Leave `INPUT` at `/kaggle/input` and `WORK` at `/kaggle/working`.

1. Run all cells with `RUN_TEST = False`. The optional `QUICK_CHECK = True` is a pilot. Use `QUICK_CHECK = False` for the full search over 27 settings. M7 optimizes mean GRID beam word error rate at 50 shots on separate validation prompts and locks one setting across speakers and budgets.
2. Inspect `paired_comparison.csv` in the output ZIP. It compares M6 and M7 at equal budgets of 1, 5, 10, 20, 50, 60 and 100 labeled videos. Positive reductions in WER and gains in exact accuracy favor M7. The 60- and 100-shot M6 rows use the original recipe with more labels. Zero-shot results are in `comparison.csv`. The first 50 examples in each full draw follow M6's sampler.
3. Download the `m7_val_…zip` bundle. For final testing attach it and the crops or videos, set `VALIDATION_RUN` to the bundle path, and set `RUN_TEST = True`. The test run uses its frozen settings and base weights. It fits fresh adapters for s1, s2, s20 and s22 without searching on test speakers.

Reruns can reuse completed features, tuning draws and evaluation draws in the same working directory. Keep input files unchanged when reusing the cache. Run `python smoke_m7.py` for the synthetic CPU test.

### Previous experiments

For M6, upload [m6_fewshot_kaggle.ipynb](m6_fewshot_kaggle.ipynb), attach the extracted GRID dataset, select a GPU and run all cells. With raw GRID, the notebook lists filenames, then starts training the M1 BiLSTM as soon as the first valid batch is ready. CPU workers prepare the remaining crops during epoch 1. Look for `first training batch complete` in the logs. Set `QUICK_CHECK = True` for a small one-epoch check and return it to `False` for the full experiment.

If interrupted before the first validation checkpoint, rerun with the same settings and working directory. Epoch 1 starts over and reuses saved crop progress. Full runs use the same speaker split and keep the best validation checkpoint for adaptation. M6 can also reuse saved M1 outputs or an earlier combined M6 ZIP with the dataset. The default experiment compares 0, 1, 5, 10, 20 and 50 labeled examples on fixed validation prompts.

Download the BiLSTM and M6 ZIPs. The M6 ZIP includes the base checkpoint, splits, adapters and scores. Save the full training folder for optimizer resume and the crop folder for future runs. Run `python smoke_m6.py` for a synthetic CPU check covering training from raw videos, ZIP reuse and adaptation.

For M3, upload [m3_mstcn_kaggle.ipynb](m3_mstcn_kaggle.ipynb) to Kaggle. The ResNet-18 and multi-scale TCN model uses the full video. Set `PREPARED_DIR` to the M1 crop folder to reuse preprocessing. Set `BASELINE_DIR` to the M1 run folder for a paired comparison. With raw GRID data alone, leave both unset. Run `python smoke_m3.py` for a synthetic check or `python m3_infer.py m3_run/m3_mstcn_best.pt --video sample.mpg` after extracting a trained M3 ZIP into m3_run.

For the M1 BiLSTM experiment, upload [m1_bilstm_kaggle.ipynb](m1_bilstm_kaggle.ipynb) to Kaggle. It includes reusable crops, early stopping and three decoding modes. Run `python smoke_m1.py` to exercise the pipeline on synthetic videos.

Start with [the experiment guide](GRID_STUDY.md) and upload [grid_kaggle.ipynb](grid_kaggle.ipynb) to Kaggle. Use [grid_infer.py](grid_infer.py) for its exported ResNet-18 checkpoints. The older workflow below uses different models and checkpoint formats.

# Lip2Speech 2.0: Real-Time Lip Reading & Speech Synthesis

> **Kaggle GPU Training + Local CPU-Only Laptop Webcam Inference**

Lip2Speech 2.0 restructures the original MobileNetV2 prototype into a **heavyweight ResNet-50 visual lip encoder** paired with a **comparative study of three real-time sequence decoders** (**BiLSTM**, **Unidirectional GRU**, and **Few-Shot Prototypical Network**), trained with **CTC Loss** on the full-utterance **GRID Corpus** and deployed locally on a **CPU-only laptop** via a single-frame rolling feature cache.

---

## Architecture Overview

```text
Laptop Webcam (CPU) ──► [Haar Mouth ROI + EMA Smoothing]
                                │
                                ▼ (1 new frame at a time)
                        [ResNet-50 Lip Encoder (512-d)]
                                │
                                ▼ (push to rolling feature buffer)
                ┌───────────────┼───────────────┐
                ▼               ▼               ▼
       [Unidirectional GRU]  [BiLSTM]   [Few-Shot Prototypical]
        (Causal Streaming)  (Windowed)   (Custom Word/Speaker)
                └───────────────┼───────────────┘
                                ▼
                  CTC Greedy Word / Sentence Decode
                                │
                                ▼
                    [Offline TTS (pyttsx3)]
```

### Why Single-Frame Feature Caching Matters on a CPU-Only Laptop
Running a heavyweight CNN like **ResNet-50** on a 50-frame window every camera tick would take `50 × ~25 ms = 1.25 s` per tick on a laptop CPU. Instead, [`realtime_webcam.py`](file:///e:/LIP2SPEECH/realtime_webcam.py) encodes **only the newest frame once** (`~20–30 ms` on CPU, or every 2nd frame with `--stride 2`), pushes its `512`-d vector into a rolling `deque`, and runs the lightweight sequence decoder (`< 3 ms` on CPU) on the cached feature sequence.

---

## Comparative Study: Sequencing Alternatives (Trained in `lip2speech.ipynb`)

| Model | Loss / Paradigm | Parameters | Real-Time Streaming | Best Use Case |
|:---|:---|:---:|:---|:---|
| **ResNet-50 + BiLSTM** | CTC Loss | ~28.3M | Windowed (needs 1–2s buffer) | Highest offline/windowed accuracy |
| **ResNet-50 + GRU** | CTC Loss | ~26.7M | **Best (Causal step-by-step)** | **Real-time webcam sentences on CPU** |
| **ResNet-50 + Few-Shot** | Episodic Prototypical (5-way 5-shot) | ~26.1M | Clip-based cosine matching | **Adapting to new words/speakers with 1–5 samples** |

---

## Workflow: Train on Kaggle → Test on Your Laptop

### 1. Train & Benchmark on Kaggle (GPU)
1. Upload [`lip2speech.ipynb`](file:///e:/LIP2SPEECH/lip2speech.ipynb) to Kaggle and attach the **GRID Corpus** dataset (`jedidiahangekouakou/grid-corpus-dataset-for-training-lipnet`).
2. Enable **GPU (T4 / P100)** and run all cells.
3. The notebook will:
   - Train `ResNet50 + BiLSTM (CTC)`, `ResNet50 + GRU (CTC)`, and `ResNet50 + Few-Shot Prototypical`.
   - Run the **Comparative Study** (WAR, WER, CER, parameter count, model size, and simulated CPU latency) and generate `comparative_study.png`.
   - Export `lip2speech_kaggle_checkpoints.zip`.

### 2. Local Setup & Webcam Testing (CPU-Only Laptop)
```bash
pip install -r requirements.txt
```
Extract `lip2speech_kaggle_checkpoints.zip` into `e:\LIP2SPEECH\checkpoints\` so it contains:
- `checkpoints/resnet50_gru.pth`
- `checkpoints/resnet50_bilstm.pth`
- `checkpoints/resnet50_fewshot.pth`
- `checkpoints/fewshot_prototypes.pt`
- `checkpoints/model_config.json`

Then run on your laptop:
```bash
# Recommended real-time streaming mode (CPU)
python realtime_webcam.py --arch gru --quantize

# Windowed BiLSTM mode
python realtime_webcam.py --arch bilstm --quantize

# Few-Shot mode (press [F] to record a 16-frame custom word on webcam)
python realtime_webcam.py --arch fewshot

# Benchmark your laptop's CPU latency
python realtime_webcam.py --benchmark-cpu --quantize
```

### Webcam Controls
- `A`: Append current live prediction to your sentence
- `SPACE`: Speak the current sentence aloud via `pyttsx3`
- `C`: Clear sentence
- `F`: Record a 16-frame custom word prototype (in `fewshot` mode)
- `Q`: Quit

---

## Repository Files
- [`lip2speech.ipynb`](file:///e:/LIP2SPEECH/lip2speech.ipynb) — Kaggle GPU training, CTC + Few-Shot pipelines, comparative study, and checkpoint export
- [`model.py`](file:///e:/LIP2SPEECH/model.py) — Shared `ResNet50LipEncoder`, `BiLSTMSeqDecoder`, `GRUSeqDecoder`, `FewShotPrototypicalDecoder`, CTC decoder, and CPU INT8 quantization helper
- [`realtime_webcam.py`](file:///e:/LIP2SPEECH/realtime_webcam.py) — CPU-optimized laptop webcam client with rolling feature cache, live HUD, Few-Shot custom word recording, and offline TTS
- [`requirements.txt`](file:///e:/LIP2SPEECH/requirements.txt) — Python dependencies
