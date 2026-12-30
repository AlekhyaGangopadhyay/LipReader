# English webcam pilot

**Question** — For one speaker using the same camera, does recognition change when sentences are mouthed silently instead of spoken normally? This is a feasibility check. A single speaker cannot establish generalization.

## Record one participant

1. Keep this folder directly under the LIP2SPEECH project. Make a separate copy of the folder for each participant before recording. Use anonymous identifiers. Get permission for the study and keep videos and predictions private. Check institutional ethics requirements before recruiting other people.
2. Start with the 40 clips listed in [session2.csv](session2.csv) if you only want the unadapted CPU baseline. For an adaptation study record [session1.csv](session1.csv) first and come back on a different day for session 2. The 20 session 1 clips contain 10 separate prompts for future enrollment. **The included scorer does no training.**
3. Create a folder named `session2` beside the CSV, and `session1` if doing enrollment. Use a camera app that saves individual MP4 files. Name each video exactly as in the first column. The existing webcam preview is useful for checking framing. The CSV expects saved files.
4. Use one face, eye-level camera, even light from the front, the whole face visible, a steady 25 or 30 fps, and a short pause on both sides. Keep each video between 0.6 and 12 seconds, including pauses. Disable the microphone. Keep framing and light fixed across modes.
5. Follow the CSV row order. For **spoken**, speak aloud normally with the microphone off. For **mouthed**, silently articulate the same text without whispering. Read the reference naturally and avoid exaggerated movements. Take a break between blocks. Reverse the block order for alternate participants. Avoid reviewing predictions until you finish.
6. Confirm the recording and intended transcript before scoring. Keep all valid takes, including hard ones. Log unusable clips and technical retakes. If speech was different from the intended prompt, document the deviation. Silent prompts provide intended text and cannot verify articulation acoustically.

## Score locally

Run in PowerShell from the LIP2SPEECH folder. Adjust the folder name for participant copies.

```powershell
.\.english_env\Scripts\python.exe .\english_pilot\baseline.py
```

Read `cpu_results/by_mode.csv` for four separate rows. The scorer uses the existing English reader and never supplies the reference to the model. Inspect `cpu_results/english_predictions.csv` for individual errors. The older scorer also produces a pooled JSON summary. Use the separate CSV for comparisons. Rerunning overwrites this participant's result files.

- Compare sentence WER and exact sentence accuracy between modes. Report the number correct out of 15 per mode. One different sentence changes accuracy by 6.67 percentage points.
- For isolated words use exact matches out of five. These five are a pipeline check only. The decoder can emit multiple words.
- Blanks and model failures count as empty predictions. Missing files stop scoring. Median compute time covers successful processing and excludes recording, file decoding and model loading.
- Record frame rate, light, camera distance, session and any detection problems. If both conditions fail on visibly poor crops, fix tracking before spending GPU time. Repeat with a fresh evaluation list after tuning.

This is prompted English. To investigate spontaneous speech later, use a separate consented set with independently recorded reference transcripts. Keep spontaneous and prompted results separate.
