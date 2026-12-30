# Super Lip2Speech

## Journal study and implementation plan for live English lipreading

**Working paper title**  
*When Should a Lipreader Trust Motion? Quality-Aware Visual Fusion for Few-Shot Recognition of Silently Mouthed English*

**Study in one paragraph.** Record each person saying and silently mouthing the same English sentences. Combine the appearance of the mouth with a separate description of how the lips move. Test whether a learned gate can ignore unreliable motion measurements when tracking slips. Give every personalized model the same ten recordings, then evaluate on new sentences from a different day. Measure what happens to whole sentences and live caption delay as well as word errors.

**Reading guide.** Sections 1–2 define the data and hypotheses. Section 3 gives the model families, fusion methods and proposed architecture. Section 4 specifies the comparisons and scoring rules. Sections 5–6 cover implementation and journal evidence. The [experiment register](EXPERIMENT_REGISTER.csv) lists individual runs in priority order.

**Goal.** Show provisional English captions while one person speaks or mouths words into a webcam. Finalize each phrase after a pause. Use video alone, allow unfamiliar sentences of varying lengths and support a new user without enrollment. Offer personalization as an option.

**First decision.** Start with the existing English Auto-AVSR model on the laptop. Measure how much accuracy is lost when a person mouths the same sentence silently. Use Kaggle to adapt a pretrained model only after identifying that gap. Keep GRID as a separate controlled experiment.

English subwords let the decoder assemble words beyond a predefined list. They cannot recover every sentence reliably. For example, *pat*, *bat* and *mat* can look very similar on the lips. Names, numbers, unfamiliar accents, poor lighting and hidden mouth movements need explicit tests. Display uncertainty and allow corrections.

### What is already available

| Resource in the parent project | How to use it |
|---|---|
| [English reader](../english_vsr.py) and [local weights](../english_models/) | Baseline with face alignment, 25 fps sampling, 88 × 88 grayscale mouth crops, INT8 ONNX inference and greedy subword CTC decoding. |
| [Webcam app](../english_live.py) and [launcher](<../Start English Lip Reading.cmd>) | Reference interface. It currently transcribes a completed recording of up to 12 seconds. Continuous captions require a new inference loop. |
| [Pilot protocol](../english_pilot/README.md), [enrollment prompts](../english_pilot/session1.csv) and [evaluation prompts](../english_pilot/session2.csv) | Reuse the paired spoken and silently mouthed prompts for development. The pilot scorer runs inference only. |
| [Scorer](../score_english.py) and [Kaggle notebook](../english_lipreading_kaggle.ipynb) | Reuse transcript normalization, edit distance and batch inference. Add separate training notebooks in this project. |

Keep new code, manifests and reports under **Super Lip2Speech**. Leave the original app and published experiment inputs unchanged. No model training or participant recording is needed to read this plan.

## 1. Datasets and evaluation splits

### 1.1 Data priorities

| Priority | Dataset | Role and access decision |
|---|---|---|
| First | Consented webcam clips | Primary evidence for actual silent articulation, unfamiliar speakers and live performance. Start immediately with the existing prompt lists. |
| First external test | [LRS-VoxMM](https://mm.kaist.ac.kr/projects/voxmm/) | Request the **LRS-VoxMM** version with video. The [benchmark paper, Table 1](https://arxiv.org/pdf/2604.27866) lists 23.5 h of development video and 2,146 test utterances. Use development data for diagnostics and reserve test for a frozen system. |
| Controlled training | [TCD-TIMIT](https://sigmedia.tv/datasets/tcd_timit/) | 6,913 sentences across 62 speakers, including three trained lipspeakers. Use permitted frontal video from training speakers to exercise the training pipeline. Keep professional lipspeakers separate in evaluation. |
| Silent speech check | [TaL80](https://ultrasuite.github.io/data/tal_corpus/) | Inspect the `sil` and `xsil` tags, prompt overlap and recording geometry. Use lip video only. Test a small authorized subset first. These recordings may require a fixed crop because the face detector expects a full face. |
| Conditional expansion | [LRS2](https://www.robots.ox.ac.uk/~vgg/data/lip_reading/) and [LRS3](https://mm.kaist.ac.kr/datasets/lip_reading/) | Use official training and evaluation partitions if authorized copies become available. The LRS3 page reports that downloads have stopped there. No milestone depends on getting LRS3. |
| Separate reference | [GRID study](../Lip2Speech_GRID_Paper.pdf) | Retain the six-slot experiment for comparison within GRID. Exclude the command grammar, fixed vocabulary and GRID scores from open-English model selection. |

Most public video contains people who spoke aloud. Ignoring its soundtrack evaluates **visual recognition of voiced speech**. Only clips recorded while silently articulating evaluate **mouthed speech**. Publish separate results for the two conditions.

### 1.2 Webcam collection

1. **Pilot with one volunteer.** Record the 40 session-two clips first. They contain 15 sentences and five isolated words, each in both modes. Check lip crops, frame delivery and transcription failures. Record session one on a separate day for adaptation experiments. Treat all pilot clips as development data.
2. **Multi-speaker study.** Aim for 30 additional volunteers initially, provisionally split into 12 for training, six for development and 12 for final evaluation. Estimate between-speaker variability from a multi-person development sample before finalizing recruitment. One pilot participant can only test feasibility. Recruit across accents, speaking rates, camera types and lighting. Treat a small cohort as feasibility evidence.
3. **Enrollment session.** For each speaker record ten different sentences twice, once per mode. That gives 20 clips. Compare zero, one, five and ten labeled clips per person. Report the number of clips, unique prompts and seconds separately. Five paired prompts consume ten clips.
4. **Query session on a different day.** Record 20 new sentences and five isolated words in both modes, plus five self-composed messages per mode. Add two minutes of verified non-speech such as looking away, smiling and drinking. Counterbalance mode order. Include one continuous recording with pauses and phrase boundaries for latency tests.
5. **Avoid memorization.** Create separate prompt banks for training, development and final evaluation. Remove normalized duplicates across banks and between enrollment and queries. Within each bank include questions, statements, requests, negation, numbers, names and short and long sentences. The two modes of each prompt stay together. Never pass prompt lists or references to inference.
6. **Reference quality.** Have the participant privately confirm the intended message immediately after each take, before viewing predictions. Label silently composed text as intended speech. Keep truly spontaneous material separate from read prompts. Flag unverifiable examples and publish exclusion counts.

The proposed 30-person design yields 600 enrollment and 1,800 query clips, plus continuous and non-speech footage. Only training speakers contribute to global parameter updates. For personalized evaluation, reset weights for each held-out speaker and adapt solely on that person's enrollment set. Report the untouched zero-shot model separately.

### 1.3 Storage and integrity

- Obtain consent for each intended use, including cloud processing. Disable microphone capture. Keep raw face videos private with a retention and deletion schedule. Treat mouth crops and embeddings as sensitive too. Keep all data local unless the participant and dataset terms permit the proposed processing.
- Build one manifest per corpus. Record `clip_id, speaker_id, session_id, source_video_id, corpus, split, mode, task, prompt_id, pair_id, path, reference, duration_s, fps, device, consent_scope, sha256`. The predictor receives only video and timestamps.
- Check files, duplicate hashes, speaker and source-video overlap, prompt leakage and label alignment before training. Preserve official benchmark splits. Document possible overlap with a pretrained model's original training data where identities cannot be verified.
- Cache timestamped crops in shards keyed by the source hash and preprocessing version. Save tracking success, longest face gap and actual frame rate. Inspect a sample montage per device. Count tracking failures in end-to-end results.

## 2. Proposed research contributions

**Primary question.** After ten identical enrollment clips per person, does a gate that sees tracking quality reduce word errors on unseen, silently mouthed English sentences compared with an otherwise identical gate that sees appearance and motion alone?

**Primary hypothesis.** Tracking reliability matters most when the lip contour is partially lost. The full model should reduce average word errors on natural webcam footage. A secondary stress test varies tracking quality to check the mechanism. A gain confined to synthetic corruption supports only a robustness claim.

Treat these as testable hypotheses. Before claiming novelty, compare the final design against [speaker prompt tuning](https://arxiv.org/abs/2302.08102), [streaming recognition](https://arxiv.org/abs/2211.02133) and recent silent speech studies. The proposed contribution is the controlled evaluation of these choices together.

| Secondary hypothesis | Intervention | Required control and evidence |
|---|---|---|
| H1. The choice of enrollment sentences matters | Extend GRID pair coverage to English. Map training text to approximate visible sound groups called visemes. Greedily select sentences covering uncommon adjacent viseme transitions under a duration limit. | Compare random, duration-matched random, phoneme coverage and viseme coverage. Select prompts **before** recording. Use the same public candidate pool and pronunciation rules. Report unseen-sentence WER at equal recording cost. |
| H2. Paired articulation helps | During global adapter training, align hidden features of spoken and mouthed versions of the same sentence using a monotonic alignment. Penalize mismatched aligned features alongside transcription loss. | Compare CTC alone against CTC plus alignment on identical recordings. At enrollment compare ten mouthed clips with five pairs. Include a repeated-prompt control to separate mode diversity from vocabulary diversity. |
| H3. Confidence can reduce incorrect live captions | Combine crop quality, CTC score margins and agreement across successive windows. Delay uncertain words or request a repeat. | Compare immediate output, fixed delay and confidence-based output at matched latency or coverage. Count false captions, revisions and missed speech. |

**Collection budget for H1 and H2.** The basic 20 enrollment clips support the paired comparison and nested subsets. A prospective ten-shot selection comparison needs additional recordings. In a separate substudy, generate each policy's ten prompts first, record their union in randomized order and log extra collection time. Add a second mouthed take of each of the five paired prompts for the repetition control. Never choose the best clips after observing recognition scores. If resources are limited, prioritize H2 and label H1 exploratory.

## 3. Architectures and training

### 3.1 Model sequence

| Stage | Architecture | Decision |
|---|---|---|
| A. CPU baseline | Existing [INT8 Auto-AVSR export](https://huggingface.co/eschmechel/auto-avsr-lrs3-vsr-int8-onnx) → 5,049 CTC output classes → greedy subword decoding | Freeze as the baseline. Save per-clip outputs and timing. |
| B. Decoder control | Same model and saved log probabilities → CTC prefix beam search with widths 4 and 8 → optional small English language model | Compare without retraining. Train or tune any language model using permitted development resources, excluding evaluation text. Track incorrect inserted words, especially names and numbers. |
| C. Recommended research model | [Trainable Auto-AVSR visual checkpoint](https://github.com/mpc001/auto_avsr) with a 3D convolutional front end, ResNet visual features and Conformer encoder → residual bottleneck adapter → original subword CTC head | First train the adapter on cached encoder features. Then test limited upper-layer tuning if resources permit. Use the checkpoint's matching tokenizer, head and crop pipeline. |
| D. Streaming candidate | Compact visual front end → causal depthwise temporal convolutions → chunked Conformer with cached left context → CTC | Start from compatible pretrained weights where possible. Distill from C on permitted training video. Deploy only if accuracy and sustained CPU throughput pass the live tests. |

The local quantized ONNX graph is an inference artifact. Obtain a compatible trainable PyTorch checkpoint for C and verify its own frozen baseline first. If it differs from A, estimate adaptation gains relative to **frozen C**. If the checkpoint is unavailable, continue A, B and the live interface without claiming that an adapter was trained.

### 3.2 Architecture families worth considering

Use the table as a design space. Choose **one visual front end, one temporal encoder, one output head and one adaptation method** per baseline. Changing several at once makes a result difficult to interpret. The core experiment reuses C. The alternatives below cover the main families relevant to sentence-level visual speech recognition.

| Component | Options | Role and cost in this study |
|---|---|---|
| Classical reference | HOG or DCT features with HMM, landmark trajectories with dynamic time warping | Small diagnostic for isolated words and alignment. Exclude it from the open-sentence ranking. |
| Frame CNN | ResNet-18/34/50, DenseNet, EfficientNet, ConvNeXt, MobileNetV3, ShuffleNetV2 | Compare ResNet-18 with MobileNetV3 if the front end limits CPU speed. Add temporal modeling to every frame-only backbone. |
| Spatiotemporal CNN | 3D stem + 2D ResNet, C3D, I3D, R(2+1)D, 3D ResNet, SlowFast, X3D | Keep C's pretrained stem. A factorized or compact 3D network is a student candidate. Full 3D training needs more video and compute. |
| Recurrent sequence model | GRU, LSTM, BiGRU, BiLSTM, ConvLSTM, pyramidal RNN | Compare **ResNet + GRU** with **ResNet + BiLSTM** on the same cached pre-temporal features. Add LSTM or BiGRU to isolate direction from cell type. Bidirectional encoders require future context. |
| Temporal convolution | Dilated residual TCN, multi-scale TCN, densely connected TCN, depthwise causal TCN | Use a small causal TCN for motion. Test multi-scale filters for fast versus slow articulation. See [DC-TCN](https://arxiv.org/abs/2009.14233) for word-level precedent. |
| Attention and hybrid encoders | Transformer, Conformer, Efficient/Branchformer, Emformer, chunked Conformer | Pretrained Conformer is the main context encoder. Chunked attention or Emformer can bound look-ahead if the entire upstream pipeline also respects the time limit. |
| Video transformers | ViT with temporal pooling, Video Swin, TimeSformer, MViT, VideoMAE-style pretrained encoders | Consider a compatible pretrained checkpoint for a second backbone. Preserve frame resolution for CTC. Clip classification weights alone do not supply a sentence decoder. |
| State-space sequence models | S4, Mamba, bidirectional or convolutional hybrids | Exploratory alternative for long streams. Test operator support and speed on the target CPU before training. |
| Geometry and motion | Normalized landmarks + MLP/GRU/TCN, graph convolution, ST-GCN, graph attention, frame differences, optical flow | Choose landmarks + TCN first. Compare frame differences if contour detection is too costly. Optical flow and graphs require separate timing. |
| Pretrained speech encoders | [AV-HuBERT](https://arxiv.org/abs/2201.02184), [RAVEn](https://arxiv.org/abs/2212.06246), [BRAVEn](https://arxiv.org/abs/2404.02098), [USR 2.0](https://github.com/ahaliassos/usr2), Auto-AVSR | Replicate the primary comparison on one compatible visual-only checkpoint. Record data, tokenizer and training objective for each. Audio during pretraining must be disclosed. |
| Output heads | Character or subword CTC, attention encoder–decoder, joint CTC/attention, RNN-T, Transformer Transducer, phoneme-to-text | Use the same subword CTC head for the primary study. Consider transducers for incremental output and phoneme prediction as an auxiliary task. Compare final text after shared normalization. |
| Language models | Word or subword n-gram, RNN LM, Transformer LM, constrained LLM reranker | Measure beam search alone first. Restrict reranking to actual visual hypotheses. Track insertions and changed names or numbers. [VALLR](https://arxiv.org/abs/2503.21408) motivates a separate language-model comparison. |
| Adaptation | Feature-wise affine scaling, residual bottlenecks, LoRA, learned prompts, prefix tuning, speaker embeddings, partial fine-tuning, episodic meta-learning | Start with affine personalization. Compare one parameter-matched adapter or [speaker prompt](https://arxiv.org/abs/2302.08102) baseline. Reserve episodic optimization for a larger training-speaker pool. |

**Fair comparison of temporal heads.** Cache the sequence immediately after the shared CNN, before a recurrent or attention encoder. Train on the same authorized transcripts with identical preprocessing, tokenization, augmentation schedule, training budget and search width. Report trainable parameters and compute. A GRU added after a frozen full-context Conformer still has access to future frames. If the available data only supports a small probe, label the comparison exploratory.

### 3.3 Fusion catalogue

There are three distinct decisions. Choose the evidence to combine, choose the point in the model where it meets and choose how to combine it. Group variants by the scientific question they answer.

| Evidence streams | What the comparison tests | Principal control |
|---|---|---|
| Mouth appearance + contour motion | Do lip opening, spreading and closing add usable information? | Appearance alone and motion alone |
| Static frames + frame differences or optical flow | Can motion be measured more cheaply or more robustly? | Same crop and temporal sampling |
| Tight mouth + lower face or full face | Does cheek and jaw context help with head pose? | Match pixel budget and hold out speakers to check identity shortcuts |
| Short + long context, fast + slow sampling | Which speaking rates need longer context? | Match look-ahead, update frequency and compute |
| Shallow + deep layers of one encoder | Can local articulation supplement contextual features? | Last layer alone and a parameter-matched projection |
| Frozen + personalized predictions | When should the app trust a new speaker's ten clips? | Global-only, personalized-only and fixed 50/50 combinations |
| Different model families or seeds | Does disagreement correct different words? | Each member, same-family ensemble and comparable single-model cost |
| Visual sequence + language prior | Does context resolve ambiguity or overwrite evidence? | Same visual beam with language weight zero |
| Multiple camera views | How much does a second view help under occlusion? | Separate multi-camera study. The laptop experiment uses one webcam. |

| Fusion stage | Methods to consider | How to test or constrain them |
|---|---|---|
| Early input | Channel stacking, aligned region stacking, difference images, stacked optical flow | Retrain or adapt the input stem. Keep time and crop coordinates synchronized. |
| Intermediate features | Concatenation + projection, sum, mean, max, residual addition, learned scalar weighting | Start with projected concatenation. Normalize each branch first. |
| Multiplicative interactions | Hadamard product, bilinear pooling, compact tensor fusion, low-rank factors | Match projection size and compare against ordinary concatenation. |
| Conditioning | FiLM scale and shift, squeeze-and-excitation, per-channel gating, per-frame reliability gating | Separate static weights, gates driven by content and gates given measured tracking quality. |
| Attention | Temporal attention pooling, co-attention, one-way or bidirectional cross-attention, joint tokens | Use causal masks for live variants. Report extra look-ahead and memory. |
| Multi-level | Feature pyramids, skip connections, learned layer mixtures, multi-stage fusion | Add one fusion point at a time. Remove each branch in turn. |
| Routing | Soft mixtures of experts, sparse top-k routing, confidence switches, fallback cascades | Record how often each expert runs and whether one branch dominates. Include all routing overhead. |
| Late frame scores | Arithmetic probability mean, temperature-scaled logit mean, log-linear or product-of-experts pooling, confidence weighting | Require identical output symbols, blank convention and aligned frame times. Calibrate on development speakers. |
| Sequence decisions | N-best rescoring, string voting, word alignment and ROVER, confusion networks, minimum Bayes risk decoding | Use shared text normalization for different tokenizers. Report the best possible N-best WER alongside the selected result. |
| Learned ensemble | Logistic stacking, small meta-network, quality-conditioned weighting | Train on out-of-fold predictions grouped by speaker. Keep final speakers out of blender fitting and weight selection. |
| Language integration | Shallow fusion, deep or cold fusion, second-pass rescoring | Match beam sizes and disclose language data. Keep focus on visually supported words. |
| Training-only transfer | Multi-teacher distillation, feature matching, consistency losses, auxiliary phoneme, viseme or boundary tasks | Report teacher inputs separately. Distillation transfers knowledge into one deployed model. No teacher is needed at inference. |
| Test-time aggregation | Mirror or crop averaging, overlapping-window consensus, checkpoint averaging or weight averaging | Measure every forward pass. Average weights only for compatible checkpoints on the same optimization trajectory. |

Audio, tongue ultrasound, EMG and depth sensors would change the input requirements. A teacher may use permitted auxiliary data during training in a separately reported experiment. Every main test and live prediction sees one RGB video stream with audio disabled.

### 3.4 Proposed appearance and motion model

```mermaid
flowchart TD
    V[Single webcam with timestamps] --> R[Face alignment and time sampling]
    R --> A[Grayscale mouth crop]
    R --> L[Dense lip contour and frame validity]
    A --> E[Frozen visual speech encoder]
    L --> M[Normalized coordinates and velocity]
    M --> T[Small temporal convolution]
    L --> Q[Tracking quality indicators]
    E --> G[Frame-wise gate]
    T --> G
    Q --> G
    E --> F[Residual fusion]
    T --> F
    G --> F
    F --> P[Speaker scale and bias]
    P --> C[Subword CTC and fixed decoder]
    C --> O[Provisional and final captions]
```

1. **Appearance.** Extract the frozen visual encoder output before the CTC projection. Add a shared trainable bottleneck residual. Call its output at time t the vector $a_t$. Keep the pretrained path intact at initialization.
2. **Motion.** The existing detector gives a mouth center. Add a dense lip-contour tracker for the geometry experiment. Normalize lip coordinates by a face-based scale, remove rigid translation and rotation, and append first differences using timestamps. Encode with three 1-D convolution blocks, kernel 3 and dilations 1, 2 and 4. Project the result $m_t$ to the appearance dimension. Use past-only padding for live experiments.
3. **Quality.** Derive $q_t$ from the fraction of valid landmarks, recent tracking gaps, crop clipping, blur and residual head-alignment error. Fit normalization on training speakers. Avoid speaker identity, transcripts, mode labels and future frames as gate inputs. Measure accuracy separately for natural failures and injected tracking errors.
4. **Fusion.** Align motion and quality to the encoder time grid. Let $v_t$ indicate a usable contour. Apply the same hard validity mask in both gated conditions. With brackets denoting concatenation, use

$$
g_t = v_t \, \sigma\bigl(w^\top [a_t,m_t,q_t]+b\bigr),
\qquad h_t = a_t + g_t m_t.
$$

5. **Personalization and text.** Fit speaker-specific scale and bias on enrollment clips only. Feed the transformed sequence to the same frozen CTC projection for both gates.

$$
z_t = W_{\rm CTC}(\gamma_s \odot h_t + \beta_s) + b_{\rm CTC}.
$$

Initialize scale to one and bias to zero. For the content-only control replace $q_t$ by a zero vector of identical shape. Use the same initialization, batches, hard mask, decoder and paired loss. Run a shuffled-quality diagnostic to check whether the timing of the quality values matters. If only contour tracking fails, fall back to appearance. If the face crop fails too, count a failed prediction.

**Cost control.** Cache timestamps, visual features, geometry, validity masks and quality once per split. Store features before the trainable adapter. Train fusion layers from these caches. Process full video again for end-to-end speed and failure tests. A cheaper alternative uses frame differences when a dense tracker consumes too much CPU.

### 3.5 Training recipe for one Kaggle GPU

1. **Preflight on CPU.** Check imports, weights, token IDs, blank index, normalization, video shape and one decode before booking GPU time. Pin package versions and prepare an offline wheel bundle only if needed. Use an explicit manifest path to avoid repeated scans of Kaggle inputs.
2. **Validate the data path.** Start with 32 training clips. Confirm transcripts round-trip through the tokenizer and each CTC target fits the available frames, including repeated symbols. Overfit a few examples to catch alignment or gradient errors. Exclude this diagnostic from reported results.
3. **Cache features once.** Freeze C in evaluation mode. Save pre-head features, lengths, masks, timestamped motion and the checkpoint hash. Use FP16 storage after a parity check. Cached final features support head and adapter training. Recompute features whenever earlier encoder weights or input augmentations change.
4. **Train the adapter.** Start with a 64-dimensional bottleneck, residual connection and zero-initialized output projection. Try AdamW at 0.0001 and 0.0003, length-bucketed batches, mixed precision where stable, FP32 CTC loss and gradient accumulation. Begin with a microbatch of two, then choose the largest safe size after measuring memory. Select checkpoints on development mouthed WER.
5. **Test paired training.** Use `L = L_CTC + λ × L_pair`. Average CTC over both modes. Compute the mean cosine distance between aligned, non-padding adapter features using a fixed alignment from frozen features. Compare λ = 0, 0.05 and 0.1 on development speakers. Track both modes to detect regressions.
6. **Personalize cheaply.** Freeze global weights. Update only a small feature-wise scale and bias on enrollment clips. Choose 5, 10 or 20 gradient steps using development speakers. Reset parameters and optimizer per speaker and draw. Never early-stop on someone's query clips.
7. **Escalate selectively.** If the frozen approach stalls, unfreeze the last encoder block at a smaller learning rate. Test realistic brightness, blur, position and frame-rate perturbations only on training inputs. For D, compare CTC alone with CTC plus teacher distillation at aligned time steps. Quantize only after FP32 export parity.

Use one GPU notebook at a time. Read from `/kaggle/input` and write under `/kaggle/working`. Save resumable checkpoints, manifests, configuration, code version, tokenizer, predictions and runtime logs. Stop failed runs before launching the next. No GPU is required for the initial pilot.

### 3.6 Live pipeline on the laptop

```text
Webcam with timestamps → single-face tracking → aligned mouth crops
    → 25 fps ring buffer → visual activity and capture-quality checks
    → bounded inference queue → subword CTC → provisional text
    → stable word prefix → pause detection → final caption or retry
```

**Measured starting point.** The local Intel Core i5-1235U ran the existing ONNX graph with ONNX Runtime 1.32.0, four intra-op threads and one inter-op thread. Each row is the median of five warm runs after one warm-up on random float32 inputs. These measurements exclude camera capture, alignment, decoding and display. They establish compute cost only.

| Input | Frames | Median model time | Implication |
|---|---:|---:|---|
| 1 second | 25 | 340 ms | Worth testing as a short preview. |
| 2 seconds | 50 | 653 ms | Start with one update per second and measure the whole pipeline. |
| 4 seconds | 100 | 1,446 ms | Reprocessing four seconds every second would accumulate delay. |

**First prototype.** Capture on one thread. Align each frame once, beginning with the current crop normalization. Replace whole-clip interpolation with bounded smoothing and log its look-ahead. Use a two-second rolling window with a one-second hop. Allow one pending job and replace stale pending work with the latest window. Keep capture running during inference. Fall back to end-of-phrase decoding if sustained throughput fails.

**Caption behavior.** Show tentative words in gray. Match overlapping hypotheses by approximate token time and text so repeated words survive. Commit only complete words stable across consecutive updates. On a pause, initially 600 ms, run a final pass over the buffered phrase and reconcile the uncommitted suffix. Split long phrases at stable boundaries before the current 12-second limit. Test continuous speech, repeated words and pauses inside sentences. Clear state when the face disappears or changes.

**Streaming model.** Rolling-window inference gives provisional captions with an offline encoder. For D, test eight-frame chunks and four frames of right context at 25 fps. Cache encoder state and preserve CTC prefix state between chunks. Include crop smoothing, buffering, queue time and finalization in latency. Verify that changes to future frames beyond the permitted look-ahead cannot change committed output.

**False captions.** Include still faces, head motion, laughter, chewing, multiple faces and no face. Train or tune a visual activity gate on development footage. Never use audio to decide speech activity. Suppress output on poor tracking and show a clear retry message. The user must be able to pause capture and clear text.

## 4. Benchmarking and acceptance criteria

### 4.1 Published reference points

These are **visual-only WER percentages** from the same independent evaluation, [Kwak et al., LRS-VoxMM, 2026, Table 2](https://arxiv.org/pdf/2604.27866). Lower is better. Use the original test condition.

| Released system | LRS3 test | WildVSR | LRS-VoxMM dev | LRS-VoxMM test |
|---|---:|---:|---:|---:|
| AV-HuBERT | 27.20 | 51.67 | 59.69 | 65.80 |
| Auto-AVSR | 20.61 | 38.36 | 47.36 | 55.15 |
| Llama-AVSR | 24.31 | 49.22 | 62.88 | 70.71 |

The same Auto-AVSR system scored 20.61% on LRS3 and 55.15% on LRS-VoxMM test. This is why a webcam target needs a measured webcam baseline. The local INT8 export uses a different decoding setup. The table supplies no exact-sentence accuracies. WER alone cannot determine them.

### 4.2 Experiments in order

| ID | Question | Matched comparison |
|---|---|---|
| E0 | Does the input pipeline work? | Saved clips versus timestamped replay of those clips, with the same crop pipeline. Inspect dropped frames, blanks and failures. |
| E1 | What is the silent articulation gap? | Frozen A on the same speakers and prompts in spoken and mouthed modes. Separate words, read sentences and self-composed messages. |
| E2 | How much can decoding improve? | A greedy versus B beam versus B with language model, using identical frame scores. |
| E3 | Can we generalize to unseen people without enrollment? | Frozen C versus C with a global CTC adapter versus C with paired training. Use identical speakers, clips, decoding and training budgets. |
| E4 | What does personalization add? | Best global model at 0, 1, 5 and 10 shots. Compare enrollment policies at matched durations, then paired versus unpaired enrollment. Keep the query set fixed. |
| E5 | What is the price of live operation? | Offline decoding, rolling windows and D on identical timestamped streams. Repeat with confidence gating disabled and enabled. Include an actual ten-minute continuous webcam run. |
| E6 | Does the improvement transfer? | Freeze the primary pair, controls, training seeds and scoring rules on development data. Evaluate the planned contrasts once on fresh webcam speakers and available external test sets. Report each corpus independently. |

### 4.3 Scorecard

- **Primary research outcome.** Mean per-speaker WER on silently mouthed, unseen sentences. Compute each speaker's WER as `100 × (substitutions + deletions + insertions) / reference words`. Also report pooled corpus WER, character error rate and error counts. Use the official scoring rules for external benchmarks.
- **Sentence and word recovery.** Exact sentence accuracy is the fraction of utterances whose entire normalized text matches. Report correct/total, sentence error rate and isolated-word exact accuracy. For each comparison count corrected sentences, newly broken sentences and unchanged outcomes. Report name, number and negation errors separately.
- **Reliability.** Score the full set first, treating failures, blanks and retries as empty hypotheses. Also give accepted-only WER with coverage, non-speech false captions per minute and a risk-versus-coverage plot. Score continuous transcripts without supplying true cut points to the running model.
- **Live behavior.** Record median and p95 time from visible onset to first partial and from manually annotated visible endpoint to final text. Measure revisions per 100 displayed words, dropped frames, peak RAM, CPU use, queue age and real-time factor. Include all repeated inference work in total processing time divided by stream duration. Report cold start separately.
- **Uncertainty.** Use three training seeds for the final short list if compute permits. Use five fixed draws for random few-shot comparisons where distinct subsets exist. Average draws within each speaker before 2,000 paired speaker bootstrap resamples. Keep paired modes together. Publish per-speaker results and 95% intervals. Do not count multiple draws as independent speakers.

### 4.4 Provisional targets

These are engineering and research decisions to revisit on development data before freezing the test protocol. They are not predicted scores or publication criteria.

| Milestone | Initial target | If missed |
|---|---|---|
| Capture | At least 25 delivered fps and valid tracking on at least 95% of frames in controlled lighting | Fix camera, lighting and alignment before using GPU time. |
| Generalization | At least 10% relative reduction in mouthed WER versus frozen C on unseen development speakers, with no more than 2 percentage points worse spoken WER | Examine error types and paired alignment. Keep the simpler baseline if needed. |
| Personalization | At least 3 percentage points more exact sentences at ten shots versus zero shots on the same queries | Report the full shot curve and retain zero-shot as default. |
| Live captions | At least one preview update per second during activity, real-time factor below 0.8, p95 endpoint-to-final delay at most 2 s and no growing backlog for ten minutes | Reduce overlapping work, switch to D or label the feature end-of-phrase transcription. |
| Live accuracy and reliability | Within 5 WER points of the same model offline, at least 90% utterance coverage and at most one false caption per ten minutes of non-speech | Revisit endpointing and confidence calibration. Report raw failures and coverage alongside filtered scores. |

### 4.5 Which models actually go in the paper?

The [experiment register](EXPERIMENT_REGISTER.csv) contains 33 planned comparisons. Its 18 core rows include data checks, cached rescoring, replay and evaluation. Several rows reuse a trained model. Run the core rows before considering extensions.

| Paper question | Runs | What is held fixed |
|---|---|---|
| Can motion help at all? | F00 appearance, F01 motion, F02 concatenation, F03 fixed residual | Same training speakers, query clips, vocabulary and decoder. F01 needs its own trained projection and is a diagnostic. |
| Does tracking quality help beyond a learned gate? | F04–F07 factorial comparison below | Same cached encoder, motion TCN, masking, parameter shapes, enrollment clips and training budget |
| Does quality help for the expected reason? | F08 shuffled quality, F10 missing landmarks | Keep appearance unchanged. Compare natural tracking failures with controlled corruption. |
| Can a simpler fusion match the result? | F09 mean of global and personalized F00 posteriors | Same timestamped inputs, output tokens and decoding |
| Does personalization survive a day change? | P01, T00 | Same enrollment day, disjoint query day and new sentences |
| Are useful captions fast enough? | L00, L01 | Same recorded streams and laptop power mode, followed by a timed camera run |

**Factorial ablation.** Use a two-by-two design to avoid crediting the gate for gains due to paired training.

| Gate inputs | CTC alone | CTC plus paired alignment |
|---|---|---|
| Appearance, motion and shared validity mask | F04 | F06 |
| Same inputs plus measured tracking quality | F05 | F07 |

Compare F07 with F06 first. Then report F05 versus F04, F06 versus F04 and F07 versus F05. Estimate the interaction as the improvement from adding quality under paired training minus the improvement under CTC alone. Use one common nonzero alignment weight for F06 and F07 selected on development data. Keep the same paired batches in all four cells. Use greedy CTC with no external language model for this table.

**Mechanism check.** On development streams remove 0%, 10% and 30% of valid landmarks using identical random masks or contiguous gaps for each model. Also jitter valid points without changing the hard mask so the quality gate has a chance to respond. Recompute motion and quality after each perturbation. Plot mean gate weight, WER and complete failures against severity. Analyze real pose, blur and tracking gaps separately. Report how often the gate ignores the motion stream even on clean clips.

**Run order on Kaggle.** Use the same cache for F00–F07 and execute each variant sequentially. First run one seed on development data to catch defects. Record wall time, peak GPU memory and disk use before scheduling repeats. Reserve three paired seeds for F04–F07. If the budget is tight, drop optional runs first. Once the primary experiment works, prioritize R04, a second visual speech encoder, over another sweep of fusion weights.

**Final evaluation boundary.** T00 includes F00, F02, F03 and the four factorial models at zero and ten clips. The ten-clip F07 versus F06 contrast is primary. The remaining tests are secondary. Keep the one- and five-clip curves, motion-only probe, decoder search and synthetic stress tests on development speakers unless additional tests are registered before the final evaluation. Label each figure with its split. If the external corpus lacks separate enrollment sessions, run T01 at zero shots only.

### 4.6 Locked statistical analysis

1. **Population and endpoint.** Use the 20 new, silently mouthed read sentences for each final speaker in session two. The primary evaluation uses full utterances to separate recognition from endpoint detection. Report live recognition independently. The fixed enrollment set consists of the same five prespecified prompts in both modes, giving ten clips per person. Fit only scale and bias using CTC during enrollment. Keep the paired loss in global training.
2. **Paired effect.** For each speaker compute WER(F06) minus WER(F07) in percentage points. Average over matched seeds within speaker, then average equally across speakers. Positive values favor the quality input. Report all speaker differences, the paired 95% interval and absolute WER for each arm. Do not choose a seed using test results.
3. **Recruitment.** Before viewing final outcomes, choose a smallest meaningful improvement and simulate the precision of the paired difference using development-speaker variation. For illustration, a paired standard deviation of six WER points and a target improvement of three points imply roughly 32 independent test speakers under a normal approximation for 80% power at a two-sided 5% level. These are hypothetical inputs. If only 12 are available, emphasize uncertainty and replication needs.
4. **Secondary outcomes.** Report exact sentences gained and lost, pooled WER, performance by mode and length, and streaming costs. Label exploratory contrasts clearly. If testing a family of secondary hypotheses, prespecify the family and use a Holm correction. Report variation across repeated prompts where the same text is shared by many people.
5. **Stronger conclusion.** Supporting the proposed mechanism requires a meaningful primary gain and consistent evidence from tracking diagnostics. Establish practical value by comparing with F00 and F03 as well. If F07 ties F06, report the uncertainty. If simpler alternatives perform equally well within the budget, deploy the simpler one.

## 5. Implementation schedule

| Phase | Proposed files inside this folder | Completion check |
|---|---|---|
| Days 1–3 | `configs/baseline.yaml`, `src/evaluate.py`, `reports/pilot.csv` | Run the existing reader on the 40 pilot clips. Produce a crop montage, separate mode scores and failure log. |
| Week 1 | `src/capture.py`, `src/live.py`, `tests/test_replay.py` | Demonstrate changing partial captions, stable final text and a bounded queue. Measure real CPU latency. |
| Week 2 | `src/manifest.py`, `src/ctc_beam.py`, `notebooks/01_preflight.ipynb` | Verify corpus rights, data splits, tokenizer and frozen checkpoint. Complete E0–E2. |
| Weeks 3–4 | `notebooks/02_cache.ipynb`, `notebooks/03_adapt.ipynb`, `src/fusion.py`, `src/enrollment.py` | Run E3 and E4 on development speakers after collection. Preserve matched predictions and a reproducible checkpoint. |
| Weeks 5–6 | `notebooks/04_stream.ipynb`, `src/export.py`, `src/stream.py` | Compare E5 variants. Check PyTorch versus ONNX logits, transcript agreement and latency on the laptop. |
| After data collection and model lock | `configs/locked.yaml`, `reports/benchmark.md`, `reports/predictions.csv` | Run E6. Publish WER, exact accuracy, speaker variability, coverage, error transitions and latency with limitations. |

The schedule assumes dataset access and recruitment proceed in parallel. A useful first deliverable is a working CPU caption preview with measured errors for one person. Evidence of generalization requires the independent evaluation cohort.

### First run with existing resources

From this folder in PowerShell, launch the current end-of-phrase reader for a visual check.

```powershell
& "..\.english_env\Scripts\python.exe" "..\english_live.py"
```

For the pilot, follow the [recording instructions](../english_pilot/README.md). Once all 40 files are present at the paths listed in the session-two CSV, run the existing scorer once per participant in a separate pilot folder. The default command below uses the original pilot directory and overwrites its prior score files.

```powershell
& "..\.english_env\Scripts\python.exe" "..\english_pilot\baseline.py"
```

**First decision after the pilot.** If both modes fail with unstable crops, fix capture. If spoken clips work and silent clips fail, prioritize paired adaptation. If offline text is useful and live text lags, prioritize the streaming path. Each decision has a measurable test before the next GPU run.

## 6. Journal manuscript and evidence

### 6.1 Position relative to prior work

| Related work | What already exists | What this study should establish |
|---|---|---|
| [Visual-only normal, whispered and silent speech](https://arxiv.org/abs/1802.06399) and [silent versus modal recognition](https://arxiv.org/abs/2103.00333) | Mode differences have been studied. The second study also considers ultrasound. | Measure session-to-session transfer with one camera, paired prompts and previously unseen sentences. |
| [Two-stream 3D CNNs for word lipreading](https://arxiv.org/abs/1905.02540) and [point-visual fusion](https://arxiv.org/abs/2507.18863) | Multiple visual streams and combinations of landmarks and pixels already exist. | Isolate the additional effect of tracking reliability while keeping appearance, motion and enrollment fixed. |
| [User-dependent padding](https://arxiv.org/abs/2208.04498) and [prompt tuning](https://arxiv.org/abs/2302.08102) | Speaker adaptation can use a small set of user-dependent parameters. | Quantify whether quality information still helps after identical personalization and on previously unseen speakers. |
| [LipLearner](https://arxiv.org/abs/2302.05907) | Few-shot customization of silent commands has been explored on mobile devices. | Measure unrestricted sentence transcription, including substitutions, omissions and insertions. |
| [Efficient lipreading](https://arxiv.org/abs/2007.06504) and [streaming audiovisual recognition](https://arxiv.org/abs/2211.02133) | Lightweight recognition and chunked processing have precedents. | Report sustained visual-only caption accuracy, correction frequency, coverage and delay on a named CPU. |

Before submission, update the literature search for recent work on reliability gating, visual speech quality, paired silent articulation and speaker adaptation. Record search date, version, language, modality and evaluation split. Check peer-reviewed versions of preprints. The comparison above identifies a question to investigate and cannot establish a first-ever claim.

### 6.2 Manuscript outline

| Section | Main evidence |
|---|---|
| Abstract and introduction | State the user problem, primary contrast, participant count, WER difference with interval, exact sentence accuracy and measured live delay. Write the abstract after analysis. |
| Related work | Separate video-only testing from audiovisual testing, spoken from silent articulation and command classification from open sentence recognition. |
| Data and ethics | Participant flow, collection protocol, permissions, withdrawals, split audit, prompt overlap, accents, devices and exclusions. Obtain any required ethics review before collecting research recordings. |
| Methods | Reproducible gate equations, tensor shapes, masks, timing, learning objectives, model provenance and enrollment procedure. |
| Results | Lead with the paired primary outcome. Then report the factorial ablation, few-shot curve, simpler baselines, failures and live performance. |
| Discussion | Explain who benefited, when fusion failed, ambiguous words, prompt effects, data limits and practical costs. Limit each conclusion to the tested domain. |
| Supplement | Complete experiment register, seeds, configs, reproducible scoring code, normalization tests, resource measurements and permitted aggregate data. |

### 6.3 Required figures and tables

1. **Cohort and split diagram.** Show speaker counts, two sessions, both articulation modes, enrollment and query separation.
2. **Architecture figure.** Draw both branches, validity and quality inputs, residual gate, adapter and decoder. Mark frozen layers, trainable layers and future context.
3. **Per-speaker effect plot.** Show paired F06 and F07 results and confidence intervals. Include participants whose results worsened.
4. **Few-shot curves.** Plot WER and exact sentence accuracy at 0, 1, 5 and 10 clips. Label unique prompts, durations and recording modes.
5. **Mechanism and deployment plots.** Show gate values by tracking quality and a WER versus p95 latency plot with caption coverage.
6. **Tables.** Include a protocol-aware prior-work comparison, data inventory, main results, factorial ablations, error transitions and hardware cost. Include trainable parameters, model size, GPU hours and peak memory.

### 6.4 Submission decision

An initial venue to evaluate is [Speech Communication](https://www.isca-speech.org/Publications) if the central evidence concerns articulation, adaptation and caption usefulness. Choose the venue after the results clarify the contribution. Check the selected journal's current submission, disclosure, data and ethics instructions at that time.

The six-week engineering schedule covers a prototype. Recruitment, replication and manuscript preparation have separate timelines. A journal submission should include a locked speaker-held-out comparison, transparent uncertainty, meaningful controls, and either an independent data source or an explicit account of why transfer remains untested. Keep the earlier GRID study separate and cite any overlapping materials appropriately. No WER threshold or number of architectures guarantees acceptance.
