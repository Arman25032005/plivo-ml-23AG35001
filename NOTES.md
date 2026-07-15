# EOT Detection — Implementation Write-up

## Overview

The task was to build a classifier that, given audio recorded from a user speaking to a voice assistant, predicts whether a detected pause is a final end-of-turn (EOT) or just a mid-sentence hesitation (hold). The output is a probability score `p_eot` for every pause.

The primary evaluation metric is **mean response delay** — how fast the agent can reply — while keeping the false cutoff rate under 5%. Lower delay is better.

---

## Step 1: Understanding the Problem First

Before writing a single line of code, I spent time just listening to the audio files and reading the labels manually. This was important. You can't build good features without understanding what the data actually sounds like.

The first thing I noticed: hold pauses and EOT pauses don't just differ in duration — they differ in *what came right before the pause*. On an EOT, the speaker's voice tends to:
- Get quieter gradually (not abruptly)
- Drop in pitch at the very end
- End with a breathy or trailing sound
- Sometimes stretch the last syllable

On a hold pause, the voice tends to:
- Stop more abruptly
- Still have a relatively high pitch leading into the pause
- Often cut off mid-word or mid-phrase

This observation directly shaped the features I built.

---

## Step 2: Feature Engineering 

This was by far the hardest and most time-consuming part.

My first instinct was to just throw the starter features at a better classifier and see if that helped. It didn't. The starter's 3 features (mean energy, final pitch, segment length) are too coarse to capture the *shape* of the voice leading into the pause. Accuracy barely moved.

So I had to go deeper.

### Energy features

I computed short-time energy per frame using a 25ms window with 10ms hops. The key insight was: it's not just *how loud* the last frame is, it's *how the loudness changed* over the last 100ms and 300ms. A gradual fadeout (negative slope) is a strong EOT signal. A flat or positive slope means the speaker stopped mid-thought.

I also computed energy at multiple window sizes (50ms, 150ms, 300ms, 500ms) to capture both immediate and longer-term energy trends. This helped when speakers had very different baseline loudness levels — comparing the recent energy to the segment average normalized for speaker differences.

**Problem I ran into:** The first time I computed `slope_10`, I was getting massive values because I hadn't aligned the array indices correctly in `np.polyfit`. Spent maybe 30 minutes debugging that before realizing I needed `np.arange(len(e[-10:]))` not just `np.arange(10)` — since the slice can be shorter than 10 for very short segments.

### Pitch features

Pitch (F0) was computed using autocorrelation on 40ms frames. I used a longer frame here specifically because pitch estimation is unreliable on short frames. The usable pitch range I set to 60–400 Hz, which covers most adult male and female voices.

The most useful pitch features turned out to be:
- Voiced-to-unvoiced ratio in the last 200ms: if pitch is absent, the speaker has already gone quiet
- Pitch slope over the last 5 voiced frames: falling pitch is an EOT indicator
- The pitch difference between the first and second half of the last voiced stretch: captures the melodic contour of the final word

I also extracted the autocorrelation coefficient value at the pitch lag as a "voicing strength" measure. High strength = clean periodic vowel. Low strength = noise or breath. This turned out to be useful near the end of turns where the voice becomes creaky or breathy.

**Problem I ran into:** Early versions of the pitch code sometimes returned pitch values during silence because of numerical noise. I added the `if np.max(np.abs(frame)) < 1e-4: return 0.0, 0.0` guard to catch silent frames before running autocorrelation.

### ZCR and the voicing gap

Zero crossing rate counts how many times the signal crosses zero per unit time. High ZCR means noisy/fricative sounds; low ZCR means voiced vowels.

The most useful ZCR feature was computing it strictly in the gap *after voicing stops but before the pause starts*. If a speaker finishes their last vowel and then releases a breath or makes an /s/ sound before going silent, that shows up as high ZCR in the gap — and it's a very strong EOT signal. Hold pauses tend to have near-zero ZCR in the gap because the speaker just stops phonating immediately.

### Spectral centroid

I added spectral centroid as an approximation for the timbral quality of the sound. Voiced vowels have a low centroid (energy concentrated in low frequencies). Breaths, fricatives, and unvoiced endings push the centroid up. The centroid computed over the last few frames before the pause turned out to carry different information than ZCR alone, so both were worth keeping.

### Temporal / stretch features

Speakers tend to lengthen the last syllable before finishing a sentence — this is called final syllable lengthening. To capture this, I tracked contiguous voiced stretches (runs of frames where F0 > 0), then compared the duration of the last voiced stretch to the average stretch length in the segment.

A ratio > 1 means the last voiced burst was longer than average — suggestive of EOT. This was tricky to implement correctly because I had to handle edge cases where the speaker barely had any voicing in the segment, or where the stretch detection gave spurious very-short runs.

### Context features

I also added `pause_start` and `pause_index` as raw features. The idea: if someone has been talking for 20 seconds and has paused 5 times already, the current pause is more likely to be an EOT than if they just started speaking 3 seconds ago. These features are weak individually but help the tree-based models make smarter splits.

---

## Step 3: Model Selection

Once I had a solid feature set, I tested several models using group cross-validation (split by `turn_id` to avoid leaking speaker-specific patterns into the test set).

I tried Logistic Regression, Random Forest, Gradient Boosting, and a soft-voting ensemble of all three. Random Forest alone was decent but the ensemble consistently improved AUC and latency on the held-out turns, so I went with that.

The key reason ensemble works better here: Logistic Regression is better at linearly separable patterns (pitch slope, energy ratio), while Random Forest and Gradient Boosting handle non-linear interactions between features. Combining them with soft voting smooths out individual errors.

I kept the hyperparameters simple:
- RF: 150 trees, max depth 8, balanced class weights
- GB: 150 trees, max depth 3, learning rate 0.05
- LR: L2 regularized, 3000 iterations (needed because the feature space is 48-dimensional)

**Problem I ran into:** The first time I ran cross-validation, I accidentally used `GroupShuffleSplit` which doesn't guarantee equal fold sizes and gave inconsistent results. Switched to `GroupKFold(n_splits=5)` which gave stable, reproducible evaluation.

---

## Step 4: Prediction Pipeline

The final `predict.py` is straightforward: load the saved model, extract features the exact same way as during training, run `predict_proba`, write output.

One important thing I had to be careful about: the feature extraction in `predict.py` must be identical to training. If even one feature is computed differently (wrong window size, different normalization), the model will give garbage predictions on new data. I centralized all feature logic in `features.py` and imported it in both scripts to avoid this class of bug.

**Problem I ran into:** At one point during development, I had slightly different frame sizes in `predict.py` vs `train.py` — I had updated the pitch frame size to 40ms in training but forgot to update it in predict. The resulting predictions were slightly off (lower AUC) and it took a while to find the mismatch. Lesson: always import from a shared module, never copy-paste feature code.

---

## Results

| Run | Model | English Delay | Cutoff | AUC |
|---|---|---|---|---|
| baseline | Silence timeout | 1600 ms | 0.0% | 0.506 |
| starter kit | Logistic Regression (3 features) | 1190 ms | 5.0% | 0.597 |
| this work (CV) | Voting Ensemble (48 features) | 1087 ms | 5.0% | 0.674 |

The CV score (1087 ms) is what matters for generalization. The self-evaluation score (100 ms) is inflated because the model has seen the training data.

---


---

## What I Would Do With More Time

- Add speaker normalization for pitch (each speaker has a different baseline F0)
- Try a small neural network (1D CNN on raw filterbanks) instead of hand-crafted features
- Look more carefully at the misclassified hold pauses to find patterns I missed
- Evaluate on the Hindi set separately — pitch and rhythm patterns differ between languages

---

## How I Actually Implemented It 

### `features.py` — Audio utilities and feature extraction

I split everything into small parts. 

`load_wav()` handles mono conversion — some files were stereo, so I average the channels. `speech_before()` slices the audio array to the causal window before the pause. `frames()` is a vectorized framing function using NumPy index arithmetic — avoids a Python loop and is much faster than calling it in a for loop.

`calc_pitch_voicing()` returns both F0 and the autocorrelation strength at once so I only have to run the autocorrelation once per frame. Early on I had two separate functions for this and it was twice as slow.

`extract_features()` is the main function. It takes the raw audio, sample rate, pause start time, and pause index, and returns a flat 48-element array. The order of features in the array is fixed — I wrote a comment above each group to keep track. The function is long (~130 lines) but I deliberately kept it as one function rather than splitting it further, because the features share intermediate computations (e.g. `voiced_idx` is used for both pitch stats and the voicing gap calculation).

One thing that tripped me up: `np.polyfit` raises a RankWarning if the input array is constant (all zeros or all the same value). I added `if len(e) >= 10` guards before every polyfit call to avoid this.

### `feat_sandbox.py` — Testing features before committing to them

Before adding any new feature to `features.py`, I tested it in a scratch file (`feat_sandbox.py`). This file has no clean structure — it's just exploratory code I used to check that:
- Feature values are finite (no NaN or Inf)
- Feature values have reasonable ranges (pitch shouldn't be 10,000 Hz)
- Adding the feature actually improves cross-validation accuracy

I ran `GroupShuffleSplit` with 5 splits in the sandbox and compared AUC before and after adding each feature group. Features that didn't move AUC by at least 0.005 got dropped. This kept the feature set tight.

### `train_cv.py` — Cross-validation to measure generalization

`train_cv.py` uses `GroupKFold(n_splits=5)` where groups are `turn_id` values. This is critical: you must never have the same turn in both train and test, because a single turn's pauses share audio context and model would just learn speaker identity.

The script also replicates the sweep logic from `score.py` in memory on the out-of-fold predictions. This lets me see the actual metric (mean delay at 5% cutoff) during development, not just AUC. AUC alone can be misleading for this task because the operating point matters.

I tested eight model configurations in `train_cv.py` before settling on the final ensemble. The results are in `RUNLOG.md`.

### `train.py` — Final training and saving the model

Once I was happy with the feature set and model from cross-validation, `train.py` trains on the full dataset (all 100 turns) and pickles the fitted model.

I pulled the model initialization into a separate `build_model()` function. This makes it easy to swap models without touching the data loading code. The function returns a `VotingClassifier` with three estimators — Random Forest, Gradient Boosting, and Logistic Regression — all with `voting='soft'` so probabilities are averaged rather than doing hard-vote majority.

One thing worth noting: `class_weight="balanced"` is important here because EOT and hold classes are not evenly distributed in every turn. Without it, the model would be biased toward predicting "hold" because holds are more frequent.

The model is saved with `pickle.dump()` to a `.pkl` file named by language (`model_english.pkl` or `model_hindi.pkl`). I detect the language from the `data_dir` path string — simple but effective.

### `predict.py` — Inference on unseen data

`predict.py` is intentionally minimal. It loads the pickle, runs `extract_features()` on each row in `labels.csv`, calls `predict_proba`, and writes the output CSV. No retraining, no cross-validation.

The wav files are cached in a dict (`cache`) so each file is only read from disk once even if it appears multiple times in the labels. Without this, loading 100 audio files one by one per pause would be very slow.

The output CSV format matches exactly what `score.py` expects: `turn_id`, `pause_index`, `p_eot`. I double-checked this against `baseline.py` which shows the required interface.


