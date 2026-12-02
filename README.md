# Fall Detection: 1D CNN Autoencoder on an Arduino Nano 33 BLE Sense

A wearable fall detection prototype built as a team project at PES University. A small 1D CNN
autoencoder is trained only on normal motion (sitting and walking) recorded with the board's
IMU, and a window is flagged when the model reconstructs it badly. The model runs on the board
as an INT8 TensorFlow Lite Micro model (see [deployment/](deployment/README.md)). It has not yet
been tested on the physical board, and it has never seen a real fall from our own device. A
leakage-free evaluation shows it does not yet generalise to a new recording session. A
benchmark on the public SisFall dataset gives the first real-fall numbers for the method itself.
There, a simple impact-plus-stillness rule beats the autoencoder when one of its thresholds is tuned
on falls; tuned on normal motion only, as the autoencoder is, the best simple rule roughly matches it.
Every number in this README is written by a script to a JSON file in the repository.

> **Prototype only, not a medical or emergency device.**

## Status

| Item | Status |
|---|---|
| Data collection (5 recordings, sitting and walking) | Done |
| Model design, training, hyperparameter sweep | Done |
| Keras to TFLite (float32 + INT8) conversion and validation | Done ([deployment/](deployment/README.md)) |
| Firmware compiles for `nano33ble` | Done ([deployment/](deployment/README.md)) |
| On-board testing (live IMU, LEDs, continuous run) | **Not yet** |
| Leakage-free evaluation on our own data | Done, see [Honest evaluation](#honest-evaluation) |
| Real-fall evaluation | Our device: none. Method on a public dataset: see [SisFall benchmark](#sisfall-benchmark) |

---

## How it works

```
Normal motion  -->  low reconstruction error   -->  no alert
Unusual motion -->  high reconstruction error  -->  alert (after 2 windows in a row on the board)
```

The autoencoder learns to compress and reconstruct normal IMU windows. Anything unlike the
training data, a fall or simply an activity it has not seen, reconstructs badly and produces a
high mean squared error (MSE). The threshold on that MSE decides what counts as an alert.

## Architecture

```
Input (50 timesteps x 7 features)
    |
[Conv1D 16 filters, k=7] -> BatchNorm -> MaxPool  (50 -> 25)
    |
[Conv1D 8 filters, k=5]  -> BatchNorm -> MaxPool  (25 -> 12)
    |
[Conv1D 4 filters, k=3]  <- Bottleneck            (12 x 4)
    |
[UpSample -> Conv1D 8, k=5]  -> BatchNorm         (12 -> 24)
    |
[UpSample -> Conv1D 16, k=7] -> BatchNorm -> Pad  (24 -> 50)
    |
[Conv1D 7 filters, k=1]  -> Output                (50 x 7)
```

- **Parameters:** 2,939 (INT8 model on the board: 19,680 bytes)
- **7 input features:** Accel X, Y, Z (g), Gyro X, Y, Z (deg/s), acceleration magnitude

---

## Pipeline and owners

| Stage | Code | Owner |
|-------|------|-------|
| 1. Data collection | [data_collection/](data_collection/) | Sanchita Sunil (TODO: confirm wording) |
| 2. Preprocessing and EDA | [preprocessing/](preprocessing/), [notebooks/](notebooks/) | Samhitha (TODO: full name + link) |
| 3. Model design, training, hyperparameter search | [training/](training/) | Sanchita Sunil (TODO: confirm wording) |
| 4. Testing and synthetic evaluation | [evaluation/synthetic_sanity_check.py](evaluation/synthetic_sanity_check.py) | TODO: name + link |
| 5. TFLite conversion, firmware and validation | [deployment/](deployment/) | Sumukh Kalkura (TODO: link) |
| Leakage-free evaluation and SisFall benchmark | [evaluation/](evaluation/) | |

---

## Quick start

```bash
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS/Linux
pip install tensorflow numpy pandas scipy scikit-learn matplotlib

python preprocessing/preprocess.py          # data/processed/ (windows, splits, norm params)
python training/train_autoencoder.py        # model_output/ (model, threshold, plots)
python training/hyperparameter_search.py    # optional: model_output/experiments/
python evaluation/synthetic_sanity_check.py # evaluation/results/synthetic_sanity_check.json
python evaluation/grouped_split.py          # evaluation/results/grouped_split.json
bash evaluation/sisfall/run_all.sh          # evaluation/results/sisfall.json (downloads ~750 MB)
```

Preprocessing loads the 5 CSV files, resamples to 20 Hz, adds acceleration magnitude, applies
z-score normalisation (training statistics), cuts 50-sample windows with 50 % overlap, and saves
a stratified random 80/20 split. Training uses MSE loss, Adam (lr 1e-3), 50 epochs, batch 32,
early stopping (patience 10) and LR reduction on plateau.

---

## Data summary

- **Source:** Arduino Nano 33 BLE Sense (LSM9DS1 IMU) streamed over BLE
- **Wearing position:** TODO
- **Activities:** sitting (2 recordings), walking (3 recordings)
- **Raw samples:** 29,121 across 5 CSV files
- **Sampling rate:** irregular 12 to 18 Hz, linearly interpolated to 20 Hz
- **Features:** Accel X/Y/Z (g), Gyro X/Y/Z (deg/s), acceleration magnitude
- **Windows:** 1,522 total (1,217 train / 305 val), 50 samples each (2.5 s), 50 % overlap
- **Class balance:** 57 % sitting, 43 % walking (stratified split)
- **Board orientation differs between the two sitting recordings**: mean gravity vector
  (0.55, -0.02, -0.89) g in `sitting1.csv` and (-0.35, 0.65, 0.60) g in `sitting2.csv`.
  This matters for the [honest evaluation](#honest-evaluation).

---

## Training results

These numbers use the original random split of overlapping windows, which leaks (see
[Honest evaluation](#honest-evaluation)). They describe how well the model fits, not how well it
generalises.

### Baseline model (16-8-4 filters, the deployed model)

| Metric | Value |
|--------|-------|
| Parameters | 2,939 |
| Train loss (MSE) | 0.267 |
| Val loss (MSE) | 0.260 |
| Training p99 threshold | 1.333 |
| Val windows above 1.333 | 2.0 % (6/305) |
| Epochs | 50 |

Source: [model_output/threshold.json](model_output/threshold.json),
[model_output/training_history.json](model_output/training_history.json).

### Hyperparameter search, top 5

| Rank | Config | Params | Val loss | Threshold (p99) |
|------|--------|--------|----------|-----------------|
| 1 | filters=(32,16,8), k=(7,5,3), lr=1e-3 | 9,455 | 0.162 | 0.795 |
| 2 | filters=(32,16,8), k=(9,7,5), lr=1e-3 | 12,463 | 0.168 | 0.814 |
| 3 | filters=(32,16,8), k=(7,5,3), lr=5e-4 | 9,455 | 0.200 | 0.937 |
| 4 | filters=(16,8,4), k=(7,5,3), lr=1e-3, batch=16 | 2,939 | 0.212 | 1.033 |
| 5 | **filters=(16,8,4), k=(7,5,3), lr=1e-3 (baseline)** | **2,939** | **0.224** | **1.114** |

Source: [model_output/experiments/experiment_report.txt](model_output/experiments/experiment_report.txt).
The sweep is a separate run from the baseline above, so the baseline's numbers differ slightly.

**The sweep's best configuration (32-16-8) is not the deployed model.** The board runs the
16-8-4 baseline, `model_output/fall_detection_model.keras`; the sweep's best is saved separately
as `model_output/experiments/best_model.keras`. The code and history do not record why the
baseline was kept. Lower validation loss on a leaky split is also weak evidence that the wider
model is better; the SisFall benchmark compares the two directly.

---

## Thresholds

Three thresholds appear in this project. All three are in the same units (MSE on z-scored
windows, deployed normalisation).

| Value | Where it comes from | What it trades off |
|---|---|---|
| **1.333** | 99th percentile of training-window MSE ([threshold.json](model_output/threshold.json)) | Few false alarms on normal data (2.0 % of val windows) but catches only 1.5 % (3/200) of the synthetic falls |
| **0.7799** | Picked during testing against synthetic falls; **shipped in the firmware** | Catches 99.5 % (199/200) of synthetic falls, but flags 9.8 % of val windows and 11.3 % of training windows (Keras) |
| **0.7967** | INT8 equivalent of 0.7799: the INT8 score at the same percentile (88.7th) of training scores | Restores the Keras decisions for the INT8 model: 9.8 % of val windows flagged, 99.5 % of synthetic falls (INT8 at 0.7799 flags 10.5 %) |

Sources: [evaluation/results/synthetic_sanity_check.json](evaluation/results/synthetic_sanity_check.json),
[deployment/validation/validation_results.json](deployment/validation/validation_results.json).

**0.7799 is what the firmware ships, and it is provisional.** It was chosen on the same
validation windows it is evaluated on, against synthetic falls that do not resemble real ones,
and the leakage-free evaluation below shows that on a new recording it flags most normal windows.
The deployment README describes how to set a device-specific threshold from a log of normal
activity ([threshold_from_serial_log.py](deployment/validation/threshold_from_serial_log.py)).

### Synthetic sanity check

[evaluation/synthetic_sanity_check.py](evaluation/synthetic_sanity_check.py) scores the real
validation windows against 200 synthetic "fall" windows. These are synthetic noise windows with a
5-sample block at +3 standard deviations on every feature at once. They check that the pipeline
runs and that the error rises on data unlike the training set. **They are not evidence that real
falls are detected**: a real fall does not move all seven features by 3 standard deviations
together. The generator is seeded, and the results match the deployment validation exactly.

---

## Honest evaluation

The original split cuts 50 % overlapping windows from all five recordings and assigns windows to
train or validation at random, so most validation windows share samples with training windows.
[evaluation/grouped_split.py](evaluation/grouped_split.py) instead holds out one whole recording
per fold (leave one recording out; every fold keeps a sitting and a walking recording in
training), normalises on training recordings only, and retrains the 16-8-4 baseline with the same
hyperparameters. Early stopping watches the last 20 % of each training recording, never the
held-out one.

Results on held-out normal windows (no falls involved; every alert here is a false alarm):

| Split | Normal windows tested | Mean MSE | False alarms at training p99 | False alarms at 0.7799 |
|---|---|---|---|---|
| Random windows (old README, deployed model) | 305 | 0.260 | 2.0 % | 9.8 % |
| Within each recording, split in time 60/20/20 (diagnostic) | 298 | 0.163 | 0.7 % | 2.4 % |
| **Leave one recording out, mean of 5 folds** | 1,516 | 2.461 | **43.8 %** | **69.9 %** |

Pooled over all 1,516 held-out windows the rates are 60.0 % and 79.4 %. Per fold:

| Held-out recording | Windows | Mean MSE | Fold's own p99 | False alarms at own p99 | False alarms at 0.7799 |
|---|---|---|---|---|---|
| sitting1.csv | 390 | 1.028 | 0.818 | 98.2 % | 100 % |
| sitting2.csv | 479 | 8.668 | 1.050 | 100 % | 100 % |
| walking1.csv | 316 | 1.402 | 2.218 | 11.1 % | 82.6 % |
| walking2.csv | 49 | 0.807 | 1.230 | 6.1 % | 49.0 % |
| walking3.csv | 282 | 0.398 | 1.339 | 3.5 % | 17.7 % |

Source: [evaluation/results/grouped_split.json](evaluation/results/grouped_split.json). Each fold
has its own normalisation, so 0.7799 is applied as the same rule, not the exact firmware operating
point.

What this shows:

- **The window overlap on its own is not the main problem.** Splitting each recording in time,
  so no test window shares a sample with a training window, still gives low false-alarm rates.
- **A new recording is.** With only five recordings, the model has learned those sessions, not
  sitting and walking in general. Both sitting folds fail completely because the two sitting
  recordings were made with the board in different orientations (see
  [Data summary](#data-summary)), so each looks unlike anything in the other's training set.
  Walking generalises better: 3.5 % to 11.1 % at each fold's own p99.
- The random split's 2.0 % and 9.8 % therefore overstate how the model will behave on a new
  session. The deployed false-alarm rate on the board is unknown and could be much higher; more
  recordings, across sessions and board placements, are the fix.

---

## SisFall benchmark

**What and why.** Our own data has no falls, so nothing above measures fall detection. SisFall
([Sucerquia, Lopez and Vargas-Bonilla, Sensors 2017, doi:10.3390/s17010198](https://doi.org/10.3390/s17010198))
has 4,505 recordings from 38 people with a waist-worn device at 200 Hz: 23 young adults (SA01 to
SA23) doing 19 ADLs and 15 fall types, 15 elderly people (SE01 to SE15) doing ADLs, and SE06, who
also simulated falls. It uses a different device (ADXL345 accelerometer, ITG3200 gyroscope), worn
at the waist, which may not match how our board was worn, so **this tests the method, an autoencoder trained only on normal
motion, not our board or our trained model.** Every model here is retrained on SisFall.

**Data.** SisFall is licensed CC BY 4.0 by its authors (stated on the official project page). The
official download is offline, so [evaluation/sisfall/download.py](evaluation/sisfall/download.py)
tries it and then fetches a pinned GitHub mirror, checking every file against a hash list built
from two independent mirrors that agree on all 4,505 recordings. The dataset's Readme says 4,510
files; both mirrors have 4,505. Nothing from SisFall is committed.

**Protocol.**
- Same pipeline as ours: ADXL345 accel (g) and ITG3200 gyro (deg/s) as `[ax, ay, az, gx, gy, gz, |a|]`,
  low-pass and decimate 200 to 20 Hz, 2.5 s windows with 50 % overlap, z-score from training subjects.
- By subject, 5 seeded splits of the young adults: 13 train, 4 validation, 6 test. Autoencoders train
  only on training subjects' ADLs.
- Thresholds are set on validation subjects' ADL windows at a 1 % and 5 % false-alarm rate. The rule
  also has a stillness threshold, set two ways. **Tuned with falls**: picked to maximise recall on
  validation subjects' falls, which favours the rule, since the autoencoders never see a fall.
  **Tuned on ADLs only**: no fall data; of all the (impact, stillness) pairs that meet the target on
  validation ADLs, the one where each check alone flags the same share of ADL windows, so the
  false-alarm budget is split evenly. This criterion was fixed before any result was seen. A third
  rule row drops the stillness check and keeps one impact threshold, also tuned on ADLs only.
- A fall trial counts as detected if the firmware's alert logic (2 windows in a row, 10 s cooldown)
  fires between 2.5 s before and 6 s after the impact. False alarms are counted on test subjects' ADLs.
- Mean and standard deviation over the 5 splits.

| Detector | Falls detected, 1 % FAR | Falls detected, 5 % FAR | False alarms per hour, 1 % / 5 % | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|
| Autoencoder 16-8-4 (deployed architecture) | 24 % ± 16 | 70 % ± 27 | 8.0 / 29.1 | 0.949 ± 0.026 | 0.62 ± 0.14 |
| Autoencoder 32-16-8 (sweep best) | 27 % ± 18 | 70 % ± 23 | 8.5 / 29.6 | 0.949 ± 0.026 | 0.63 ± 0.15 |
| Rule: impact + stillness, tuned with falls | 64 % ± 8 | 97 % ± 1 | 11.4 / 48.5 | 0.984 ± 0.006 | 0.90 ± 0.04 |
| Rule: impact + stillness, tuned on ADLs only | 6 % ± 3 | 35 % ± 5 | 12.2 / 51.5 | 0.767 ± 0.018 | 0.39 ± 0.03 |
| Rule: impact only, tuned on ADLs only | 36 % ± 12 | 66 % ± 14 | 10.9 / 36.5 | 0.943 ± 0.022 | 0.69 ± 0.11 |
| Autoencoder 16-8-4 on accel and gyro magnitude only (orientation-free) | 2 % ± 1 | 15 % ± 7 | 8.1 / 32.2 | 0.862 ± 0.022 | 0.33 ± 0.04 |

FAR is the share of validation subjects' ADL windows above the threshold. "Falls detected" is the
share of held-out fall trials with the firmware's 2-window alert. AUCs are window-level: windows
containing the impact against all ADL windows (12 % positives). The rule raises more alerts per
hour than the autoencoders at the same window FAR because its flagged windows are isolated spikes,
each of which becomes an alert, while the autoencoders' flagged windows cluster in long runs (for
example jogging) that the 10 s cooldown merges. Elderly ADLs, false alarms per hour at 1 % / 5 %:
rule tuned with falls 1.2 / 16.0, rule tuned on ADLs only 5.1 / 39.8, impact-only rule 5.3 / 16.7,
deployed autoencoder 8.3 / 27.1. SE06's falls detected at 5 %: 80 %, 27 %, 31 % and 39 % in the
same order. Everything, including the 1-window rule, recall per fall type and the chosen thresholds
per split, is in [evaluation/results/sisfall.json](evaluation/results/sisfall.json).

**How much the ADL-only rule depends on its stillness threshold.** Without falls, nothing says
where the stillness threshold should go: every (impact, stillness) pair that meets the target on
validation ADLs is equally valid. On ADLs the two checks are strongly correlated, so the even split
lands at an impact threshold of about 1.37 g and a stillness threshold (std of |a|) of about
0.015 g at 5 %, which most held-out falls do not pass. Over the whole family (stillness threshold
from 0.005 g to 1 g, or none), held-out fall recall at 5 % FAR ranges from 33 % to 97 %, and at
1 % from 3 % to 65 %. It peaks with the stillness threshold near 0.13 g to 0.4 g, close to what
the fall-tuned rule picks (0.15 g to 0.2 g). This sweep uses the test subjects, was not used to
choose anything, and is saved under `results_rule_adl_sensitivity` in
[evaluation/results/sisfall.json](evaluation/results/sisfall.json).

![Recall per fall type](evaluation/figures/sisfall_recall_per_fall_type.png)

Also: [ROC curves](evaluation/figures/sisfall_roc.png),
[autoencoder score distributions](evaluation/figures/sisfall_ae_score_distribution.png).
Reproduce with `bash evaluation/sisfall/run_all.sh` (about 1 hour on a 16-core CPU).

**Conclusions.** How the rule is tuned decides the comparison. With its stillness threshold picked
on validation falls, the rule beats both autoencoders: it detects 97 % of held-out fall trials at a
5 % ADL false-alarm rate against 70 %, with a higher AUC and far less variation between splits. A
SisFall fall is a large impact followed by lying still, which is exactly what the rule encodes.
But the autoencoders never see a fall, and tuned the same way, on normal motion only, the rule does
not win: the pre-set ADL-only version detects 35 %, and the simplest version, one impact threshold,
detects 66 % at 5 % (36 % at 1 %, where the autoencoder detects 24 %) with a similar AUC (0.943
against 0.949). So the rule's lead comes from knowing where to put the stillness threshold, which
here took fall data; with no fall data at all, the simplest rule and the autoencoder are roughly
level. The autoencoder only measures "unlike the training ADLs", and vigorous ADLs such as jogging,
stairs and jumps are as unlike as falls, so its threshold must sit high. It is also fragile: in one split a single very vigorous validation subject (SA07) more than
doubled the 5 % threshold and cut that split's recall to 16 %, against 80 % to 85 % in the other
four splits. The autoencoder misses falls that start low and slow
most: backward while seated (F14, 34 %), backward when sitting down (F11, 53 %), lateral while
seated (F15, 55 %), lateral when sitting down (F12, 60 %) and forward while seated (F13, 63 %);
the fall-tuned rule's weakest type is also F13 (87 %). The wider 32-16-8 model is no better than the deployed
16-8-4, and the orientation-free variant is much worse, so removing orientation that way discards
most of what the model relies on. At these operating points every detector raises many false
alarms per hour on SisFall's short, transition-heavy ADL trials, so none of these numbers is a
real-world false-alarm rate.

---

## Limitations

The deployment README has the device-side list (sampling mismatch, gyro offset, orientation,
toolchain): see [deployment/README.md, Known limitations](deployment/README.md#known-limitations).
In addition:

- **Our own data is too small to say how the model generalises.** Five recordings, two
  activities; on a held-out recording 69.9 % of normal windows exceed 0.7799 (mean of 5 folds).
- **No real falls from our device.** The SisFall benchmark tests the method on a different
  device, sensor range (+-16 g; our board uses +-4 g, so hard impacts would clip) and body
  position (waist), on anti-aliased 20 Hz data; the board samples without that filter.
- **SisFall falls are simulated** by young volunteers (and one judo-trained older adult), and its
  ADLs are short scripted trials, so false alarms per hour there are not real-life rates.
- **The SisFall copy comes from a mirror.** Two independent mirrors agree file for file, but the
  official zip is unavailable to compare against. The dataset Readme says 4,510 files; the copy
  has 4,505.
- **Gyro units follow the SisFall Readme** (0.061 deg/s per count). The ITG3200 datasheet implies
  0.0696, so absolute SisFall gyro values may be about 12 % low; comparisons within SisFall are
  unaffected.
- **The fall-tuned rule used validation falls** to choose its stillness threshold; the
  autoencoders used no falls. The ADL-only rows remove that advantage, but their stillness
  threshold rests on a tie-break with no fall-based justification, and other tie-breaks give 33 %
  to 97 % recall at 5 %. The 5 splits resample the same 23 people, so the standard deviations
  understate uncertainty for a new population.
- **The synthetic sanity check is not evidence of fall detection.**

---

## Project structure

```
Fall-Detection/
|-- data/                              Raw IMU recordings (5 CSVs) + data/processed/ arrays
|   +-- external/                      Downloaded datasets (SisFall), git-ignored
|-- data_collection/                   Arduino BLE streaming sketch + Python receiver
|-- preprocessing/preprocess.py        Load, resample to 20 Hz, normalise, window, random split
|-- notebooks/eda.ipynb                Exploratory analysis
|-- training/
|   |-- train_autoencoder.py           Baseline 16-8-4 model (the deployed one)
|   +-- hyperparameter_search.py       12-config sweep
|-- model_output/                      Trained model, threshold.json, plots, experiments/
|-- evaluation/
|   |-- synthetic_sanity_check.py      Pipeline check on synthetic windows (not real falls)
|   |-- grouped_split.py               Leave-one-recording-out evaluation
|   |-- sisfall/
|   |   |-- download.py, manifest.txt  Fetch + verify SisFall into data/external/SisFall/
|   |   |-- loader.py                  Raw counts -> g, deg/s -> 20 Hz cache
|   |   |-- train.py                   Autoencoders per subject split
|   |   |-- evaluate.py                Rule baseline, thresholds, metrics, figures
|   |   +-- run_all.sh                 Reproduce the benchmark from scratch
|   |-- results/                       JSON written by the scripts above
|   +-- figures/                       Figures written by the scripts above
|-- deployment/                        TFLite conversion, firmware, validation (own README)
|-- .gitignore, .gitattributes
+-- LICENSE
```

---

## Key design decisions

**Why anomaly detection instead of classification?**
Falls are rare and it is unsafe to collect real falls ourselves. Training only on normal data
means no fall data is needed. The cost is that anything unusual, not only falls, raises the score,
so the definition of "normal" has to cover what the wearer actually does.

**Why a 1D CNN instead of an LSTM?**
1D CNNs are cheap on microcontrollers: few parameters, no sequential state, and TFLite Micro
supports Conv1D well. They also pick up local patterns such as impact spikes.

**Why INT8 quantisation?**
The model fits on the nRF52840 either way; INT8 cuts the model to 19,680 bytes and speeds up
inference. INT8 scores run about 3.5 % higher than Keras on normal data, which is why the
INT8-equivalent threshold 0.7967 exists.

## Licence

Code: see [LICENSE](LICENSE). The SisFall dataset is not included in this repository; it is
licensed CC BY 4.0 by its authors (see [SisFall benchmark](#sisfall-benchmark)).
