# Deployment — Nano 33 BLE Sense (Member 4)

On-device fall detection prototype: the trained Conv1D autoencoder
(`model_output/fall_detection_model.keras`) running as a full-INT8 TensorFlow
Lite Micro model on an Arduino Nano 33 BLE Sense / Sense Lite (nRF52840 + LSM9DS1).

> **Prototype only — not a medical or emergency device.** The threshold `0.7799`
> is provisional and was tuned on synthetic falls. Nothing here has been run on
> the physical board yet (see [Status](#status)).

## Status

| Item | Status |
|---|---|
| Keras → TFLite (float32 + full INT8) conversion | Completed and verified |
| Keras vs TFLite validation (Python) | Completed and verified |
| Firmware inference path vs Python (host build of the same TFLM C++ code) | Completed and verified |
| Firmware compiles for `nano33ble` | Completed and verified (cloud toolchain, see notes) |
| Upload + live IMU / LED / continuous-run tests | **Implemented but not hardware-tested** |
| Real-world fall detection performance | **Unknown** — no real fall or device-native data yet |

## Layout

```
deployment/
  arduino/FallDetection/
    FallDetection.ino          sketch: sampling, windowing, inference, alert logic
    fall_math.h                normalise / quantise / MSE (shared with host harness)
    model_data.h, .cpp         INT8 model as a C array        (generated)
    normalization_params.h     mean/std + feature order       (generated)
  conversion/
    convert_model.py           Keras -> .tflite -> C sources
    fall_detection_{float32,int8}.tflite, conversion_report.json
  validation/
    validate_tflite.py         Keras vs TFLite, thresholds, preprocessing sensitivity
    run_host_harness.py        firmware C++ path vs Python INT8 reference
    host_harness/              host build of TFLite Micro + fall_math.h
    threshold_from_serial_log.py   device-specific threshold from a normal-activity log
    validation_results.json, host_harness_results.json
```

## Hardware

- Arduino Nano 33 BLE Sense **(original / Lite, LSM9DS1 IMU)**. A Rev2 board has a
  BMI270/BMM150 IMU and will stop at boot with
  `FATAL: IMU init failed ... Rev2 board (BMI270)?` (red LED blinks twice).
- nRF52840: 1 MB flash, 256 KB RAM.
- Wear the board **in the same position and orientation as during data
  collection**. Accelerometer features are orientation-dependent (e.g. sitting
  windows have Accel_X ≈ 0.6 g, walking ≈ 0.96 g); a different mounting will look
  anomalous.

## Software

| Component | Version used for the verified build |
|---|---|
| Python | 3.13, venv |
| TensorFlow / Keras | 2.21.0 / 3.15.1 |
| arduino-cli | 1.3.1 |
| Arduino Mbed OS Nano Boards core | 4.6.0 (git tag) |
| ARM GCC | xPack 13.3.1 (the IDE core ships 7-2017q4 — see notes) |
| Arduino_LSM9DS1 | 1.1.1 |
| Chirale_TensorFlowLite (TFLite Micro) | 2.0.0 |

**Why Chirale_TensorFlowLite?** It is in the Arduino Library Manager and lists
`mbed_nano`; the older `tensorflow/tflite-micro-arduino-examples` library also
compiles but is not in Library Manager. Neither ships a `TILE` kernel — see
[Model conversion](#model-conversion).

## Model conversion

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install tensorflow numpy pandas scikit-learn
python deployment/conversion/convert_model.py
```

- Representative dataset: all 1,217 `X_train` windows, fixed order (deterministic;
  re-running produces a byte-identical `.tflite`).
- INT8 input: scale `0.0950576`, zero point `18`; output: scale `0.0764568`, zero point `11`.
- Sizes: float32 25,032 B, **INT8 19,680 B**.
- Ops: `ADD, CONCATENATION, CONV_2D, MAX_POOL_2D, MUL, PAD, RESHAPE` — exactly the
  seven registered by the sketch's `MicroMutableOpResolver<7>`.
- **One graph change, same trained weights:** Keras `UpSampling1D` lowers to `TILE`,
  which neither Arduino TFLM library implements. The script rebuilds the network
  from the *trained layer objects* and expresses each upsampling as
  `Reshape → Concatenate → Reshape` (repeat every timestep twice). Output of the
  rebuilt graph vs the saved model: max |diff| = **0.0**. Nothing was retrained.
- The script also writes `normalization_params.h` straight from
  `data/processed/norm_params.json` (header vs JSON max diff 5e-8) and the training
  board's gyro offset (below).

## How detection works on the board

1. Every 50 ms (non-blocking, `micros()` scheduler) read the latest LSM9DS1
   accel (g, ±4 g) and gyro (deg/s, ±2000 dps) — the library defaults the data
   collection sketch used.
2. Features `[ax, ay, az, gx, gy, gz, |a|]`, z-scored with the training mean/std.
3. 50-sample ring buffer (2.5 s). After the first 50 samples, run inference every
   25 new samples (1.25 s, 50 % overlap).
4. Quantise → `Invoke()` → dequantise; score = MSE over all 50×7 values in
   normalised space (float input vs dequantised reconstruction) — the same
   definition as [`evaluation/synthetic_sanity_check.py`](../evaluation/synthetic_sanity_check.py) (formerly `test_model.py`).
5. `score > threshold` → raw anomaly. **Alert** after `CONSECUTIVE_REQUIRED` (2)
   anomalous windows in a row, then a `ALERT_COOLDOWN_MS` (10 s) cooldown.

### Alert behaviour and latency

Each sample sits in exactly two consecutive windows, so a short impact normally
raises two adjacent windows — requiring 2 in a row filters one-window blips at a
cost of **+1.25 s** latency. Worst-case time from an event to an alert is about
2.5 s (window fill) + 1.25 s (confirmation) + inference time. Set
`CONSECUTIVE_REQUIRED 1` to alert on the first anomalous window. The raw score of
every window is always printed, so confirmation never hides data.

| LED | Meaning |
|---|---|
| Green RGB blink | an inference ran (heartbeat, every 1.25 s) |
| Orange (`LED_BUILTIN`) | window above threshold in the last 1 s (raw, debug) |
| Red RGB solid 3 s | confirmed alert |
| Blue RGB | gyro offset capture at boot — keep the board still |
| Red blinking ×2 / ×3 | fatal: IMU / model initialisation failed |

### Gyro offset matching (`GYRO_BIAS_MATCH`, default on)

The board that recorded the training data had a gyro zero-rate offset of about
**(−1.4, +7.81, +2.99) deg/s** (median of 6,435 stationary sitting samples) — that is
why `Gyro_Y` has a training mean of +7.96 deg/s. The model learned that offset as
"normal". Another board has its own offset. At boot the sketch measures this
board's offset while it is still (≤10 s, std < 1 dps) and adds
`training_offset − this_offset` to every gyro reading. If the board never holds
still it prints a warning and uses raw gyro. Send `c` to re-capture.

This is a deliberate deviation from "raw readings in, same as training", made
because the offset is a device artefact. Validation shows why it matters:
removing the training offset from the real validation windows raises the INT8
false-alarm rate at 0.7799 from 10.5 % to 13.1 %. Set `GYRO_BIAS_MATCH 0` for raw
behaviour.

## Compile and upload

### Arduino IDE 2 (macOS) — not yet run by us

1. Boards Manager → install **Arduino Mbed OS Nano Boards**.
2. Library Manager → install **Arduino_LSM9DS1** and **Chirale_TensorFlowLite**.
3. Open `deployment/arduino/FallDetection/FallDetection.ino`.
4. Tools → Board → *Arduino Mbed OS Nano Boards* → **Arduino Nano 33 BLE**
   (this entry covers the Sense / Sense Lite). Select the `/dev/cu.usbmodem…` port.
5. Upload. If the port disappears, double-tap the reset button (bootloader mode,
   orange LED pulses) and upload again.

### arduino-cli — equivalent commands (standard setup, not yet run by us)

```bash
arduino-cli core install arduino:mbed_nano
arduino-cli lib install Arduino_LSM9DS1 Chirale_TensorFlowLite
arduino-cli board list                                  # find the port; FQBN arduino:mbed_nano:nano33ble
arduino-cli compile -b arduino:mbed_nano:nano33ble deployment/arduino/FallDetection
arduino-cli upload  -b arduino:mbed_nano:nano33ble -p /dev/cu.usbmodemXXXX deployment/arduino/FallDetection
arduino-cli monitor -p /dev/cu.usbmodemXXXX -c baudrate=115200
```

### What was actually verified

The build environment used for this PR could not reach `downloads.arduino.cc`, so
the core and toolchain came from GitHub instead: `ArduinoCore-mbed` at tag
`4.6.0` (+ `ArduinoCore-API` 1.5.2) and xPack ARM GCC 13.3.1, with the libraries
cloned from their GitHub repos. Against that setup
`arduino-cli compile -b arduino-git:mbed:nano33ble` succeeded with no warnings in
sketch code:

```
Sketch uses 187656 bytes (19%) of program storage space. Maximum is 983040 bytes.
Global variables use 63976 bytes (24%) of dynamic memory, leaving 198168 bytes for local variables.
```

The released core/IDE uses GCC 7-2017q4, so the first IDE build should be watched
for new warnings and slightly different sizes.

## Memory

| | Bytes |
|---|---|
| Flash, whole sketch (incl. Mbed OS) | 187,656 / 983,040 (19 %) |
| Model flatbuffer (`g_fall_model`) | 19,680 |
| Static RAM, whole sketch | 63,976 / 262,144 (24 %) |
| Tensor arena allocated | 16,384 |
| Arena actually used | 8,256 on the 64-bit host build (≤ on Cortex-M4; the board prints the real value at boot) |

## Serial Monitor (115200 baud)

Boot prints IMU ODR, model size, arena use, quantisation params and the gyro
offsets. Then one line per window:

```
win=12 score=0.1834 thr=0.7799 raw=normal streak=0 state=MONITOR t_inf_us=… overruns=0
```

`state` is `MONITOR`, `ALERT` or `COOLDOWN`; `*** POSSIBLE FALL DETECTED (prototype alert) ***`
follows an alert. `overruns` counts 50 ms ticks that were missed and resynced.
Commands: `h` help, `r` toggle raw CSV stream (`raw,ms,ax,ay,az,gx,gy,gz,amag`),
`c` re-capture gyro offset, `t0.85` set threshold.

## Validation results

All numbers below are reproducible with `validate_tflite.py` and
`run_host_harness.py`; full output is in the two JSON files. INT8 results use
TFLite's reference kernels (the default XNNPACK CPU path rounds differently from
TFLite Micro; the reference kernels match the firmware to ~1e-6).

**Real data** (recorded walking/sitting windows):

| Keras vs | Dataset | mean MSE (Keras → TFLite) | mean rel. MSE diff | Pearson r | decisions agreeing @0.7799 |
|---|---|---|---|---|---|
| float32 TFLite | train / val | identical | 0 % | 1.0 | 100 % |
| INT8 TFLite | train (1,217) | 0.2476 → 0.2522 | 3.5 % | 0.9998 | 99.3 % (9 flips) |
| INT8 TFLite | val (305) | 0.2602 → 0.2651 | 3.5 % | 0.9998 | 99.3 % (2 flips) |

**Synthetic falls** (the [`synthetic_sanity_check.py`](../evaluation/synthetic_sanity_check.py) generator, seeded) — *not real falls*:

| Model @0.7799 | TP | FP | TN | FN | precision | recall |
|---|---|---|---|---|---|---|
| Keras | 199 | 30 | 275 | 1 | 86.9 % | 99.5 % |
| INT8 | 199 | 32 | 273 | 1 | 86.2 % | 99.5 % |
| INT8 @0.7967 (recalibrated) | 199 | 30 | 275 | 1 | 86.9 % | 99.5 % |

(Member 3 reported FN = 0; the generator was unseeded there, so this seeded run
differs by one window.)

**Recalibration.** INT8 scores run ~3.5 % higher on normal data. 0.7799 sits at
the 88.7th percentile of Keras training-window scores; the INT8 score at the same
percentile is **0.7967**, which restores the Keras confusion matrix exactly. The
firmware still defaults to 0.7799 as specified; 0.7967 is the INT8-equivalent if
the team wants decision parity with the Keras evaluation.

**Firmware path.** The host harness runs the sketch's own TFLite Micro library,
model array, op list and `fall_math.h`: per-window score max |diff| vs Python
INT8 ≤ 1e-6 on all three datasets, and ≤ 2.2e-6 when the raw CSVs are streamed
sample-by-sample through the ring-buffer / normalisation / hop logic (1,516
windows, 100 % decision agreement).

**Threshold context.** The training p99 threshold in `threshold.json` (1.3326)
catches only 1.5–2 % of the synthetic falls; 0.7799 is far more sensitive and flags
~12 % of real training windows. Expect frequent raw anomalies during normal
movement; the 2-window confirmation is there for that reason.

## Preprocessing compatibility

| Check | Result |
|---|---|
| Accel units | g on both sides (library default ±4 g) ✔ |
| Gyro units | deg/s on both sides (±2000 dps) ✔ |
| Axis / feature order | `Accel_X,Y,Z, Gyro_X,Y,Z, Accel_Mag`, asserted in conversion ✔ |
| Magnitude | `sqrt(ax²+ay²+az²)` on raw g; training arrays reproduce it to 2e-7 ✔ |
| Normalisation | header = `norm_params.json` (≤5e-8) ✔ |
| Input shape | 1×50×7 int8, checked at boot ✔ |
| MSE definition | same as `evaluation/synthetic_sanity_check.py`, verified in C ✔ |
| Same IMU family | training data came from a Nano 33 BLE Sense (LSM9DS1) ✔ |
| **Sampling** | **differs** — see below ⚠ |
| **Gyro offset** | **board-specific** — handled by `GYRO_BIAS_MATCH` ⚠ |

**Sampling mismatch (largest open risk).** Training data arrived over BLE at an
irregular 12–18 Hz, rounded to 2 decimals, and was *linearly interpolated* to
20 Hz — which smooths it. The board samples a true 20 Hz stream from a 119 Hz
sensor. Replaying the same CSVs with firmware-style sampling (latest reading every
50 ms) instead of interpolation raises the INT8 false-alarm rate at 0.7799 from
12.1 % to **21.2 %** (median score barely moves; the tail grows). Live data will
differ in yet another way, so the deployed false-alarm rate on normal movement is
not known until measured. Recommended fix, in order:
1. Log normal activity on the board (`r` stream, or the score lines) and run
   `threshold_from_serial_log.py` to set a device-specific threshold.
2. Better: record new training data with this sketch's 20 Hz `r` stream and
   retrain, so training and deployment sample identically.

## Known limitations

- No real falls anywhere in the evaluation; recall numbers come from simplistic
  synthetic windows. Real-world detection performance is unknown.
- Validation windows overlap training windows (50 % overlap, random split), so
  "val" is optimistic.
- Only sitting and walking count as "normal" — stairs, running, lying down,
  putting the device on a table, etc. will raise anomalies.
- Sampling mismatch and board orientation (above).
- Threshold 0.7799 is provisional and was selected on the same validation data.
- `c` (gyro re-capture) pauses sampling ~2 s.
- Toolchain for the verified build differs from the IDE's (GCC 13 vs 7).

## Remaining hardware tests (safe, controlled movements only)

1. Boot log: `IMU OK`, accel/gyro ODR 119 Hz, `Model OK`, arena used, gyro offsets.
2. `r`: board flat and still → |a| ≈ 1.00 g, gyro near this board's offset; tilt
   90° → the gravity axis changes accordingly; slow rotation → gyro sign/axis.
3. Still for 1 min: scores low, `overruns=0`, green heartbeat every 1.25 s.
4. Note `t_inf_us` (must be well under 50,000 µs for clean 20 Hz sampling).
5. Worn as in data collection, sit and walk ~5 min each: log scores →
   `threshold_from_serial_log.py`.
6. Shake the board firmly in the hand or drop it a few cm onto a cushion → raw
   anomalies, then `ALERT` + red LED; confirm cooldown suppresses repeats for 10 s.
7. Leave running ≥30 min: no `Invoke failed`, `overruns` not growing.
8. Unplug USB and run from a battery: sketch must not wait on Serial (3 s timeout).

## Regenerating everything

```bash
python deployment/conversion/convert_model.py
python deployment/validation/validate_tflite.py
deployment/validation/host_harness/build.sh ~/Documents/Arduino/libraries/Chirale_TensorFlowLite
python deployment/validation/run_host_harness.py
```

`build.sh` needs `g++`; the macOS default sketchbook is `~/Documents/Arduino`.
