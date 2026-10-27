#!/usr/bin/env python3
"""
Convert the trained Keras autoencoder to TensorFlow Lite (float32 + full INT8)
and generate the C/C++ sources used by the Arduino sketch.

Run from the repository root:
    python deployment/conversion/convert_model.py

Inputs (teammates' artefacts, read-only):
    model_output/fall_detection_model.keras
    data/processed/X_train.npy          (normalised windows, used as representative data)
    data/processed/norm_params.json     (z-score constants, feature order)

Outputs:
    deployment/conversion/fall_detection_float32.tflite
    deployment/conversion/fall_detection_int8.tflite
    deployment/conversion/conversion_report.json
    deployment/arduino/FallDetection/model_data.h / model_data.cpp
    deployment/arduino/FallDetection/normalization_params.h
"""

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import tensorflow as tf
import keras

ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "model_output" / "fall_detection_model.keras"
X_TRAIN_PATH = ROOT / "data" / "processed" / "X_train.npy"
NORM_PATH = ROOT / "data" / "processed" / "norm_params.json"

OUT_DIR = ROOT / "deployment" / "conversion"
SKETCH_DIR = ROOT / "deployment" / "arduino" / "FallDetection"

# Feature order the preprocessing pipeline (preprocessing/preprocess.py) produced.
EXPECTED_FEATURES = ["Accel_X", "Accel_Y", "Accel_Z", "Gyro_X", "Gyro_Y", "Gyro_Z", "Accel_Mag"]
WINDOW_SIZE = 50
N_FEATURES = 7

# Ops the sketch registers with tflite::MicroMutableOpResolver. Conversion fails
# loudly if the converted graph needs anything not listed here.
FIRMWARE_OPS = {
    "CONV_2D", "MAX_POOL_2D", "RESHAPE", "EXPAND_DIMS", "SQUEEZE",
    "MUL", "ADD", "PAD", "CONCATENATION", "RESIZE_NEAREST_NEIGHBOR",
    "QUANTIZE", "DEQUANTIZE",
}


def load_inputs():
    norm = json.loads(NORM_PATH.read_text())
    if norm["features"] != EXPECTED_FEATURES:
        sys.exit(f"Feature order mismatch: {norm['features']} != {EXPECTED_FEATURES}")
    if norm["window_size"] != WINDOW_SIZE or norm["target_hz"] != 20:
        sys.exit("norm_params.json window size / rate differs from the firmware assumptions")

    model = keras.models.load_model(MODEL_PATH)
    if tuple(model.input_shape[1:]) != (WINDOW_SIZE, N_FEATURES) or \
       tuple(model.output_shape[1:]) != (WINDOW_SIZE, N_FEATURES):
        sys.exit(f"Unexpected model shapes {model.input_shape} -> {model.output_shape}")

    x_train = np.load(X_TRAIN_PATH).astype(np.float32)
    return model, norm, x_train


def _upsample_by_concat(x, size, name):
    """Exact equivalent of UpSampling1D(size): (T, C) -> (T*size, C) by repeating
    each timestep. Lowers to RESHAPE + CONCATENATION, which TFLite Micro supports
    (UpSampling1D lowers to TILE, which the Arduino TFLM ports do not ship)."""
    t, c = x.shape[1], x.shape[2]
    y = keras.layers.Reshape((t, 1, c), name=f"{name}_r1")(x)
    y = keras.layers.Concatenate(axis=2, name=f"{name}_cat")([y] * size)
    return keras.layers.Reshape((t * size, c), name=f"{name}_r2")(y)


def fixed_batch(model):
    """Rebuild the trained graph with a batch-size-1 input, re-using the trained
    layer objects (identical weights). The only change is that UpSampling1D is
    expressed as reshape+concat; equivalence is checked numerically below."""
    inp = keras.Input(shape=(WINDOW_SIZE, N_FEATURES), batch_size=1, name="input")
    x = inp
    for layer in model.layers[1:]:
        # The saved model is a plain sequential chain (see model_output/model_summary.txt).
        if isinstance(layer, keras.layers.UpSampling1D):
            x = _upsample_by_concat(x, layer.size, layer.name)
        else:
            x = layer(x, training=False) if isinstance(layer, keras.layers.BatchNormalization) else layer(x)
    rebuilt = keras.Model(inp, x, name="fall_detection_b1_tflm")

    probe = np.random.default_rng(0).normal(size=(8, WINDOW_SIZE, N_FEATURES)).astype(np.float32)
    ref = model.predict(probe, verbose=0)
    out = np.concatenate([rebuilt.predict(p[None], verbose=0) for p in probe])
    max_diff = float(np.abs(ref - out).max())
    if max_diff > 1e-5:
        sys.exit(f"Rebuilt graph differs from trained model (max |diff| = {max_diff})")
    fixed_batch.max_diff = max_diff
    return rebuilt


def convert_float(model):
    conv = tf.lite.TFLiteConverter.from_keras_model(fixed_batch(model))
    return conv.convert()


def convert_int8(model, x_train):
    def representative():
        # Every training window, in a fixed order -> reproducible calibration.
        for w in x_train:
            yield [w[np.newaxis, ...]]

    conv = tf.lite.TFLiteConverter.from_keras_model(fixed_batch(model))
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = representative
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    return conv.convert()


def op_names(tflite_bytes):
    interp = tf.lite.Interpreter(model_content=tflite_bytes)
    return sorted({d["op_name"] for d in interp._get_ops_details()})


def io_quant(tflite_bytes):
    interp = tf.lite.Interpreter(model_content=tflite_bytes)
    interp.allocate_tensors()
    i = interp.get_input_details()[0]
    o = interp.get_output_details()[0]
    return {
        "input": {"shape": i["shape"].tolist(), "dtype": i["dtype"].__name__,
                  "scale": float(i["quantization"][0]), "zero_point": int(i["quantization"][1])},
        "output": {"shape": o["shape"].tolist(), "dtype": o["dtype"].__name__,
                   "scale": float(o["quantization"][0]), "zero_point": int(o["quantization"][1])},
    }


def write_model_sources(tflite_bytes, quant):
    lines = []
    for i in range(0, len(tflite_bytes), 12):
        chunk = tflite_bytes[i:i + 12]
        lines.append("  " + ", ".join(f"0x{b:02x}" for b in chunk) + ",")
    (SKETCH_DIR / "model_data.cpp").write_text(
        "// AUTO-GENERATED by deployment/conversion/convert_model.py -- do not edit.\n"
        "// Source: model_output/fall_detection_model.keras (full INT8 quantisation)\n"
        '#include "model_data.h"\n\n'
        f"alignas(16) const unsigned char g_fall_model[] = {{\n" + "\n".join(lines) + "\n};\n"
        f"const unsigned int g_fall_model_len = {len(tflite_bytes)};\n"
    )
    (SKETCH_DIR / "model_data.h").write_text(
        "// AUTO-GENERATED by deployment/conversion/convert_model.py -- do not edit.\n"
        "#ifndef FALL_MODEL_DATA_H\n#define FALL_MODEL_DATA_H\n\n"
        "extern const unsigned char g_fall_model[];\n"
        "extern const unsigned int g_fall_model_len;\n\n"
        "// Quantisation parameters recorded at conversion time (also checked at runtime).\n"
        f"#define MODEL_INPUT_SCALE       {quant['input']['scale']:.10g}f\n"
        f"#define MODEL_INPUT_ZERO_POINT  {quant['input']['zero_point']}\n"
        f"#define MODEL_OUTPUT_SCALE      {quant['output']['scale']:.10g}f\n"
        f"#define MODEL_OUTPUT_ZERO_POINT {quant['output']['zero_point']}\n\n"
        "#endif\n"
    )


SITTING_CSVS = ["sitting1.csv", "sitting2.csv"]


def training_gyro_rest_bias():
    """Zero-rate offset of the gyroscope on the board that recorded the training
    data: median gyro reading over stationary stretches of the sitting
    recordings (rolling 20-sample std < 1 dps on every axis). The training
    distribution has this offset baked in (e.g. Gyro_Y mean ~ +8 dps)."""
    import pandas as pd
    cols = ["Gyro_X", "Gyro_Y", "Gyro_Z"]
    still = []
    for name in SITTING_CSVS:
        g = pd.read_csv(ROOT / "data" / name)[cols]
        still.append(g[g.rolling(20).std().max(axis=1) < 1.0])
    still = pd.concat(still)
    return [float(v) for v in still.median()], len(still)


def write_norm_header(norm):
    mean = ", ".join(f"{norm['mean'][f]:.9g}f" for f in EXPECTED_FEATURES)
    std = ", ".join(f"{norm['std'][f]:.9g}f" for f in EXPECTED_FEATURES)
    bias, n_still = training_gyro_rest_bias()
    bias_s = ", ".join(f"{b:.4g}f" for b in bias)
    (SKETCH_DIR / "normalization_params.h").write_text(
        "// AUTO-GENERATED by deployment/conversion/convert_model.py from\n"
        "// data/processed/norm_params.json -- do not edit by hand.\n"
        "#ifndef FALL_NORMALIZATION_PARAMS_H\n#define FALL_NORMALIZATION_PARAMS_H\n\n"
        "// Feature order (must match training):\n"
        f"//   {', '.join(EXPECTED_FEATURES)}\n"
        "// Units: acceleration in g (LSM9DS1 +/-4 g), gyroscope in deg/s (+/-2000 dps),\n"
        "//        Accel_Mag = sqrt(ax^2 + ay^2 + az^2) in g.\n"
        f"#define NUM_FEATURES {N_FEATURES}\n"
        f"#define WINDOW_SIZE  {WINDOW_SIZE}\n"
        f"#define SAMPLE_RATE_HZ {norm['target_hz']}\n\n"
        f"static const float FEATURE_MEAN[NUM_FEATURES] = {{{mean}}};\n"
        f"static const float FEATURE_STD[NUM_FEATURES]  = {{{std}}};\n\n"
        "// Gyro zero-rate offset (deg/s) of the board that recorded the training data,\n"
        f"// estimated from {n_still} stationary samples of the sitting recordings.\n"
        "// Used only by the optional GYRO_BIAS_MATCH feature in FallDetection.ino.\n"
        f"static const float TRAIN_GYRO_REST_BIAS[3] = {{{bias_s}}};\n\n"
        "#endif\n"
    )
    return bias, n_still


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    SKETCH_DIR.mkdir(parents=True, exist_ok=True)

    model, norm, x_train = load_inputs()
    print(f"Model: {MODEL_PATH.name}  params={model.count_params()}  "
          f"in={model.input_shape} out={model.output_shape}")
    print(f"Representative data: X_train {x_train.shape}")

    f32 = convert_float(model)
    i8 = convert_int8(model, x_train)
    (OUT_DIR / "fall_detection_float32.tflite").write_bytes(f32)
    (OUT_DIR / "fall_detection_int8.tflite").write_bytes(i8)

    ops = op_names(i8)
    unsupported = sorted(set(ops) - FIRMWARE_OPS)
    quant = io_quant(i8)
    print(f"float32 size: {len(f32)} B   int8 size: {len(i8)} B")
    print(f"INT8 ops: {ops}")
    print(f"I/O quantisation: {json.dumps(quant)}")
    if unsupported:
        sys.exit(f"Ops not registered in firmware: {unsupported}")

    report = {
        "source_model": str(MODEL_PATH.relative_to(ROOT)),
        "tensorflow_version": tf.__version__,
        "keras_version": keras.__version__,
        "params": int(model.count_params()),
        "representative_dataset": f"data/processed/X_train.npy, all {len(x_train)} windows, fixed order",
        "float32_tflite_bytes": len(f32),
        "int8_tflite_bytes": len(i8),
        "int8_ops": ops,
        "io_quantization": quant,
        "feature_order": EXPECTED_FEATURES,
        "graph_changes": "UpSampling1D (lowers to TILE, unsupported in Arduino TFLM) re-expressed as "
                         "Reshape+Concatenate; same trained weights",
        "rebuilt_vs_trained_max_abs_diff": fixed_batch.max_diff,
    }
    (OUT_DIR / "conversion_report.json").write_text(json.dumps(report, indent=2) + "\n")

    write_model_sources(i8, quant)
    bias, n_still = write_norm_header(norm)
    report["training_gyro_rest_bias_dps"] = {"value": bias, "n_stationary_samples": n_still}
    (OUT_DIR / "conversion_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print("Wrote .tflite files, conversion_report.json, model_data.{h,cpp}, normalization_params.h")


if __name__ == "__main__":
    main()
