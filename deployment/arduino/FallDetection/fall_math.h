// Pure arithmetic shared by FallDetection.ino and the host test harness
// (deployment/validation/host_harness/). No Arduino dependencies.
#ifndef FALL_MATH_H
#define FALL_MATH_H

#include <math.h>
#include <stdint.h>

#include "normalization_params.h"

// z-score one raw sample [ax, ay, az, gx, gy, gz] (g, deg/s) into the 7 features
// used in training: Accel XYZ, Gyro XYZ, Accel magnitude.
inline void normalizeSample(const float raw6[6], float out[NUM_FEATURES]) {
  const float mag = sqrtf(raw6[0] * raw6[0] + raw6[1] * raw6[1] + raw6[2] * raw6[2]);
  const float raw[NUM_FEATURES] = {raw6[0], raw6[1], raw6[2], raw6[3], raw6[4], raw6[5], mag};
  for (int f = 0; f < NUM_FEATURES; f++) out[f] = (raw[f] - FEATURE_MEAN[f]) / FEATURE_STD[f];
}

inline int8_t quantizeValue(float x, float scale, int zero_point) {
  long q = lroundf(x / scale) + zero_point;
  if (q < -128) q = -128;
  if (q > 127) q = 127;
  return (int8_t)q;
}

// Copy a ring buffer (head = oldest sample) into the int8 model input, oldest first.
inline void fillModelInput(const float buf[][NUM_FEATURES], int head, int8_t* in,
                           float scale, int zero_point) {
  for (int t = 0; t < WINDOW_SIZE; t++) {
    const float* row = buf[(head + t) % WINDOW_SIZE];
    for (int f = 0; f < NUM_FEATURES; f++)
      in[t * NUM_FEATURES + f] = quantizeValue(row[f], scale, zero_point);
  }
}

// Mean squared reconstruction error over all WINDOW_SIZE x NUM_FEATURES values,
// float (un-quantised) normalised input vs dequantised model output.
inline float reconstructionMse(const float buf[][NUM_FEATURES], int head, const int8_t* out,
                               float scale, int zero_point) {
  float sse = 0.0f;
  for (int t = 0; t < WINDOW_SIZE; t++) {
    const float* row = buf[(head + t) % WINDOW_SIZE];
    for (int f = 0; f < NUM_FEATURES; f++) {
      const float d = row[f] - (out[t * NUM_FEATURES + f] - zero_point) * scale;
      sse += d * d;
    }
  }
  return sse / (WINDOW_SIZE * NUM_FEATURES);
}

#endif
