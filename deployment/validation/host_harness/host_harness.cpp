// Host (x86/Linux) harness that runs the *firmware's* inference path off-device:
// the same TFLite Micro library sources the Arduino build uses, the same model
// byte array (model_data.cpp), the same op resolver list, and the same arithmetic
// (fall_math.h). Used by run_host_harness.py to cross-check against Python.
//
// Modes (binary little-endian files written by run_host_harness.py):
//   windows <in.bin>  : int32 N, then N x 50 x 7 float32 normalised windows
//                       -> prints one MSE score per window
//   stream  <in.bin>  : int32 F files; per file int32 S, then S x 6 float32 raw
//                       samples [ax,ay,az,gx,gy,gz]. Replays them through the
//                       firmware's ring buffer: inference after 50 samples, then
//                       every 25 -> prints "file,sample_index,score"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"

#include "fall_math.h"
#include "model_data.h"

#define TENSOR_ARENA_SIZE (16 * 1024)  // keep equal to FallDetection.ino
#define HOP_SAMPLES 25

alignas(16) static uint8_t arena[TENSOR_ARENA_SIZE];

int main(int argc, char** argv) {
  if (argc != 3) {
    fprintf(stderr, "usage: %s windows|stream <file>\n", argv[0]);
    return 2;
  }
  const tflite::Model* model = tflite::GetModel(g_fall_model);
  if (model->version() != TFLITE_SCHEMA_VERSION) { fprintf(stderr, "schema mismatch\n"); return 1; }

  static tflite::MicroMutableOpResolver<7> resolver;  // same list as the sketch
  resolver.AddConv2D(); resolver.AddMaxPool2D(); resolver.AddMul(); resolver.AddAdd();
  resolver.AddPad(); resolver.AddReshape(); resolver.AddConcatenation();

  static tflite::MicroInterpreter interp(model, resolver, arena, TENSOR_ARENA_SIZE);
  if (interp.AllocateTensors() != kTfLiteOk) { fprintf(stderr, "AllocateTensors failed\n"); return 1; }
  TfLiteTensor* in = interp.input(0);
  TfLiteTensor* out = interp.output(0);
  fprintf(stderr, "arena_used_bytes=%zu in=%g/%d out=%g/%d\n", interp.arena_used_bytes(),
          in->params.scale, (int)in->params.zero_point, out->params.scale, (int)out->params.zero_point);

  FILE* fp = fopen(argv[2], "rb");
  if (!fp) { perror("open"); return 1; }
  static float buf[WINDOW_SIZE][NUM_FEATURES];

  auto infer = [&](int head) -> float {
    fillModelInput(buf, head, in->data.int8, in->params.scale, in->params.zero_point);
    if (interp.Invoke() != kTfLiteOk) { fprintf(stderr, "Invoke failed\n"); exit(1); }
    return reconstructionMse(buf, head, out->data.int8, out->params.scale, out->params.zero_point);
  };

  int32_t n;
  if (fread(&n, 4, 1, fp) != 1) return 1;
  if (!strcmp(argv[1], "windows")) {
    for (int w = 0; w < n; w++) {
      if (fread(buf, sizeof(buf), 1, fp) != 1) return 1;
      printf("%.7f\n", infer(0));
    }
  } else {
    for (int file = 0; file < n; file++) {
      int32_t s;
      if (fread(&s, 4, 1, fp) != 1) return 1;
      int head = 0, since = 0;
      for (int i = 0; i < s; i++) {
        float raw6[6];
        if (fread(raw6, sizeof(raw6), 1, fp) != 1) return 1;
        normalizeSample(raw6, buf[head]);
        head = (head + 1) % WINDOW_SIZE;
        since++;
        if (i + 1 >= WINDOW_SIZE && since >= HOP_SAMPLES) {
          since = 0;
          printf("%d,%d,%.7f\n", file, i, infer(head));
        }
      }
    }
  }
  fclose(fp);
  return 0;
}
