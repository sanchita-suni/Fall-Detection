// Host replacements for the two Arduino-specific hooks the TFLM library expects.
#include <chrono>
#include <cstdint>
#include <cstdio>

#include "tensorflow/lite/micro/debug_log.h"

extern "C" void DebugLog(const char* s) { fputs(s, stderr); }

namespace peripherals {
uint32_t MicrosecondsCounter() {
  using namespace std::chrono;
  return (uint32_t)duration_cast<microseconds>(steady_clock::now().time_since_epoch()).count();
}
}  // namespace peripherals
