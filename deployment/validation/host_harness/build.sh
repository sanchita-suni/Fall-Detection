#!/usr/bin/env bash
# Build the host harness against the TFLite Micro Arduino library sources.
# usage: build.sh [path/to/Chirale_TensorFlowLite]   (default: ~/Arduino/libraries/Chirale_TensorFlowLite)
# Must be the same TFLite Micro library the sketch is compiled with.
# Output: deployment/validation/host_harness/build/host_harness (git-ignored)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
SKETCH="$HERE/../../arduino/FallDetection"
LIB="${1:-$HOME/Arduino/libraries/Chirale_TensorFlowLite}/src"
OUT="$HERE/build"
mkdir -p "$OUT/obj"

# -DARDUINO selects the same CMSIS-NN kernel registrations as the Arduino build
# (CMSIS-NN falls back to portable C when no Arm DSP extension is present).
FLAGS=(-O2 -w -DARDUINO -DCMSIS_NN -DTF_LITE_DISABLE_X86_NEON
  -I"$LIB" -I"$LIB/third_party/flatbuffers/include" -I"$LIB/third_party/gemmlowp"
  -I"$LIB/third_party/ruy" -I"$LIB/third_party/cmsis_nn" -I"$LIB/third_party/cmsis_nn/Include"
  -I"$LIB/third_party/cmsis/CMSIS/Core/Include" -I"$SKETCH")

# Everything except Arduino-only glue (system_setup uses Serial), unit tests and the
# audio frontend. Test helpers / all_ops_resolver are linked only to satisfy mock_micro_graph.
mapfile -t SRCS < <(find "$LIB/tensorflow" "$LIB/third_party" \( -name '*.cpp' -o -name '*.c' -o -name '*.cc' \) |
  grep -v -e '_test' -e microfrontend -e kissfft \
          -e 'micro/system_setup.cpp' | sort)

OBJS=()
for f in "${SRCS[@]}"; do
  o="$OUT/obj/$(echo "$f" | md5sum | cut -c1-16).o"
  OBJS+=("$o")
  [[ -f "$o" && "$o" -nt "$f" ]] && continue
  case "$f" in
    *.c) gcc -std=c11 "${FLAGS[@]}" -c "$f" -o "$o" ;;
    *)   g++ -std=c++17 -fno-exceptions -fno-rtti "${FLAGS[@]}" -c "$f" -o "$o" ;;
  esac &
  (( $(jobs -r | wc -l) >= $(nproc) )) && wait -n
done
wait
g++ -std=c++17 -fno-exceptions -fno-rtti "${FLAGS[@]}" "$HERE/host_harness.cpp" "$HERE/host_stubs.cpp" "$SKETCH/model_data.cpp" "${OBJS[@]}" -lm -o "$OUT/host_harness"
echo "built $OUT/host_harness"
