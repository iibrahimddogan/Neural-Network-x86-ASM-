#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

mkdir -p build

echo "[1/4] Assembling Zen 5 512-bit AVX-512/FMA3/BMI2 kernels (src/kernels_x86_64_avx512.S)..."
g++ -c src/kernels_x86_64_avx512.S -o build/kernels_x86_64_avx512.o

echo "[2/4] Assembling portable 256-bit AVX2/FMA3 kernels (../src/kernels_x86_64.S) for 3-way comparison..."
g++ -c ../src/kernels_x86_64.S -o build/kernels_x86_64_avx2.o

echo "[3/4] Compiling C++26 sources (-std=c++26 -O3 -march=znver5 -mtune=znver5 -pthread)..."
g++ -std=c++26 -O3 -march=znver5 -mtune=znver5 -pthread -Wall -Wextra -c src/Neural_Network.cpp -o build/Neural_Network.o
g++ -std=c++26 -O3 -march=znver5 -mtune=znver5 -pthread -Wall -Wextra -c src/main.cpp -o build/main.o

echo "[4/4] Linking Zen 5 hybrid binary -> build/nn_zen5..."
g++ -pthread build/Neural_Network.o build/main.o build/kernels_x86_64_avx512.o build/kernels_x86_64_avx2.o -o build/nn_zen5

echo ""
echo "Build succeeded! Binary: $SCRIPT_DIR/build/nn_zen5"
echo "Examples:"
echo "  ./build/nn_zen5 verify"
echo "  ./build/nn_zen5 test"
echo "  ./build/nn_zen5 test --mt"
echo "  ./build/nn_zen5 bmp"
echo "  ./build/nn_zen5 bench"
