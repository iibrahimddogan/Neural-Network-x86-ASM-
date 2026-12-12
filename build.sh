#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

mkdir -p build

echo "[1/3] Assembling x86-64 AVX2/FMA kernels (src/kernels_x86_64.S)..."
g++ -c src/kernels_x86_64.S -o build/kernels_x86_64.o

echo "[2/3] Compiling C++ sources (-std=c++17 -O2)..."
g++ -std=c++17 -O2 -Wall -Wextra -c src/Neural_Network.cpp -o build/Neural_Network.o
g++ -std=c++17 -O2 -Wall -Wextra -c src/main.cpp -o build/main.o

echo "[3/3] Linking hybrid binary -> build/nn_hybrid..."
g++ build/Neural_Network.o build/main.o build/kernels_x86_64.o -o build/nn_hybrid

echo ""
echo "Build succeeded! Binary: $SCRIPT_DIR/build/nn_hybrid"
echo "Examples:"
echo "  ./build/nn_hybrid verify"
echo "  ./build/nn_hybrid test"
echo "  ./build/nn_hybrid bmp"
echo "  ./build/nn_hybrid bench"
