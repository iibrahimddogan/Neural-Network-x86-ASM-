# COM3025 – Microprocessors Term Project Report

**Hybrid Neural Network Implementation in C++ and x86-64 Assembly: Portable AVX2/FMA3 and AMD Zen 5 AVX-512 Editions**

- **University:** Karadeniz Technical University – Department of Computer Engineering
- **Course:** COM3025 – Microprocessors (2026 Fall)
- **Student Name:** İbrahim Doğan
- **Student Number:** 443576
- **Target ISAs:** x86-64 AVX2/FMA3 (256-bit) & x86-64 AVX-512F/DQ/BW/VL + BMI2 (512-bit, Zen 5)
- **Test Machine 1:** Intel Core i5-10300H @ 2.50 GHz (Comet Lake, 4C/8T, AVX2/FMA3), Fedora Linux (`g++ -std=c++17 -O2`)
- **Test Machine 2:** AMD Ryzen 9 9950X3D @ 5.75 GHz (Zen 5, 16C/32T, 128 MiB L3, Native 512-bit AVX-512), Fedora Linux (`g++ 16.2.1 -std=c++26 -O3 -march=znver5`)
- **GitHub Repository:** https://github.com/iibrahimddogan/Neural-Network-x86-ASM-

---

## 1. Project Description

This repository contains **two complete hybrid C++ + x86-64 Assembly editions** of a from-scratch MNIST Multi-Layer Perceptron (`784 -> 128 [ReLU] -> 10 [Sigmoid]`) sharing the same pre-trained weights (`data/mnist_model.bin`) and 10,000-image test set:

1. **Edition 1 – Portable x86-64 AVX2/FMA3 (`src/`):** C++17 (`-O2`) + 256-bit AVX2/FMA3 GNU Assembly (`src/kernels_x86_64.S`, 8 routines) targeting widely available x86-64 processors such as Intel Core i5-10300H.
2. **Edition 2 – AMD Zen 5 Fully Optimized (`zen5_avx512/`):** ISO C++26 (`-O3 -march=znver5`, `std::print`, `std::span`, `std::mdspan`, `std::expected`, `std::jthread`, 64-byte aligned zero-allocation scratch buffers) + native 512-bit AVX-512/FMA3/BMI2 GNU Assembly (`zen5_avx512/src/kernels_x86_64_avx512.S`, 14 routines) including opmask (`k1`/`k2`) tails, 4-row GEMV, single-pass `K == 1` outer product, 4×32 ZMM register-blocked GEMM, fused backpropagation (`W^T * g` without transpose & single-pass SGD outer update), 8×8 SIMD transpose, runtime `CPUID+XGETBV` probe, `RDTSCP`, and 32-thread Batch-32 GEMM inference.

---

## 2. Flow Chart

```mermaid
flowchart TD
    S([Start: nn_hybrid / nn_zen5]) --> CLI["Parse CLI & Load Shared data/ (C++17 / C++26)"]
    CLI -->|IDX Header| BSWAP["asm_bswap32 (bswap eax)"]
    CLI -->|HW Probe & Timing| HW["asm_has_avx512 (cpuid+xgetbv) & asm_rdtsc / asm_rdtscp"]
    CLI --> NN["Neural_Network: forward() / backpropagate() / predict_batch_gemm()<br/>MLP 784 -> 128 (ReLU) -> 10 (Sigmoid)"]
    NN --> DEC{"Compute Backend?"}
    DEC -->|CPP| CPP["C++17 -O2 / C++26 -O3 -march=znver5 Reference"]
    DEC -->|Edition 1: AVX2| AVX2["src/kernels_x86_64.S (256-bit YMM)<br/>GEMV 4x ymm · GEMM i-k-j · ReLU · Vec Ops"]
    DEC -->|Edition 2: Zen 5 AVX-512| AVX512["zen5_avx512/...avx512.S (512-bit ZMM + k1/k2)<br/>4-row GEMV · 4x32 GEMM · Fused Backprop · 8x8 Transpose"]
    CPP --> OUT["Verify & Print Metrics (95.16% Accuracy, Max diff, Time, Cycles)"]
    AVX2 --> OUT
    AVX512 --> OUT
    OUT --> E([End])
```

---

## 3. Verification and Performance Results

- **Edition 1 Verification (`./build/nn_hybrid verify`):** 14 / 14 PASS (`max_diff <= 6.10e-05`)
- **Edition 2 Verification (`./zen5_avx512/build/nn_zen5 verify`):** 34 / 34 PASS (`End-to-end Fused Backprop max_diff = 5.96e-08`)
- **MNIST 10,000 Unseen Test Accuracy (`t10k`):** **95.16%** (`9516/10000`) across all CPUs, backends, and thread counts (`max_diff = 2.38e-06`)

### 3.1 Edition 1 (Portable C++17 `-O2` vs. AVX2) Across Two CPUs

| Benchmark Workload | i5-10300H C++ | i5-10300H AVX2 | i5 Speedup | 9950X3D C++ | 9950X3D AVX2 | 9950X3D Speedup |
|---|---:|---:|---:|---:|---:|---:|
| GEMV `128×784` (10k iters) | 917.47 ms | 102.50 ms | 8.95x | 339.36 ms | 29.07 ms | 11.68x |
| GEMM `128×1 × 1×784` (10k) | 951.56 ms | 302.54 ms | 3.15x | 370.30 ms | 77.84 ms | 4.76x |
| GEMM `128×128×128` (200) | 366.03 ms | 35.84 ms | 10.21x | 136.15 ms | 19.00 ms | 7.17x |
| ReLU `100,352` floats (2k) | 62.63 ms | 16.83 ms | 3.72x | 36.77 ms | 6.17 ms | 5.96x |
| **MNIST Inference (10,000 img)** | **958.31 ms** | **115.77 ms** | **8.28x** | **346.24 ms** | **36.91 ms** | **9.38x** |
| Train Fwd+Backprop (1k img) | 445.41 ms | 244.49 ms | 1.82x | 200.39 ms | 121.83 ms | 1.64x |

### 3.2 Edition 2 (Zen 5 Three-Way Comparison on AMD Ryzen 9 9950X3D)

| Benchmark Workload (Ryzen 9 9950X3D) | C++26 `-O3` | AVX2 ASM | Zen 5 AVX-512 | 512 / C++ | 512 / AVX2 | 512 Cycles |
|---|---:|---:|---:|---:|---:|---:|
| GEMV `128×784` (10k iters) | 335.25 ms | 23.13 ms | 22.49 ms | 14.91x | 1.03x | 96 M |
| Outer `128×1 × 1×784` (10k) | 432.66 ms | 74.61 ms | 23.19 ms | 18.66x | 3.22x | 99 M |
| GEMM `128×128×128` (200 iters) | 143.08 ms | 19.87 ms | 3.81 ms | 37.53x | 5.21x | 16 M |
| ReLU `100,352` floats (2k) | 4.02 ms | 4.86 ms | 3.22 ms | 1.25x | 1.51x | 13 M |
| Transpose `128×784` (2k iters) | 449.94 ms | 459.18 ms | 37.02 ms | 12.16x | 12.40x | 159 M |
| MNIST Inference 10k (1T) | 339.73 ms | 25.89 ms | 24.75 ms | 13.73x | 1.05x | 106 M |
| Train Fwd+Backprop 1k (Fused, 1T) | 84.31 ms | 17.99 ms | 4.89 ms | 17.24x | 3.68x | 21 M |
| **MNIST Batch-32 GEMM 10k (1T)** | **374.06 ms** | **77.84 ms** | **10.10 ms** | **37.03x** | **7.71x** | **43 M** |
| **MNIST Batch-32 GEMM 10k (32T)** | **32.76 ms** | **4.57 ms** | **0.93 ms** | **35.20x** | **4.91x** | **4 M** |

### 3.3 End-to-End 10,000 MNIST Inference Progression

| Configuration (95.16% Accuracy) | Time | Throughput | Cumulative Speedup |
|---|---:|---:|---:|
| Intel i5-10300H – Pure C++17 (`-O2`, 1T) | 958.31 ms | 10,435 img/s | 1.00x |
| Intel i5-10300H – Edition 1 AVX2 ASM (1T) | 115.77 ms | 86,378 img/s | 8.28x |
| AMD Ryzen 9 9950X3D – Edition 1 AVX2 ASM (1T) | 36.91 ms | 270,929 img/s | 25.96x |
| AMD Ryzen 9 9950X3D – Edition 2 Zero-Alloc AVX-512 GEMV (1T) | 24.75 ms | 404,040 img/s | 38.72x |
| AMD Ryzen 9 9950X3D – Edition 2 AVX-512 Batch-32 GEMM (1T) | 10.10 ms | 990,099 img/s | 94.88x |
| **AMD Ryzen 9 9950X3D – Edition 2 AVX-512 Batch-32 GEMM (32T)** | **0.93 ms** | **10,752,688 img/s** | **1,030.44x** |

---

## 4. Compilation Scripts

### 4.1 `build.sh` (Edition 1 – Portable AVX2)
```bash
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
```

### 4.2 `Makefile` (Edition 1 – Portable AVX2)
```makefile
CXX      := g++
CXXFLAGS := -std=c++17 -O2 -Wall -Wextra
ASFLAGS  :=

BUILD_DIR := build
TARGET    := $(BUILD_DIR)/nn_hybrid

CPP_SRCS := src/Neural_Network.cpp src/main.cpp
ASM_SRCS := src/kernels_x86_64.S

OBJS := $(BUILD_DIR)/Neural_Network.o $(BUILD_DIR)/main.o $(BUILD_DIR)/kernels_x86_64.o

.PHONY: all clean verify test bmp bench

all: $(TARGET)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/Neural_Network.o: src/Neural_Network.cpp src/Neural_Network.h src/asm_kernels.h | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/main.o: src/main.cpp src/Neural_Network.h src/asm_kernels.h | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/kernels_x86_64.o: src/kernels_x86_64.S | $(BUILD_DIR)
	$(CXX) $(ASFLAGS) -c $< -o $@

$(TARGET): $(OBJS)
	$(CXX) $(OBJS) -o $@

verify: $(TARGET)
	./$(TARGET) verify

test: $(TARGET)
	./$(TARGET) test

bmp: $(TARGET)
	./$(TARGET) bmp

bench: $(TARGET)
	./$(TARGET) bench

clean:
	rm -rf $(BUILD_DIR)
```

### 4.3 `CMakeLists.txt` (Edition 1 – Portable AVX2)
```cmake
cmake_minimum_required(VERSION 3.16)
project(NeuralNetwork_x86_ASM LANGUAGES CXX ASM)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

add_executable(nn_hybrid
    src/Neural_Network.h
    src/asm_kernels.h
    src/Neural_Network.cpp
    src/main.cpp
    src/kernels_x86_64.S
)

target_compile_options(nn_hybrid PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -O2>
)
```

### 4.4 `zen5_avx512/build.sh` (Edition 2 – Zen 5 AVX-512)
```bash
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
```

### 4.5 `zen5_avx512/Makefile` (Edition 2 – Zen 5 AVX-512)
```makefile
CXX      := g++
CXXFLAGS := -std=c++26 -O3 -march=znver5 -mtune=znver5 -Wall -Wextra -pthread
ASFLAGS  :=

BUILD_DIR := build
TARGET    := $(BUILD_DIR)/nn_zen5

OBJS := $(BUILD_DIR)/Neural_Network.o \
        $(BUILD_DIR)/main.o \
        $(BUILD_DIR)/kernels_x86_64_avx512.o \
        $(BUILD_DIR)/kernels_x86_64_avx2.o

.PHONY: all clean verify test test-mt bmp bench

all: $(TARGET)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/Neural_Network.o: src/Neural_Network.cpp src/Neural_Network.hpp src/asm_kernels_avx512.h ../src/asm_kernels.h | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/main.o: src/main.cpp src/Neural_Network.hpp src/asm_kernels_avx512.h ../src/asm_kernels.h | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR)/kernels_x86_64_avx512.o: src/kernels_x86_64_avx512.S | $(BUILD_DIR)
	$(CXX) $(ASFLAGS) -c $< -o $@

$(BUILD_DIR)/kernels_x86_64_avx2.o: ../src/kernels_x86_64.S | $(BUILD_DIR)
	$(CXX) $(ASFLAGS) -c $< -o $@

$(TARGET): $(OBJS)
	$(CXX) -pthread $(OBJS) -o $@

verify: $(TARGET)
	./$(TARGET) verify

test: $(TARGET)
	./$(TARGET) test

test-mt: $(TARGET)
	./$(TARGET) test --mt

bmp: $(TARGET)
	./$(TARGET) bmp

bench: $(TARGET)
	./$(TARGET) bench

clean:
	rm -rf $(BUILD_DIR)
```

### 4.6 `zen5_avx512/CMakeLists.txt` (Edition 2 – Zen 5 AVX-512)
```cmake
cmake_minimum_required(VERSION 3.25)
project(NeuralNetwork_Zen5_AVX512 LANGUAGES CXX ASM)

set(CMAKE_CXX_STANDARD 26)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(Threads REQUIRED)

add_executable(nn_zen5
    src/Neural_Network.hpp
    src/asm_kernels_avx512.h
    src/Neural_Network.cpp
    src/main.cpp
    src/kernels_x86_64_avx512.S
    ../src/kernels_x86_64.S
)

target_compile_options(nn_zen5 PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -O3 -march=znver5 -mtune=znver5>
)

target_link_libraries(nn_zen5 PRIVATE Threads::Threads)
```

---

## 5. Assembly Source Code

### 5.1 `src/asm_kernels.h`
```cpp
#pragma once

#include <cstddef>
#include <cstdint>

#ifdef __cplusplus
extern "C" {
#endif

/// @brief Matrix multiplication C (M x N) = A (M x K) * B (K x N) using x86-64 AVX2 + FMA.
/// Uses a 4-accumulator unrolled GEMV fast path when N == 1 and a cache-friendly i-k-j
/// vectorized GEMM path when N > 1.
void asm_matmul_f32(const float* A, const float* B, float* C, int M, int K, int N);

/// @brief In-place element-wise addition: dst[i] += src[i] (AVX2 vaddps).
void asm_vec_add_f32(float* dst, const float* src, std::size_t n);

/// @brief In-place element-wise subtraction: dst[i] -= src[i] (AVX2 vsubps).
void asm_vec_sub_f32(float* dst, const float* src, std::size_t n);

/// @brief In-place scalar multiplication: dst[i] *= scalar (AVX2 vbroadcastss + vmulps).
void asm_vec_scale_f32(float* dst, float scalar, std::size_t n);

/// @brief In-place branchless ReLU: data[i] = max(0.0f, data[i]) (AVX2 vmaxps).
void asm_relu_f32(float* data, std::size_t n);

/// @brief In-place branchless ReLU derivative: grad[i] = (pre_act[i] > 0.0f) ? grad[i] : 0.0f
/// (AVX2 vcmpps + vandps).
void asm_relu_deriv_f32(float* grad, const float* pre_act, std::size_t n);

/// @brief Hardware byte-swap (32-bit big-endian <-> little-endian) via x86-64 BSWAP instruction.
std::uint32_t asm_bswap32(std::uint32_t value);

/// @brief Reads the serialized x86-64 hardware Time Stamp Counter (LFENCE + RDTSC).
std::uint64_t asm_rdtsc(void);

#ifdef __cplusplus
}
#endif
```

### 5.2 `src/kernels_x86_64.S`
```asm
/*
 * kernels_x86_64.S
 * Hand-tuned x86-64 (System V AMD64 ABI) AVX2 + FMA compute kernels
 * and hardware-specific utilities for the Hybrid Neural Network project.
 *
 * Syntax: GNU Assembler (GAS) with Intel syntax (.intel_syntax noprefix).
 * Target: x86-64 with AVX2 and FMA3.
 */

.intel_syntax noprefix
.text

/* ============================================================================
 * void asm_vec_add_f32(float* dst, const float* src, size_t n)
 *   rdi = dst
 *   rsi = src
 *   rdx = n
 * ============================================================================ */
.globl asm_vec_add_f32
.type asm_vec_add_f32, @function
asm_vec_add_f32:
    cmp     rdx, 8
    jb      .Ladd_tail

.Ladd_vec8:
    vmovups ymm0, [rdi]
    vaddps  ymm0, ymm0, [rsi]
    vmovups [rdi], ymm0
    add     rdi, 32
    add     rsi, 32
    sub     rdx, 8
    cmp     rdx, 8
    jae     .Ladd_vec8

.Ladd_tail:
    test    rdx, rdx
    jz      .Ladd_done

.Ladd_scalar:
    vmovss  xmm0, [rdi]
    vaddss  xmm0, xmm0, [rsi]
    vmovss  [rdi], xmm0
    add     rdi, 4
    add     rsi, 4
    dec     rdx
    jnz     .Ladd_scalar

.Ladd_done:
    vzeroupper
    ret
.size asm_vec_add_f32, .-asm_vec_add_f32


/* ============================================================================
 * void asm_vec_sub_f32(float* dst, const float* src, size_t n)
 *   rdi = dst
 *   rsi = src
 *   rdx = n
 * ============================================================================ */
.globl asm_vec_sub_f32
.type asm_vec_sub_f32, @function
asm_vec_sub_f32:
    cmp     rdx, 8
    jb      .Lsub_tail

.Lsub_vec8:
    vmovups ymm0, [rdi]
    vsubps  ymm0, ymm0, [rsi]
    vmovups [rdi], ymm0
    add     rdi, 32
    add     rsi, 32
    sub     rdx, 8
    cmp     rdx, 8
    jae     .Lsub_vec8

.Lsub_tail:
    test    rdx, rdx
    jz      .Lsub_done

.Lsub_scalar:
    vmovss  xmm0, [rdi]
    vsubss  xmm0, xmm0, [rsi]
    vmovss  [rdi], xmm0
    add     rdi, 4
    add     rsi, 4
    dec     rdx
    jnz     .Lsub_scalar

.Lsub_done:
    vzeroupper
    ret
.size asm_vec_sub_f32, .-asm_vec_sub_f32


/* ============================================================================
 * void asm_vec_scale_f32(float* dst, float scalar, size_t n)
 *   rdi  = dst
 *   xmm0 = scalar
 *   rsi  = n
 * ============================================================================ */
.globl asm_vec_scale_f32
.type asm_vec_scale_f32, @function
asm_vec_scale_f32:
    vbroadcastss ymm1, xmm0
    cmp     rsi, 8
    jb      .Lscale_tail

.Lscale_vec8:
    vmovups ymm2, [rdi]
    vmulps  ymm2, ymm2, ymm1
    vmovups [rdi], ymm2
    add     rdi, 32
    sub     rsi, 8
    cmp     rsi, 8
    jae     .Lscale_vec8

.Lscale_tail:
    test    rsi, rsi
    jz      .Lscale_done

.Lscale_scalar:
    vmovss  xmm2, [rdi]
    vmulss  xmm2, xmm2, xmm0
    vmovss  [rdi], xmm2
    add     rdi, 4
    dec     rsi
    jnz     .Lscale_scalar

.Lscale_done:
    vzeroupper
    ret
.size asm_vec_scale_f32, .-asm_vec_scale_f32


/* ============================================================================
 * void asm_relu_f32(float* data, size_t n)
 *   rdi = data
 *   rsi = n
 * Branchless ReLU: data[i] = max(0.0f, data[i])
 * ============================================================================ */
.globl asm_relu_f32
.type asm_relu_f32, @function
asm_relu_f32:
    vxorps  ymm0, ymm0, ymm0
    cmp     rsi, 8
    jb      .Lrelu_tail

.Lrelu_vec8:
    vmovups ymm1, [rdi]
    vmaxps  ymm1, ymm1, ymm0
    vmovups [rdi], ymm1
    add     rdi, 32
    sub     rsi, 8
    cmp     rsi, 8
    jae     .Lrelu_vec8

.Lrelu_tail:
    test    rsi, rsi
    jz      .Lrelu_done

.Lrelu_scalar:
    vmovss  xmm1, [rdi]
    vmaxss  xmm1, xmm1, xmm0
    vmovss  [rdi], xmm1
    add     rdi, 4
    dec     rsi
    jnz     .Lrelu_scalar

.Lrelu_done:
    vzeroupper
    ret
.size asm_relu_f32, .-asm_relu_f32


/* ============================================================================
 * void asm_relu_deriv_f32(float* grad, const float* pre_act, size_t n)
 *   rdi = grad
 *   rsi = pre_act
 *   rdx = n
 * Branchless ReLU derivative: if (pre_act[i] <= 0.0f) grad[i] = 0.0f
 * ============================================================================ */
.globl asm_relu_deriv_f32
.type asm_relu_deriv_f32, @function
asm_relu_deriv_f32:
    vxorps  ymm0, ymm0, ymm0
    cmp     rdx, 8
    jb      .Lrd_tail

.Lrd_vec8:
    vmovups ymm1, [rsi]
    /* imm8 = 14 (0x0E) = CMP_GT_OQ: 0xFFFFFFFF where pre_act > 0.0f, else 0 */
    vcmpps  ymm2, ymm1, ymm0, 14
    vmovups ymm3, [rdi]
    vandps  ymm3, ymm3, ymm2
    vmovups [rdi], ymm3
    add     rdi, 32
    add     rsi, 32
    sub     rdx, 8
    cmp     rdx, 8
    jae     .Lrd_vec8

.Lrd_tail:
    test    rdx, rdx
    jz      .Lrd_done

.Lrd_scalar:
    vmovss  xmm1, [rsi]
    vucomiss xmm1, xmm0
    ja      .Lrd_keep
    vmovss  [rdi], xmm0
.Lrd_keep:
    add     rdi, 4
    add     rsi, 4
    dec     rdx
    jnz     .Lrd_scalar

.Lrd_done:
    vzeroupper
    ret
.size asm_relu_deriv_f32, .-asm_relu_deriv_f32


/* ============================================================================
 * void asm_matmul_f32(const float* A, const float* B, float* C,
 *                     int M, int K, int N)
 *   rdi = A (M x K, row-major)
 *   rsi = B (K x N, row-major)
 *   rdx = C (M x N, row-major)
 *   ecx = M
 *   r8d = K
 *   r9d = N
 * ============================================================================ */
.globl asm_matmul_f32
.type asm_matmul_f32, @function
asm_matmul_f32:
    test    ecx, ecx
    jle     .Lmm_ret_early
    test    r8d, r8d
    jle     .Lmm_ret_early
    test    r9d, r9d
    jle     .Lmm_ret_early

    /* Zero-extend positive 32-bit dimensions to 64-bit */
    mov     ecx, ecx
    mov     r8d, r8d
    mov     r9d, r9d

    cmp     r9, 1
    jne     .Lmm_gemm

    /* ------------------------------------------------------------------------
     * Fast Path 1: GEMV (N == 1)
     * 4-way unrolled AVX2 + FMA dot product (32 floats per iteration)
     * ------------------------------------------------------------------------ */
    mov     r10, rdi                /* r10 walks sequentially through A */

.Lgemv_row:
    vxorps  ymm0, ymm0, ymm0
    vxorps  ymm1, ymm1, ymm1
    vxorps  ymm2, ymm2, ymm2
    vxorps  ymm3, ymm3, ymm3

    mov     r11, rsi                /* r11 = B base */
    mov     rax, r8                 /* rax = remaining K */

    cmp     rax, 32
    jb      .Lgemv_reduce4

.Lgemv_loop32:
    vmovups     ymm4, [r10]
    vfmadd231ps ymm0, ymm4, [r11]
    vmovups     ymm5, [r10 + 32]
    vfmadd231ps ymm1, ymm5, [r11 + 32]
    vmovups     ymm6, [r10 + 64]
    vfmadd231ps ymm2, ymm6, [r11 + 64]
    vmovups     ymm7, [r10 + 96]
    vfmadd231ps ymm3, ymm7, [r11 + 96]
    add         r10, 128
    add         r11, 128
    sub         rax, 32
    cmp         rax, 32
    jae         .Lgemv_loop32

.Lgemv_reduce4:
    vaddps  ymm0, ymm0, ymm1
    vaddps  ymm2, ymm2, ymm3
    vaddps  ymm0, ymm0, ymm2

    cmp     rax, 8
    jb      .Lgemv_hsum

.Lgemv_loop8:
    vmovups     ymm4, [r10]
    vfmadd231ps ymm0, ymm4, [r11]
    add         r10, 32
    add         r11, 32
    sub         rax, 8
    cmp         rax, 8
    jae         .Lgemv_loop8

.Lgemv_hsum:
    /* Horizontal sum of 8 floats in ymm0 -> xmm0[0] */
    vextractf128 xmm1, ymm0, 1
    vaddps       xmm0, xmm0, xmm1
    vmovshdup    xmm1, xmm0
    vaddps       xmm0, xmm0, xmm1
    vmovhlps     xmm1, xmm1, xmm0
    vaddss       xmm0, xmm0, xmm1

    test    rax, rax
    jz      .Lgemv_store

.Lgemv_scalar:
    vmovss      xmm1, [r10]
    vfmadd231ss xmm0, xmm1, [r11]
    add         r10, 4
    add         r11, 4
    dec         rax
    jnz         .Lgemv_scalar

.Lgemv_store:
    vmovss  [rdx], xmm0
    add     rdx, 4
    dec     rcx
    jnz     .Lgemv_row

    vzeroupper
    ret

    /* ------------------------------------------------------------------------
     * Fast Path 2: General GEMM (N > 1)
     * Cache-friendly i-k-j loop with vbroadcastss + vfmadd231ps
     * ------------------------------------------------------------------------ */
.Lmm_gemm:
    push    r12
    push    r13
    push    r14

    /* Zero-initialize C (M * N floats) */
    mov     rax, rcx
    imul    rax, r9
    mov     r10, rdx
    vxorps  ymm0, ymm0, ymm0

    cmp     rax, 8
    jb      .Lzero_tail
.Lzero_vec8:
    vmovups [r10], ymm0
    add     r10, 32
    sub     rax, 8
    cmp     rax, 8
    jae     .Lzero_vec8
.Lzero_tail:
    test    rax, rax
    jz      .Lzero_done
.Lzero_scalar:
    vmovss  [r10], xmm0
    add     r10, 4
    dec     rax
    jnz     .Lzero_scalar
.Lzero_done:

    /* r12 = N * 4 (row stride in bytes for B and C) */
    lea     r12, [r9 * 4]

.Lgemm_i:
    mov     r13, r8                 /* r13 = remaining K */
    mov     r14, rsi                /* r14 = B_row = B */

.Lgemm_k:
    vbroadcastss ymm0, [rdi]        /* ymm0 = {A[i,k], ..., A[i,k]} */
    add     rdi, 4                  /* advance A_ptr sequentially */

    mov     r10, rdx                /* r10 = C_row */
    mov     r11, r14                /* r11 = B_row */
    mov     rax, r9                 /* rax = remaining N */

    cmp     rax, 8
    jb      .Lgemm_j_tail

.Lgemm_j_vec8:
    vmovups     ymm1, [r10]
    vmovups     ymm2, [r11]
    vfmadd231ps ymm1, ymm0, ymm2
    vmovups     [r10], ymm1
    add         r10, 32
    add         r11, 32
    sub         rax, 8
    cmp         rax, 8
    jae         .Lgemm_j_vec8

.Lgemm_j_tail:
    test    rax, rax
    jz      .Lgemm_k_next

.Lgemm_j_scalar:
    vmovss      xmm1, [r10]
    vfmadd231ss xmm1, xmm0, [r11]
    vmovss      [r10], xmm1
    add         r10, 4
    add         r11, 4
    dec         rax
    jnz         .Lgemm_j_scalar

.Lgemm_k_next:
    add     r14, r12                /* B_row += N * 4 */
    dec     r13
    jnz     .Lgemm_k

    add     rdx, r12                /* C_row += N * 4 */
    dec     rcx
    jnz     .Lgemm_i

    pop     r14
    pop     r13
    pop     r12
    vzeroupper
    ret

.Lmm_ret_early:
    ret
.size asm_matmul_f32, .-asm_matmul_f32


/* ============================================================================
 * uint32_t asm_bswap32(uint32_t value)
 *   edi = value
 *   returns eax = byte-swapped value (big-endian <-> little-endian)
 * ============================================================================ */
.globl asm_bswap32
.type asm_bswap32, @function
asm_bswap32:
    mov     eax, edi
    bswap   eax
    ret
.size asm_bswap32, .-asm_bswap32


/* ============================================================================
 * uint64_t asm_rdtsc(void)
 *   returns rax = 64-bit hardware CPU timestamp counter
 * ============================================================================ */
.globl asm_rdtsc
.type asm_rdtsc, @function
asm_rdtsc:
    lfence
    rdtsc
    shl     rdx, 32
    or      rax, rdx
    ret
.size asm_rdtsc, .-asm_rdtsc


/* Mark stack as non-executable for ELF security */
.section .note.GNU-stack,"",@progbits
```

### 5.3 `zen5_avx512/src/asm_kernels_avx512.h`
```cpp
#pragma once

#include <cstddef>
#include <cstdint>

#ifdef __cplusplus
extern "C" {
#endif

/// @brief Runtime hardware verification via CPUID + XGETBV.
/// Returns 1 if CPU + OS support AVX-512 (F, DQ, BW, VL) and BMI2 (Zen 5 target), else 0.
int asm_has_avx512(void);

/// @brief Matrix multiplication C (M x N) = A (M x K) * B (K x N) using 512-bit AVX-512 + FMA3.
/// - N == 1 (GEMV): 4-row register-blocked, 2x16-wide unrolled (256 FLOPs/iter) + k1 opmask tail
/// - K == 1 (Outer): 4-row broadcast single-pass multiply (zero pre-zeroing, zero RMW)
/// - General GEMM: 4x32 ZMM register-blocked micro-kernel (8 ZMM accumulators, zero pre-zeroing)
void asm_matmul_avx512_f32(const float* A, const float* B, float* C, int M, int K, int N);

/// @brief Transposed GEMV: y (cols) = W^T (cols x rows) * x (rows), where W is (rows x cols).
/// Accumulates 64 outputs in 4 ZMM registers across all rows with zero transpose overhead.
void asm_gemv_t_avx512_f32(const float* W, const float* x, float* y, int rows, int cols);

/// @brief Fused SGD outer-product weight update: W[i, j] += (neg_lr * grad[i]) * act[j].
/// Eliminates weight_deltas allocation, scaling pass, and subtraction pass in backpropagation.
void asm_fused_sgd_outer_avx512_f32(float* W, const float* grad, const float* act,
                                    float neg_lr, int M, int N);

/// @brief In-place vector AXPY: dst[i] += alpha * src[i] (16-wide AVX-512 FMA + k1 opmask tail).
void asm_vec_axpy_avx512_f32(float* dst, const float* src, float alpha, std::size_t n);

/// @brief In-place element-wise addition: dst[i] += src[i] (16-wide AVX-512 + k1 opmask tail).
void asm_vec_add_avx512_f32(float* dst, const float* src, std::size_t n);

/// @brief In-place element-wise subtraction: dst[i] -= src[i] (16-wide AVX-512 + k1 opmask tail).
void asm_vec_sub_avx512_f32(float* dst, const float* src, std::size_t n);

/// @brief In-place scalar multiplication: dst[i] *= scalar (16-wide AVX-512 + k1 opmask tail).
void asm_vec_scale_avx512_f32(float* dst, float scalar, std::size_t n);

/// @brief In-place branchless ReLU: data[i] = max(0.0f, data[i]) (16-wide AVX-512 vmaxps + k1 tail).
void asm_relu_avx512_f32(float* data, std::size_t n);

/// @brief In-place branchless ReLU derivative using AVX-512 opmask zero-masking ({k2}{z}).
void asm_relu_deriv_avx512_f32(float* grad, const float* pre_act, std::size_t n);

/// @brief Fused batched bias-add + ReLU: Z[r, c] = max(0.0f, Z[r, c] + bias[r]) for (M x B).
void asm_add_bias_relu_batch_avx512_f32(float* Z, const float* bias, int M, int B);

/// @brief Cache-blocked 8x8 SIMD matrix transpose: dst (cols x rows) = src^T (rows x cols).
void asm_transpose_avx512_f32(const float* src, float* dst, int rows, int cols);

/// @brief Hardware 32-bit big-endian <-> little-endian byte swap (BSWAP).
std::uint32_t asm_bswap32_zen5(std::uint32_t value);

/// @brief Hardware-serialized 64-bit CPU cycle counter via RDTSCP (Zen 5).
std::uint64_t asm_rdtscp(void);

#ifdef __cplusplus
}
#endif
```

### 5.4 `zen5_avx512/src/kernels_x86_64_avx512.S`
```asm
/*
 * kernels_x86_64_avx512.S
 * Hand-tuned x86-64 (System V AMD64 ABI) native 512-bit AVX-512 + FMA3 + BMI2
 * compute kernels and hardware utilities targeting AMD Ryzen 9 9950X3D (Zen 5).
 *
 * Key Zen 5 microarchitectural optimizations:
 *   - Native 512-bit ZMM datapath (16 float32 lanes/vector, 32 ZMM registers)
 *   - AVX-512 opmask registers (k1/k2) + BMI2 BZHI for fault-suppressed branchless tails
 *   - 4-row register-blocked GEMV (256 FLOPs/iter, 4x input-vector reuse, 4-way SIMD hsum)
 *   - Single-pass 4-row outer product fast path (K == 1, no pre-zeroing or RMW)
 *   - 4x32 ZMM register-blocked GEMM micro-kernel (8 ZMM accumulators, zero pre-zeroing)
 *   - Fused backpropagation kernels:
 *       * asm_gemv_t_avx512_f32:       y = W^T * x directly in-place (zero transpose)
 *       * asm_fused_sgd_outer_avx512_f32: W += (-lr * grad) * act^T in a single pass
 *       * asm_vec_axpy_avx512_f32:     dst += alpha * src (fused bias update)
 *   - 8x8 SIMD block transpose (asm_transpose_avx512_f32)
 *   - Hardware CPUID+XGETBV feature probe, BSWAP, and serialized RDTSCP cycle counter
 *
 * Syntax: GNU Assembler (GAS) with Intel syntax (.intel_syntax noprefix).
 */

.intel_syntax noprefix
.text

/* ============================================================================
 * int asm_has_avx512(void)
 *   Verifies OSXSAVE + AVX + XCR0 ZMM state + AVX512F/DQ/BW/VL + BMI2.
 *   Returns eax = 1 if supported, 0 otherwise.
 * ============================================================================ */
.globl asm_has_avx512
.type asm_has_avx512, @function
asm_has_avx512:
    push    rbx

    /* CPUID leaf 1: check OSXSAVE (ECX bit 27) and AVX (ECX bit 28) */
    mov     eax, 1
    xor     ecx, ecx
    cpuid
    and     ecx, 0x18000000
    cmp     ecx, 0x18000000
    jne     .Lno_avx512

    /* XGETBV(0): verify XMM(1), YMM(2), opmask(5), ZMM_Hi256(6), Hi16_ZMM(7) = 0xE6 */
    xor     ecx, ecx
    xgetbv
    and     eax, 0xE6
    cmp     eax, 0xE6
    jne     .Lno_avx512

    /* CPUID leaf 7, subleaf 0: EBX bits BMI2(8), AVX512F(16), DQ(17), BW(30), VL(31) */
    mov     eax, 7
    xor     ecx, ecx
    cpuid
    and     ebx, 0xC0030100
    cmp     ebx, 0xC0030100
    jne     .Lno_avx512

    mov     eax, 1
    pop     rbx
    ret

.Lno_avx512:
    xor     eax, eax
    pop     rbx
    ret
.size asm_has_avx512, .-asm_has_avx512


/* ============================================================================
 * void asm_vec_add_avx512_f32(float* dst, const float* src, size_t n)
 *   rdi = dst, rsi = src, rdx = n
 * ============================================================================ */
.globl asm_vec_add_avx512_f32
.type asm_vec_add_avx512_f32, @function
asm_vec_add_avx512_f32:
    cmp     rdx, 16
    jb      .Lvadd_tail

.Lvadd_vec16:
    vmovups zmm0, [rdi]
    vaddps  zmm0, zmm0, [rsi]
    vmovups [rdi], zmm0
    add     rdi, 64
    add     rsi, 64
    sub     rdx, 16
    cmp     rdx, 16
    jae     .Lvadd_vec16

.Lvadd_tail:
    test    rdx, rdx
    jz      .Lvadd_done
    mov     eax, -1
    bzhi    eax, eax, edx
    kmovw   k1, eax
    vmovups zmm0{k1}{z}, [rdi]
    vaddps  zmm0{k1}{z}, zmm0, [rsi]
    vmovups [rdi]{k1}, zmm0

.Lvadd_done:
    vzeroupper
    ret
.size asm_vec_add_avx512_f32, .-asm_vec_add_avx512_f32


/* ============================================================================
 * void asm_vec_sub_avx512_f32(float* dst, const float* src, size_t n)
 *   rdi = dst, rsi = src, rdx = n
 * ============================================================================ */
.globl asm_vec_sub_avx512_f32
.type asm_vec_sub_avx512_f32, @function
asm_vec_sub_avx512_f32:
    cmp     rdx, 16
    jb      .Lvsub_tail

.Lvsub_vec16:
    vmovups zmm0, [rdi]
    vsubps  zmm0, zmm0, [rsi]
    vmovups [rdi], zmm0
    add     rdi, 64
    add     rsi, 64
    sub     rdx, 16
    cmp     rdx, 16
    jae     .Lvsub_vec16

.Lvsub_tail:
    test    rdx, rdx
    jz      .Lvsub_done
    mov     eax, -1
    bzhi    eax, eax, edx
    kmovw   k1, eax
    vmovups zmm0{k1}{z}, [rdi]
    vsubps  zmm0{k1}{z}, zmm0, [rsi]
    vmovups [rdi]{k1}, zmm0

.Lvsub_done:
    vzeroupper
    ret
.size asm_vec_sub_avx512_f32, .-asm_vec_sub_avx512_f32


/* ============================================================================
 * void asm_vec_scale_avx512_f32(float* dst, float scalar, size_t n)
 *   rdi = dst, xmm0 = scalar, rsi = n
 * ============================================================================ */
.globl asm_vec_scale_avx512_f32
.type asm_vec_scale_avx512_f32, @function
asm_vec_scale_avx512_f32:
    vbroadcastss zmm1, xmm0
    cmp     rsi, 16
    jb      .Lvscale_tail

.Lvscale_vec16:
    vmulps  zmm2, zmm1, [rdi]
    vmovups [rdi], zmm2
    add     rdi, 64
    sub     rsi, 16
    cmp     rsi, 16
    jae     .Lvscale_vec16

.Lvscale_tail:
    test    rsi, rsi
    jz      .Lvscale_done
    mov     eax, -1
    bzhi    eax, eax, esi
    kmovw   k1, eax
    vmovups zmm2{k1}{z}, [rdi]
    vmulps  zmm2, zmm2, zmm1
    vmovups [rdi]{k1}, zmm2

.Lvscale_done:
    vzeroupper
    ret
.size asm_vec_scale_avx512_f32, .-asm_vec_scale_avx512_f32


/* ============================================================================
 * void asm_vec_axpy_avx512_f32(float* dst, const float* src, float alpha, size_t n)
 *   rdi = dst, rsi = src, xmm0 = alpha, rdx = n
 *   Computes dst[i] += alpha * src[i]
 * ============================================================================ */
.globl asm_vec_axpy_avx512_f32
.type asm_vec_axpy_avx512_f32, @function
asm_vec_axpy_avx512_f32:
    vbroadcastss zmm1, xmm0
    cmp     rdx, 16
    jb      .Laxpy_tail

.Laxpy_vec16:
    vmovups     zmm2, [rdi]
    vfmadd231ps zmm2, zmm1, [rsi]
    vmovups     [rdi], zmm2
    add         rdi, 64
    add         rsi, 64
    sub         rdx, 16
    cmp         rdx, 16
    jae         .Laxpy_vec16

.Laxpy_tail:
    test    rdx, rdx
    jz      .Laxpy_done
    mov     eax, -1
    bzhi    eax, eax, edx
    kmovw   k1, eax
    vmovups     zmm2{k1}{z}, [rdi]
    vmovups     zmm3{k1}{z}, [rsi]
    vfmadd231ps zmm2, zmm1, zmm3
    vmovups     [rdi]{k1}, zmm2

.Laxpy_done:
    vzeroupper
    ret
.size asm_vec_axpy_avx512_f32, .-asm_vec_axpy_avx512_f32


/* ============================================================================
 * void asm_relu_avx512_f32(float* data, size_t n)
 *   rdi = data, rsi = n
 *   Branchless 16-wide AVX-512 ReLU (unrolled 2x = 32 floats/iter) + k1 tail
 * ============================================================================ */
.globl asm_relu_avx512_f32
.type asm_relu_avx512_f32, @function
asm_relu_avx512_f32:
    vxorps  zmm0, zmm0, zmm0
    cmp     rsi, 32
    jb      .Lrelu512_check16

.Lrelu512_vec32:
    vmaxps  zmm1, zmm0, [rdi]
    vmaxps  zmm2, zmm0, [rdi + 64]
    vmovups [rdi], zmm1
    vmovups [rdi + 64], zmm2
    add     rdi, 128
    sub     rsi, 32
    cmp     rsi, 32
    jae     .Lrelu512_vec32

.Lrelu512_check16:
    cmp     rsi, 16
    jb      .Lrelu512_tail
    vmaxps  zmm1, zmm0, [rdi]
    vmovups [rdi], zmm1
    add     rdi, 64
    sub     rsi, 16

.Lrelu512_tail:
    test    rsi, rsi
    jz      .Lrelu512_done
    mov     eax, -1
    bzhi    eax, eax, esi
    kmovw   k1, eax
    vmovups zmm1{k1}{z}, [rdi]
    vmaxps  zmm1, zmm1, zmm0
    vmovups [rdi]{k1}, zmm1

.Lrelu512_done:
    vzeroupper
    ret
.size asm_relu_avx512_f32, .-asm_relu_avx512_f32


/* ============================================================================
 * void asm_relu_deriv_avx512_f32(float* grad, const float* pre_act, size_t n)
 *   rdi = grad, rsi = pre_act, rdx = n
 *   Branchless AVX-512 opmask zero-masking: if (pre_act[i] <= 0) grad[i] = 0
 * ============================================================================ */
.globl asm_relu_deriv_avx512_f32
.type asm_relu_deriv_avx512_f32, @function
asm_relu_deriv_avx512_f32:
    vxorps  zmm0, zmm0, zmm0
    cmp     rdx, 16
    jb      .Lrd512_tail

.Lrd512_vec16:
    vmovups zmm1, [rsi]
    /* imm8 = 14 (0x0E) = CMP_GT_OQ: k2[lane] = (pre_act[lane] > 0.0f) */
    vcmpps  k2, zmm1, zmm0, 14
    vmovups zmm2{k2}{z}, [rdi]
    vmovups [rdi], zmm2
    add     rdi, 64
    add     rsi, 64
    sub     rdx, 16
    cmp     rdx, 16
    jae     .Lrd512_vec16

.Lrd512_tail:
    test    rdx, rdx
    jz      .Lrd512_done
    mov     eax, -1
    bzhi    eax, eax, edx
    kmovw   k1, eax
    vmovups zmm1{k1}{z}, [rsi]
    vcmpps  k2{k1}, zmm1, zmm0, 14
    vmovups zmm2{k2}{z}, [rdi]
    vmovups [rdi]{k1}, zmm2

.Lrd512_done:
    vzeroupper
    ret
.size asm_relu_deriv_avx512_f32, .-asm_relu_deriv_avx512_f32


/* ============================================================================
 * void asm_add_bias_relu_batch_avx512_f32(float* Z, const float* bias, int M, int B)
 *   rdi = Z (M x B, row-major)
 *   rsi = bias (M)
 *   edx = M
 *   ecx = B
 *   Fused batched bias-add + branchless ReLU: Z[r, c] = max(0, Z[r, c] + bias[r])
 * ============================================================================ */
.globl asm_add_bias_relu_batch_avx512_f32
.type asm_add_bias_relu_batch_avx512_f32, @function
asm_add_bias_relu_batch_avx512_f32:
    test    edx, edx
    jle     .Labr_ret
    test    ecx, ecx
    jle     .Labr_ret

    mov     edx, edx
    mov     ecx, ecx
    vxorps  zmm0, zmm0, zmm0        /* zero vector for ReLU */

.Labr_row:
    vbroadcastss zmm1, [rsi]
    add     rsi, 4
    mov     r8, rcx                 /* remaining B */

    cmp     r8, 16
    jb      .Labr_tail

.Labr_vec16:
    vaddps  zmm2, zmm1, [rdi]
    vmaxps  zmm2, zmm2, zmm0
    vmovups [rdi], zmm2
    add     rdi, 64
    sub     r8, 16
    cmp     r8, 16
    jae     .Labr_vec16

.Labr_tail:
    test    r8, r8
    jz      .Labr_next_row
    mov     eax, -1
    bzhi    eax, eax, r8d
    kmovw   k1, eax
    vmovups zmm2{k1}{z}, [rdi]
    vaddps  zmm2, zmm2, zmm1
    vmaxps  zmm2, zmm2, zmm0
    vmovups [rdi]{k1}, zmm2
    lea     rdi, [rdi + r8 * 4]

.Labr_next_row:
    dec     rdx
    jnz     .Labr_row

    vzeroupper
.Labr_ret:
    ret
.size asm_add_bias_relu_batch_avx512_f32, .-asm_add_bias_relu_batch_avx512_f32


/* ============================================================================
 * void asm_matmul_avx512_f32(const float* A, const float* B, float* C,
 *                            int M, int K, int N)
 *   rdi = A (M x K, row-major)
 *   rsi = B (K x N, row-major)
 *   rdx = C (M x N, row-major)
 *   ecx = M
 *   r8d = K
 *   r9d = N
 * ============================================================================ */
.globl asm_matmul_avx512_f32
.type asm_matmul_avx512_f32, @function
asm_matmul_avx512_f32:
    test    ecx, ecx
    jle     .Lmm512_ret_early
    test    r8d, r8d
    jle     .Lmm512_ret_early
    test    r9d, r9d
    jle     .Lmm512_ret_early

    mov     ecx, ecx
    mov     r8d, r8d
    mov     r9d, r9d

    cmp     r9, 1
    je      .Lmm512_gemv

    cmp     r8, 1
    je      .Lmm512_outer

    jmp     .Lmm512_gemm

    /* ------------------------------------------------------------------------
     * Fast Path 1: GEMV (N == 1)
     * 4-row register blocking: loads B once into zmm8/zmm9, reuses across 4 rows
     * with 8 independent ZMM accumulators (zmm0..zmm7) -> 256 FLOPs/iter.
     * ------------------------------------------------------------------------ */
.Lmm512_gemv:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15

    lea     r12, [r8 * 4]           /* r12 = K * 4 (A row stride in bytes) */
    lea     r13, [r12 * 2]          /* r13 = 2 * K * 4 */
    lea     r14, [r12 + r13]        /* r14 = 3 * K * 4 */
    mov     r10, rdi                /* r10 = current A row base */

    cmp     rcx, 4
    jb      .Lgemv512_row1_check

.Lgemv512_row4:
    vxorps  zmm0, zmm0, zmm0
    vxorps  zmm1, zmm1, zmm1
    vxorps  zmm2, zmm2, zmm2
    vxorps  zmm3, zmm3, zmm3
    vxorps  zmm4, zmm4, zmm4
    vxorps  zmm5, zmm5, zmm5
    vxorps  zmm6, zmm6, zmm6
    vxorps  zmm7, zmm7, zmm7

    mov     rax, r10                /* row 0 */
    lea     rbx, [r10 + r12]        /* row 1 */
    lea     rdi, [r10 + r13]        /* row 2 */
    lea     r9,  [r10 + r14]        /* row 3 */
    mov     r11, rsi                /* B base */
    mov     rbp, r8                 /* remaining K */

    cmp     rbp, 32
    jb      .Lgemv512_row4_reduce2

.Lgemv512_row4_k32:
    vmovups     zmm8, [r11]
    vmovups     zmm9, [r11 + 64]
    vfmadd231ps zmm0, zmm8, [rax]
    vfmadd231ps zmm4, zmm9, [rax + 64]
    vfmadd231ps zmm1, zmm8, [rbx]
    vfmadd231ps zmm5, zmm9, [rbx + 64]
    vfmadd231ps zmm2, zmm8, [rdi]
    vfmadd231ps zmm6, zmm9, [rdi + 64]
    vfmadd231ps zmm3, zmm8, [r9]
    vfmadd231ps zmm7, zmm9, [r9 + 64]
    add         rax, 128
    add         rbx, 128
    add         rdi, 128
    add         r9,  128
    add         r11, 128
    sub         rbp, 32
    cmp         rbp, 32
    jae         .Lgemv512_row4_k32

.Lgemv512_row4_reduce2:
    vaddps  zmm0, zmm0, zmm4
    vaddps  zmm1, zmm1, zmm5
    vaddps  zmm2, zmm2, zmm6
    vaddps  zmm3, zmm3, zmm7

    cmp     rbp, 16
    jb      .Lgemv512_row4_tail

    vmovups     zmm8, [r11]
    vfmadd231ps zmm0, zmm8, [rax]
    vfmadd231ps zmm1, zmm8, [rbx]
    vfmadd231ps zmm2, zmm8, [rdi]
    vfmadd231ps zmm3, zmm8, [r9]
    add         rax, 64
    add         rbx, 64
    add         rdi, 64
    add         r9,  64
    add         r11, 64
    sub         rbp, 16

.Lgemv512_row4_tail:
    test    rbp, rbp
    jz      .Lgemv512_row4_hsum
    mov     r15d, -1
    bzhi    r15d, r15d, ebp
    kmovw   k1, r15d
    vmovups     zmm8{k1}{z}, [r11]
    vmovups     zmm9{k1}{z}, [rax]
    vfmadd231ps zmm0, zmm8, zmm9
    vmovups     zmm9{k1}{z}, [rbx]
    vfmadd231ps zmm1, zmm8, zmm9
    vmovups     zmm9{k1}{z}, [rdi]
    vfmadd231ps zmm2, zmm8, zmm9
    vmovups     zmm9{k1}{z}, [r9]
    vfmadd231ps zmm3, zmm8, zmm9

.Lgemv512_row4_hsum:
    /* Parallel 4-way horizontal sum: zmm0..zmm3 -> xmm0 = [sum0, sum1, sum2, sum3] */
    vextractf64x4 ymm4, zmm0, 1
    vaddps        ymm0, ymm0, ymm4
    vextractf64x4 ymm5, zmm1, 1
    vaddps        ymm1, ymm1, ymm5
    vextractf64x4 ymm6, zmm2, 1
    vaddps        ymm2, ymm2, ymm6
    vextractf64x4 ymm7, zmm3, 1
    vaddps        ymm3, ymm3, ymm7

    vextractf128  xmm4, ymm0, 1
    vaddps        xmm0, xmm0, xmm4
    vextractf128  xmm5, ymm1, 1
    vaddps        xmm1, xmm1, xmm5
    vextractf128  xmm6, ymm2, 1
    vaddps        xmm2, xmm2, xmm6
    vextractf128  xmm7, ymm3, 1
    vaddps        xmm3, xmm3, xmm7

    vunpcklps     xmm4, xmm0, xmm1
    vunpckhps     xmm5, xmm0, xmm1
    vunpcklps     xmm6, xmm2, xmm3
    vunpckhps     xmm7, xmm2, xmm3
    vaddps        xmm4, xmm4, xmm5
    vaddps        xmm6, xmm6, xmm7
    vmovlhps      xmm0, xmm4, xmm6
    vmovhlps      xmm1, xmm6, xmm4
    vaddps        xmm0, xmm0, xmm1
    vmovups       [rdx], xmm0

    lea     r10, [r10 + r12 * 4]
    add     rdx, 16
    sub     rcx, 4
    cmp     rcx, 4
    jae     .Lgemv512_row4

.Lgemv512_row1_check:
    test    rcx, rcx
    jz      .Lgemv512_done

    /* Remaining 1..3 rows: 4-accumulator unrolled (64 floats/iter) + k1 tail */
.Lgemv512_row1:
    vxorps  zmm0, zmm0, zmm0
    vxorps  zmm1, zmm1, zmm1
    vxorps  zmm2, zmm2, zmm2
    vxorps  zmm3, zmm3, zmm3

    mov     rax, r10
    mov     r11, rsi
    mov     rbp, r8

    cmp     rbp, 64
    jb      .Lgemv512_row1_r4

.Lgemv512_row1_k64:
    vmovups     zmm4, [rax]
    vfmadd231ps zmm0, zmm4, [r11]
    vmovups     zmm5, [rax + 64]
    vfmadd231ps zmm1, zmm5, [r11 + 64]
    vmovups     zmm6, [rax + 128]
    vfmadd231ps zmm2, zmm6, [r11 + 128]
    vmovups     zmm7, [rax + 192]
    vfmadd231ps zmm3, zmm7, [r11 + 192]
    add         rax, 256
    add         r11, 256
    sub         rbp, 64
    cmp         rbp, 64
    jae         .Lgemv512_row1_k64

.Lgemv512_row1_r4:
    vaddps  zmm0, zmm0, zmm1
    vaddps  zmm2, zmm2, zmm3
    vaddps  zmm0, zmm0, zmm2

    cmp     rbp, 16
    jb      .Lgemv512_row1_tail

.Lgemv512_row1_k16:
    vmovups     zmm4, [rax]
    vfmadd231ps zmm0, zmm4, [r11]
    add         rax, 64
    add         r11, 64
    sub         rbp, 16
    cmp         rbp, 16
    jae         .Lgemv512_row1_k16

.Lgemv512_row1_tail:
    test    rbp, rbp
    jz      .Lgemv512_row1_hsum
    mov     r15d, -1
    bzhi    r15d, r15d, ebp
    kmovw   k1, r15d
    vmovups     zmm4{k1}{z}, [rax]
    vmovups     zmm5{k1}{z}, [r11]
    vfmadd231ps zmm0, zmm4, zmm5

.Lgemv512_row1_hsum:
    vextractf64x4 ymm1, zmm0, 1
    vaddps        ymm0, ymm0, ymm1
    vextractf128  xmm1, ymm0, 1
    vaddps        xmm0, xmm0, xmm1
    vmovshdup     xmm1, xmm0
    vaddps        xmm0, xmm0, xmm1
    vmovhlps      xmm1, xmm1, xmm0
    vaddss        xmm0, xmm0, xmm1
    vmovss        [rdx], xmm0

    add     r10, r12
    add     rdx, 4
    dec     rcx
    jnz     .Lgemv512_row1

.Lgemv512_done:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    vzeroupper
    ret

    /* ------------------------------------------------------------------------
     * Fast Path 2: Outer Product (K == 1, N > 1)
     * C[i, j] = A[i] * B[j] — 4-row broadcast single-pass multiply (no zeroing/RMW)
     * ------------------------------------------------------------------------ */
.Lmm512_outer:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15

    lea     r12, [r9 * 4]           /* r12 = N * 4 (C row stride) */
    lea     r13, [r12 * 2]          /* 2 * stride */
    lea     r14, [r12 + r13]        /* 3 * stride */

    cmp     rcx, 4
    jb      .Louter_row1_check

.Louter_row4:
    vbroadcastss zmm0, [rdi]
    vbroadcastss zmm1, [rdi + 4]
    vbroadcastss zmm2, [rdi + 8]
    vbroadcastss zmm3, [rdi + 12]
    add     rdi, 16

    mov     r10, rdx                /* C row 0 */
    lea     rbx, [rdx + r12]        /* C row 1 */
    lea     r8,  [rdx + r13]        /* C row 2 */
    lea     r15, [rdx + r14]        /* C row 3 */
    mov     r11, rsi                /* B base */
    mov     rax, r9                 /* remaining N */

    cmp     rax, 16
    jb      .Louter_row4_tail

.Louter_row4_j16:
    vmovups zmm4, [r11]
    vmulps  zmm5, zmm0, zmm4
    vmovups [r10], zmm5
    vmulps  zmm6, zmm1, zmm4
    vmovups [rbx], zmm6
    vmulps  zmm7, zmm2, zmm4
    vmovups [r8],  zmm7
    vmulps  zmm8, zmm3, zmm4
    vmovups [r15], zmm8
    add     r10, 64
    add     rbx, 64
    add     r8,  64
    add     r15, 64
    add     r11, 64
    sub     rax, 16
    cmp     rax, 16
    jae     .Louter_row4_j16

.Louter_row4_tail:
    test    rax, rax
    jz      .Louter_row4_next
    mov     ebp, -1
    bzhi    ebp, ebp, eax
    kmovw   k1, ebp
    vmovups zmm4{k1}{z}, [r11]
    vmulps  zmm5, zmm0, zmm4
    vmovups [r10]{k1}, zmm5
    vmulps  zmm6, zmm1, zmm4
    vmovups [rbx]{k1}, zmm6
    vmulps  zmm7, zmm2, zmm4
    vmovups [r8]{k1},  zmm7
    vmulps  zmm8, zmm3, zmm4
    vmovups [r15]{k1}, zmm8

.Louter_row4_next:
    lea     rdx, [rdx + r12 * 4]
    sub     rcx, 4
    cmp     rcx, 4
    jae     .Louter_row4

.Louter_row1_check:
    test    rcx, rcx
    jz      .Louter_done

.Louter_row1:
    vbroadcastss zmm0, [rdi]
    add     rdi, 4
    mov     r10, rdx
    mov     r11, rsi
    mov     rax, r9

    cmp     rax, 16
    jb      .Louter_row1_tail

.Louter_row1_j16:
    vmulps  zmm1, zmm0, [r11]
    vmovups [r10], zmm1
    add     r10, 64
    add     r11, 64
    sub     rax, 16
    cmp     rax, 16
    jae     .Louter_row1_j16

.Louter_row1_tail:
    test    rax, rax
    jz      .Louter_row1_next
    mov     ebp, -1
    bzhi    ebp, ebp, eax
    kmovw   k1, ebp
    vmovups zmm1{k1}{z}, [r11]
    vmulps  zmm1, zmm1, zmm0
    vmovups [r10]{k1}, zmm1

.Louter_row1_next:
    add     rdx, r12
    dec     rcx
    jnz     .Louter_row1

.Louter_done:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    vzeroupper
    ret

    /* ------------------------------------------------------------------------
     * Fast Path 3: General Dense GEMM (K > 1, N > 1)
     * 4x32 ZMM register-blocked micro-kernel (8 ZMM accumulators kept in regs
     * across the entire K reduction — zero pre-zeroing of C, K-times less C I/O).
     * ------------------------------------------------------------------------ */
.Lmm512_gemm:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40

    /* Stack slots:
     *   [rsp + 0]  = K
     *   [rsp + 8]  = N
     *   [rsp + 16] = A_stride (K * 4)
     *   [rsp + 24] = BC_stride (N * 4)
     *   [rsp + 32] = B_base
     */
    mov     [rsp + 0], r8
    mov     [rsp + 8], r9
    lea     rax, [r8 * 4]
    mov     [rsp + 16], rax
    lea     rax, [r9 * 4]
    mov     [rsp + 24], rax
    mov     [rsp + 32], rsi

    cmp     rcx, 4
    jb      .Lgemm512_row1_check

.Lgemm512_row4:
    xor     r12, r12                /* r12 = j_byte_offset */
    mov     r13, [rsp + 8]          /* r13 = remaining N */

    cmp     r13, 32
    jb      .Lgemm512_4x16_check

.Lgemm512_4x32:
    vxorps  zmm0, zmm0, zmm0
    vxorps  zmm1, zmm1, zmm1
    vxorps  zmm2, zmm2, zmm2
    vxorps  zmm3, zmm3, zmm3
    vxorps  zmm4, zmm4, zmm4
    vxorps  zmm5, zmm5, zmm5
    vxorps  zmm6, zmm6, zmm6
    vxorps  zmm7, zmm7, zmm7

    mov     r14, [rsp + 16]         /* A_stride */
    mov     rax, rdi                /* A row 0 */
    lea     rbx, [rax + r14]        /* A row 1 */
    lea     rbp, [rbx + r14]        /* A row 2 */
    lea     r10, [rbp + r14]        /* A row 3 */

    mov     r11, [rsp + 32]
    add     r11, r12                /* B + j_byte_offset */
    mov     r15, [rsp + 0]          /* k_rem = K */
    mov     r14, [rsp + 24]         /* B_stride */

.Lgemm512_4x32_k:
    vmovups      zmm8, [r11]
    vmovups      zmm9, [r11 + 64]
    vbroadcastss zmm10, [rax]
    vfmadd231ps  zmm0, zmm10, zmm8
    vfmadd231ps  zmm1, zmm10, zmm9
    vbroadcastss zmm11, [rbx]
    vfmadd231ps  zmm2, zmm11, zmm8
    vfmadd231ps  zmm3, zmm11, zmm9
    vbroadcastss zmm12, [rbp]
    vfmadd231ps  zmm4, zmm12, zmm8
    vfmadd231ps  zmm5, zmm12, zmm9
    vbroadcastss zmm13, [r10]
    vfmadd231ps  zmm6, zmm13, zmm8
    vfmadd231ps  zmm7, zmm13, zmm9
    add          rax, 4
    add          rbx, 4
    add          rbp, 4
    add          r10, 4
    add          r11, r14
    dec          r15
    jnz          .Lgemm512_4x32_k

    lea     rax, [rdx + r12]
    vmovups [rax],      zmm0
    vmovups [rax + 64], zmm1
    add     rax, r14
    vmovups [rax],      zmm2
    vmovups [rax + 64], zmm3
    add     rax, r14
    vmovups [rax],      zmm4
    vmovups [rax + 64], zmm5
    add     rax, r14
    vmovups [rax],      zmm6
    vmovups [rax + 64], zmm7

    add     r12, 128
    sub     r13, 32
    cmp     r13, 32
    jae     .Lgemm512_4x32

.Lgemm512_4x16_check:
    cmp     r13, 16
    jb      .Lgemm512_4xtail_check

    vxorps  zmm0, zmm0, zmm0
    vxorps  zmm1, zmm1, zmm1
    vxorps  zmm2, zmm2, zmm2
    vxorps  zmm3, zmm3, zmm3

    mov     r14, [rsp + 16]
    mov     rax, rdi
    lea     rbx, [rax + r14]
    lea     rbp, [rbx + r14]
    lea     r10, [rbp + r14]

    mov     r11, [rsp + 32]
    add     r11, r12
    mov     r15, [rsp + 0]
    mov     r14, [rsp + 24]

.Lgemm512_4x16_k:
    vmovups      zmm8, [r11]
    vbroadcastss zmm10, [rax]
    vfmadd231ps  zmm0, zmm10, zmm8
    vbroadcastss zmm11, [rbx]
    vfmadd231ps  zmm1, zmm11, zmm8
    vbroadcastss zmm12, [rbp]
    vfmadd231ps  zmm2, zmm12, zmm8
    vbroadcastss zmm13, [r10]
    vfmadd231ps  zmm3, zmm13, zmm8
    add          rax, 4
    add          rbx, 4
    add          rbp, 4
    add          r10, 4
    add          r11, r14
    dec          r15
    jnz          .Lgemm512_4x16_k

    lea     rax, [rdx + r12]
    vmovups [rax], zmm0
    add     rax, r14
    vmovups [rax], zmm1
    add     rax, r14
    vmovups [rax], zmm2
    add     rax, r14
    vmovups [rax], zmm3

    add     r12, 64
    sub     r13, 16

.Lgemm512_4xtail_check:
    test    r13, r13
    jz      .Lgemm512_row4_next

    mov     eax, -1
    bzhi    eax, eax, r13d
    kmovw   k1, eax

    vxorps  zmm0, zmm0, zmm0
    vxorps  zmm1, zmm1, zmm1
    vxorps  zmm2, zmm2, zmm2
    vxorps  zmm3, zmm3, zmm3

    mov     r14, [rsp + 16]
    mov     rax, rdi
    lea     rbx, [rax + r14]
    lea     rbp, [rbx + r14]
    lea     r10, [rbp + r14]

    mov     r11, [rsp + 32]
    add     r11, r12
    mov     r15, [rsp + 0]
    mov     r14, [rsp + 24]

.Lgemm512_4xtail_k:
    vmovups      zmm8{k1}{z}, [r11]
    vbroadcastss zmm10, [rax]
    vfmadd231ps  zmm0, zmm10, zmm8
    vbroadcastss zmm11, [rbx]
    vfmadd231ps  zmm1, zmm11, zmm8
    vbroadcastss zmm12, [rbp]
    vfmadd231ps  zmm2, zmm12, zmm8
    vbroadcastss zmm13, [r10]
    vfmadd231ps  zmm3, zmm13, zmm8
    add          rax, 4
    add          rbx, 4
    add          rbp, 4
    add          r10, 4
    add          r11, r14
    dec          r15
    jnz          .Lgemm512_4xtail_k

    lea     rax, [rdx + r12]
    vmovups [rax]{k1}, zmm0
    add     rax, r14
    vmovups [rax]{k1}, zmm1
    add     rax, r14
    vmovups [rax]{k1}, zmm2
    add     rax, r14
    vmovups [rax]{k1}, zmm3

.Lgemm512_row4_next:
    mov     rax, [rsp + 16]
    lea     rdi, [rdi + rax * 4]
    mov     rax, [rsp + 24]
    lea     rdx, [rdx + rax * 4]
    sub     rcx, 4
    cmp     rcx, 4
    jae     .Lgemm512_row4

.Lgemm512_row1_check:
    test    rcx, rcx
    jz      .Lgemm512_done

.Lgemm512_row1:
    xor     r12, r12
    mov     r13, [rsp + 8]
    mov     r14, [rsp + 24]

    cmp     r13, 16
    jb      .Lgemm512_1xtail_check

.Lgemm512_1x16:
    vxorps  zmm0, zmm0, zmm0
    mov     rax, rdi
    mov     r11, [rsp + 32]
    add     r11, r12
    mov     r15, [rsp + 0]

.Lgemm512_1x16_k:
    vbroadcastss zmm8, [rax]
    vfmadd231ps  zmm0, zmm8, [r11]
    add          rax, 4
    add          r11, r14
    dec          r15
    jnz          .Lgemm512_1x16_k

    vmovups [rdx + r12], zmm0
    add     r12, 64
    sub     r13, 16
    cmp     r13, 16
    jae     .Lgemm512_1x16

.Lgemm512_1xtail_check:
    test    r13, r13
    jz      .Lgemm512_row1_next

    mov     eax, -1
    bzhi    eax, eax, r13d
    kmovw   k1, eax
    vxorps  zmm0, zmm0, zmm0
    mov     rax, rdi
    mov     r11, [rsp + 32]
    add     r11, r12
    mov     r15, [rsp + 0]

.Lgemm512_1xtail_k:
    vbroadcastss zmm8, [rax]
    vmovups      zmm9{k1}{z}, [r11]
    vfmadd231ps  zmm0, zmm8, zmm9
    add          rax, 4
    add          r11, r14
    dec          r15
    jnz          .Lgemm512_1xtail_k

    vmovups [rdx + r12]{k1}, zmm0

.Lgemm512_row1_next:
    add     rdi, [rsp + 16]
    add     rdx, r14
    dec     rcx
    jnz     .Lgemm512_row1

.Lgemm512_done:
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    vzeroupper
    ret

.Lmm512_ret_early:
    ret
.size asm_matmul_avx512_f32, .-asm_matmul_avx512_f32


/* ============================================================================
 * void asm_gemv_t_avx512_f32(const float* W, const float* x, float* y,
 *                            int rows, int cols)
 *   rdi = W (rows x cols, row-major)
 *   rsi = x (rows)
 *   rdx = y (cols)
 *   ecx = rows
 *   r8d = cols
 *   Computes y = W^T * x in-place with zero transpose and 64-wide ZMM tiling.
 * ============================================================================ */
.globl asm_gemv_t_avx512_f32
.type asm_gemv_t_avx512_f32, @function
asm_gemv_t_avx512_f32:
    test    ecx, ecx
    jle     .Lgemvt_ret
    test    r8d, r8d
    jle     .Lgemvt_ret

    mov     ecx, ecx
    mov     r8d, r8d

    lea     r9, [r8 * 4]            /* r9 = W row stride (cols * 4) */
    xor     r10, r10                /* r10 = col byte offset */

    cmp     r8, 64
    jb      .Lgemvt_16_check

.Lgemvt_64:
    vxorps  zmm0, zmm0, zmm0
    vxorps  zmm1, zmm1, zmm1
    vxorps  zmm2, zmm2, zmm2
    vxorps  zmm3, zmm3, zmm3

    lea     rax, [rdi + r10]        /* W_ptr = W + col_offset */
    mov     r11, rsi                /* x_ptr = x */
    push    rcx

.Lgemvt_64_row:
    vbroadcastss zmm4, [r11]
    vfmadd231ps  zmm0, zmm4, [rax]
    vfmadd231ps  zmm1, zmm4, [rax + 64]
    vfmadd231ps  zmm2, zmm4, [rax + 128]
    vfmadd231ps  zmm3, zmm4, [rax + 192]
    add          rax, r9
    add          r11, 4
    dec          rcx
    jnz          .Lgemvt_64_row

    pop     rcx
    vmovups [rdx + r10],       zmm0
    vmovups [rdx + r10 + 64],  zmm1
    vmovups [rdx + r10 + 128], zmm2
    vmovups [rdx + r10 + 192], zmm3

    add     r10, 256
    sub     r8, 64
    cmp     r8, 64
    jae     .Lgemvt_64

.Lgemvt_16_check:
    cmp     r8, 16
    jb      .Lgemvt_tail

.Lgemvt_16:
    vxorps  zmm0, zmm0, zmm0
    lea     rax, [rdi + r10]
    mov     r11, rsi
    push    rcx

.Lgemvt_16_row:
    vbroadcastss zmm4, [r11]
    vfmadd231ps  zmm0, zmm4, [rax]
    add          rax, r9
    add          r11, 4
    dec          rcx
    jnz          .Lgemvt_16_row

    pop     rcx
    vmovups [rdx + r10], zmm0

    add     r10, 64
    sub     r8, 16
    cmp     r8, 16
    jae     .Lgemvt_16

.Lgemvt_tail:
    test    r8, r8
    jz      .Lgemvt_done
    mov     eax, -1
    bzhi    eax, eax, r8d
    kmovw   k1, eax

    vxorps  zmm0, zmm0, zmm0
    lea     rax, [rdi + r10]
    mov     r11, rsi

.Lgemvt_tail_row:
    vbroadcastss zmm4, [r11]
    vmovups      zmm5{k1}{z}, [rax]
    vfmadd231ps  zmm0, zmm4, zmm5
    add          rax, r9
    add          r11, 4
    dec          rcx
    jnz          .Lgemvt_tail_row

    vmovups [rdx + r10]{k1}, zmm0

.Lgemvt_done:
    vzeroupper
.Lgemvt_ret:
    ret
.size asm_gemv_t_avx512_f32, .-asm_gemv_t_avx512_f32


/* ============================================================================
 * void asm_fused_sgd_outer_avx512_f32(float* W, const float* grad,
 *                                     const float* act, float neg_lr,
 *                                     int M, int N)
 *   rdi  = W (M x N, in-place)
 *   rsi  = grad (M)
 *   rdx  = act (N)
 *   xmm0 = neg_lr (-learning_rate)
 *   ecx  = M
 *   r8d  = N
 *   Fused single-pass SGD update: W[i, j] += (neg_lr * grad[i]) * act[j]
 * ============================================================================ */
.globl asm_fused_sgd_outer_avx512_f32
.type asm_fused_sgd_outer_avx512_f32, @function
asm_fused_sgd_outer_avx512_f32:
    test    ecx, ecx
    jle     .Lsgd_ret
    test    r8d, r8d
    jle     .Lsgd_ret

    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15

    mov     ecx, ecx
    mov     r8d, r8d
    vmovss  xmm15, xmm0, xmm0       /* xmm15 = neg_lr */

    lea     r12, [r8 * 4]           /* W row stride = N * 4 */
    lea     r13, [r12 * 2]          /* 2 * stride */
    lea     r14, [r12 + r13]        /* 3 * stride */

    cmp     rcx, 4
    jb      .Lsgd_row1_check

.Lsgd_row4:
    vmulss       xmm0, xmm15, [rsi]
    vbroadcastss zmm0, xmm0
    vmulss       xmm1, xmm15, [rsi + 4]
    vbroadcastss zmm1, xmm1
    vmulss       xmm2, xmm15, [rsi + 8]
    vbroadcastss zmm2, xmm2
    vmulss       xmm3, xmm15, [rsi + 12]
    vbroadcastss zmm3, xmm3
    add     rsi, 16

    mov     r10, rdi                /* W row 0 */
    lea     rbx, [rdi + r12]        /* W row 1 */
    lea     r9,  [rdi + r13]        /* W row 2 */
    lea     r15, [rdi + r14]        /* W row 3 */
    mov     r11, rdx                /* act ptr */
    mov     rax, r8                 /* remaining N */

    cmp     rax, 16
    jb      .Lsgd_row4_tail

.Lsgd_row4_j16:
    vmovups     zmm4, [r11]
    vmovups     zmm5, [r10]
    vfmadd231ps zmm5, zmm0, zmm4
    vmovups     [r10], zmm5
    vmovups     zmm6, [rbx]
    vfmadd231ps zmm6, zmm1, zmm4
    vmovups     [rbx], zmm6
    vmovups     zmm7, [r9]
    vfmadd231ps zmm7, zmm2, zmm4
    vmovups     [r9], zmm7
    vmovups     zmm8, [r15]
    vfmadd231ps zmm8, zmm3, zmm4
    vmovups     [r15], zmm8
    add         r10, 64
    add         rbx, 64
    add         r9,  64
    add         r15, 64
    add         r11, 64
    sub         rax, 16
    cmp         rax, 16
    jae         .Lsgd_row4_j16

.Lsgd_row4_tail:
    test    rax, rax
    jz      .Lsgd_row4_next
    mov     ebp, -1
    bzhi    ebp, ebp, eax
    kmovw   k1, ebp
    vmovups     zmm4{k1}{z}, [r11]
    vmovups     zmm5{k1}{z}, [r10]
    vfmadd231ps zmm5, zmm0, zmm4
    vmovups     [r10]{k1}, zmm5
    vmovups     zmm6{k1}{z}, [rbx]
    vfmadd231ps zmm6, zmm1, zmm4
    vmovups     [rbx]{k1}, zmm6
    vmovups     zmm7{k1}{z}, [r9]
    vfmadd231ps zmm7, zmm2, zmm4
    vmovups     [r9]{k1}, zmm7
    vmovups     zmm8{k1}{z}, [r15]
    vfmadd231ps zmm8, zmm3, zmm4
    vmovups     [r15]{k1}, zmm8

.Lsgd_row4_next:
    lea     rdi, [rdi + r12 * 4]
    sub     rcx, 4
    cmp     rcx, 4
    jae     .Lsgd_row4

.Lsgd_row1_check:
    test    rcx, rcx
    jz      .Lsgd_done

.Lsgd_row1:
    vmulss       xmm0, xmm15, [rsi]
    vbroadcastss zmm0, xmm0
    add     rsi, 4

    mov     r10, rdi
    mov     r11, rdx
    mov     rax, r8

    cmp     rax, 16
    jb      .Lsgd_row1_tail

.Lsgd_row1_j16:
    vmovups     zmm5, [r10]
    vfmadd231ps zmm5, zmm0, [r11]
    vmovups     [r10], zmm5
    add         r10, 64
    add         r11, 64
    sub         rax, 16
    cmp         rax, 16
    jae         .Lsgd_row1_j16

.Lsgd_row1_tail:
    test    rax, rax
    jz      .Lsgd_row1_next
    mov     ebp, -1
    bzhi    ebp, ebp, eax
    kmovw   k1, ebp
    vmovups     zmm4{k1}{z}, [r11]
    vmovups     zmm5{k1}{z}, [r10]
    vfmadd231ps zmm5, zmm0, zmm4
    vmovups     [r10]{k1}, zmm5

.Lsgd_row1_next:
    add     rdi, r12
    dec     rcx
    jnz     .Lsgd_row1

.Lsgd_done:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    vzeroupper
.Lsgd_ret:
    ret
.size asm_fused_sgd_outer_avx512_f32, .-asm_fused_sgd_outer_avx512_f32


/* ============================================================================
 * void asm_transpose_avx512_f32(const float* src, float* dst, int rows, int cols)
 *   rdi = src (rows x cols)
 *   rsi = dst (cols x rows)
 *   edx = rows
 *   ecx = cols
 *   Cache-friendly 8x8 SIMD block transpose + edge cleanup
 * ============================================================================ */
.globl asm_transpose_avx512_f32
.type asm_transpose_avx512_f32, @function
asm_transpose_avx512_f32:
    test    edx, edx
    jle     .Ltr_ret
    test    ecx, ecx
    jle     .Ltr_ret

    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15

    mov     edx, edx                /* rows */
    mov     ecx, ecx                /* cols */
    lea     r8,  [rcx * 4]          /* src_stride = cols * 4 */
    lea     r9,  [rdx * 4]          /* dst_stride = rows * 4 */

    xor     r10, r10                /* i = 0 */
    mov     r14, rdx
    and     r14, ~7                 /* rows_blk = rows & ~7 */
    mov     r15, rcx
    and     r15, ~7                 /* cols_blk = cols & ~7 */

.Ltr_i8:
    cmp     r10, r14
    jae     .Ltr_rem_rows

    xor     r11, r11                /* j = 0 */
.Ltr_j8:
    cmp     r11, r15
    jae     .Ltr_i8_edge_cols

    /* src_blk = src + i * src_stride + j * 4 */
    mov     rax, r10
    imul    rax, r8
    lea     rax, [rdi + rax]
    lea     rax, [rax + r11 * 4]

    /* Load 8 rows of 8 floats into ymm0..ymm7 */
    vmovups ymm0, [rax]
    add     rax, r8
    vmovups ymm1, [rax]
    add     rax, r8
    vmovups ymm2, [rax]
    add     rax, r8
    vmovups ymm3, [rax]
    add     rax, r8
    vmovups ymm4, [rax]
    add     rax, r8
    vmovups ymm5, [rax]
    add     rax, r8
    vmovups ymm6, [rax]
    add     rax, r8
    vmovups ymm7, [rax]

    /* Stage 1: 2x2 interleave */
    vunpcklps ymm8,  ymm0, ymm1
    vunpckhps ymm9,  ymm0, ymm1
    vunpcklps ymm10, ymm2, ymm3
    vunpckhps ymm11, ymm2, ymm3
    vunpcklps ymm12, ymm4, ymm5
    vunpckhps ymm13, ymm4, ymm5
    vunpcklps ymm14, ymm6, ymm7
    vunpckhps ymm15, ymm6, ymm7

    /* Stage 2: 4x4 shuffle */
    vshufps ymm0, ymm8,  ymm10, 0x44
    vshufps ymm1, ymm8,  ymm10, 0xEE
    vshufps ymm2, ymm9,  ymm11, 0x44
    vshufps ymm3, ymm9,  ymm11, 0xEE
    vshufps ymm4, ymm12, ymm14, 0x44
    vshufps ymm5, ymm12, ymm14, 0xEE
    vshufps ymm6, ymm13, ymm15, 0x44
    vshufps ymm7, ymm13, ymm15, 0xEE

    /* Stage 3: 128-bit lane permute -> complete 8x8 transpose */
    vperm2f128 ymm8,  ymm0, ymm4, 0x20
    vperm2f128 ymm9,  ymm1, ymm5, 0x20
    vperm2f128 ymm10, ymm2, ymm6, 0x20
    vperm2f128 ymm11, ymm3, ymm7, 0x20
    vperm2f128 ymm12, ymm0, ymm4, 0x31
    vperm2f128 ymm13, ymm1, ymm5, 0x31
    vperm2f128 ymm14, ymm2, ymm6, 0x31
    vperm2f128 ymm15, ymm3, ymm7, 0x31

    /* dst_blk = dst + j * dst_stride + i * 4 */
    mov     rbx, r11
    imul    rbx, r9
    lea     rbx, [rsi + rbx]
    lea     rbx, [rbx + r10 * 4]

    vmovups [rbx], ymm8
    add     rbx, r9
    vmovups [rbx], ymm9
    add     rbx, r9
    vmovups [rbx], ymm10
    add     rbx, r9
    vmovups [rbx], ymm11
    add     rbx, r9
    vmovups [rbx], ymm12
    add     rbx, r9
    vmovups [rbx], ymm13
    add     rbx, r9
    vmovups [rbx], ymm14
    add     rbx, r9
    vmovups [rbx], ymm15

    add     r11, 8
    jmp     .Ltr_j8

.Ltr_i8_edge_cols:
    /* Handle remaining columns j = cols_blk .. cols-1 for rows r10 .. r10+7 */
    cmp     r11, rcx
    jae     .Ltr_i8_next

    mov     r12, r10                /* r = r10 */
    lea     r13, [r10 + 8]          /* r_end = r10 + 8 */
.Ltr_ec_row:
    mov     rbp, r11                /* c = cols_blk */
    mov     rax, r12
    imul    rax, r8
    lea     rax, [rdi + rax]        /* src + r * src_stride */
.Ltr_ec_col:
    mov     ebx, [rax + rbp * 4]
    push    rax
    mov     rax, rbp
    imul    rax, r9
    add     rax, rsi
    mov     [rax + r12 * 4], ebx
    pop     rax
    inc     rbp
    cmp     rbp, rcx
    jb      .Ltr_ec_col

    inc     r12
    cmp     r12, r13
    jb      .Ltr_ec_row

.Ltr_i8_next:
    add     r10, 8
    jmp     .Ltr_i8

.Ltr_rem_rows:
    /* Handle remaining rows i = rows_blk .. rows-1 for all cols 0 .. cols-1 */
    cmp     r10, rdx
    jae     .Ltr_done

    xor     r11, r11
    mov     rax, r10
    imul    rax, r8
    lea     rax, [rdi + rax]
.Ltr_rr_col:
    mov     ebx, [rax + r11 * 4]
    push    rax
    mov     rax, r11
    imul    rax, r9
    add     rax, rsi
    mov     [rax + r10 * 4], ebx
    pop     rax
    inc     r11
    cmp     r11, rcx
    jb      .Ltr_rr_col

    inc     r10
    jmp     .Ltr_rem_rows

.Ltr_done:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    vzeroupper
.Ltr_ret:
    ret
.size asm_transpose_avx512_f32, .-asm_transpose_avx512_f32


/* ============================================================================
 * uint32_t asm_bswap32_zen5(uint32_t value)
 *   edi = value -> returns eax = byte-swapped value
 * ============================================================================ */
.globl asm_bswap32_zen5
.type asm_bswap32_zen5, @function
asm_bswap32_zen5:
    mov     eax, edi
    bswap   eax
    ret
.size asm_bswap32_zen5, .-asm_bswap32_zen5


/* ============================================================================
 * uint64_t asm_rdtscp(void)
 *   Hardware-serialized 64-bit CPU cycle counter on AMD Zen 5.
 *   Returns rax = 64-bit timestamp counter (clobbers ecx, edx).
 * ============================================================================ */
.globl asm_rdtscp
.type asm_rdtscp, @function
asm_rdtscp:
    rdtscp
    shl     rdx, 32
    or      rax, rdx
    ret
.size asm_rdtscp, .-asm_rdtscp


/* Mark stack as non-executable for ELF security */
.section .note.GNU-stack,"",@progbits
```

---

## 6. High-Level C++ Source Code

### 6.1 `src/Neural_Network.h`
```cpp
#pragma once

#include <iostream>
#include <vector>
#include <string>

enum class ComputeBackend {
    CPP,
    ASM
};

class Neural_Matrix {
private:
    int rows, cols;
    std::vector<float> data;
    static ComputeBackend s_backend;

    friend class Neural_Network;

public:
    Neural_Matrix(int r, int c);

    static void set_backend(ComputeBackend backend);
    static ComputeBackend get_backend();

    int get_rows() const { return rows; }
    int get_cols() const { return cols; }
    const std::vector<float>& raw_data() const { return data; }
    std::vector<float>& raw_data() { return data; }

    void randomize();
    void print() const;
    void apply_relu();
    void relu_derivative(const Neural_Matrix& matrix);
    void apply_sigmoid();
    void sigmoid_derivative(const Neural_Matrix& pre_activations);
    void multiply_scalar(float scalar);
    void subtract(const Neural_Matrix& other);
    void add(const Neural_Matrix& other);

    Neural_Matrix transpose() const;
    Neural_Matrix multiply(const Neural_Matrix& other) const;
};

class Neural_Network {
private:
    std::vector<int> topology;
    std::vector<Neural_Matrix> weights;
    std::vector<Neural_Matrix> biases;

    std::vector<Neural_Matrix> layer_outputs;
    std::vector<Neural_Matrix> layer_activations;

public:
    explicit Neural_Network(std::vector<int> topology);
    std::vector<float> forward(const std::vector<float>& input);

    float calculate_mse(const std::vector<float>& predicted, const std::vector<float>& target);
    void backpropagate(const std::vector<float>& target, float learning_rate);

    void save_model(const std::string& filename) const;
    void load_model(const std::string& filename);
    const std::vector<int>& get_topology() const { return topology; }
};
```

### 6.2 `src/Neural_Network.cpp`
```cpp
#include "Neural_Network.h"
#include "asm_kernels.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

ComputeBackend Neural_Matrix::s_backend = ComputeBackend::ASM;

void Neural_Matrix::set_backend(ComputeBackend backend) {
    s_backend = backend;
}

ComputeBackend Neural_Matrix::get_backend() {
    return s_backend;
}

Neural_Matrix::Neural_Matrix(int r, int c) {
    rows = r;
    cols = c;
    data.resize(static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols), 0.0f);
}

void Neural_Matrix::randomize() {
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<float> dis(-1.0f, 1.0f);

    for (std::size_t i = 0; i < data.size(); ++i) {
        data[i] = dis(gen);
    }
}

void Neural_Matrix::print() const {
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            std::cout << data[i * cols + j] << " ";
        }
        std::cout << "\n";
    }
    std::cout << "\n";
}

void Neural_Matrix::apply_relu() {
    if (s_backend == ComputeBackend::ASM) {
        asm_relu_f32(data.data(), data.size());
        return;
    }
    for (std::size_t i = 0; i < data.size(); ++i) {
        data[i] = std::max(0.0f, data[i]);
    }
}

void Neural_Matrix::relu_derivative(const Neural_Matrix& matrix) {
    if (this->data.size() != matrix.data.size()) {
        throw std::runtime_error("ReLU derivative: Matrix sizes do not match.");
    }
    if (s_backend == ComputeBackend::ASM) {
        asm_relu_deriv_f32(data.data(), matrix.data.data(), data.size());
        return;
    }
    for (std::size_t i = 0; i < data.size(); ++i) {
        if (matrix.data[i] <= 0.0f) {
            data[i] = 0.0f;
        }
    }
}

void Neural_Matrix::apply_sigmoid() {
    for (std::size_t i = 0; i < data.size(); ++i) {
        float x = std::max(-40.0f, std::min(40.0f, data[i]));
        data[i] = 1.0f / (1.0f + std::exp(-x));
    }
}

void Neural_Matrix::sigmoid_derivative(const Neural_Matrix& pre_activations) {
    if (this->data.size() != pre_activations.data.size()) {
        throw std::runtime_error("Sigmoid derivative error: Matrix sizes mismatch.");
    }
    for (std::size_t i = 0; i < data.size(); ++i) {
        float x = std::max(-40.0f, std::min(40.0f, pre_activations.data[i]));
        float sig = 1.0f / (1.0f + std::exp(-x));
        this->data[i] *= sig * (1.0f - sig);
    }
}

void Neural_Matrix::multiply_scalar(float scalar) {
    if (s_backend == ComputeBackend::ASM) {
        asm_vec_scale_f32(data.data(), scalar, data.size());
        return;
    }
    for (std::size_t i = 0; i < data.size(); ++i) {
        this->data[i] *= scalar;
    }
}

void Neural_Matrix::subtract(const Neural_Matrix& other) {
    if (rows != other.rows || cols != other.cols) {
        throw std::runtime_error("Subtract: Matrix dimensions do not match.");
    }
    if (s_backend == ComputeBackend::ASM) {
        asm_vec_sub_f32(data.data(), other.data.data(), data.size());
        return;
    }
    for (std::size_t i = 0; i < data.size(); ++i) {
        data[i] -= other.data[i];
    }
}

void Neural_Matrix::add(const Neural_Matrix& other) {
    if (this->rows != other.rows || this->cols != other.cols) {
        throw std::runtime_error("Matrix dimensions must be the same for sum.");
    }
    if (s_backend == ComputeBackend::ASM) {
        asm_vec_add_f32(data.data(), other.data.data(), data.size());
        return;
    }
    for (std::size_t i = 0; i < this->data.size(); ++i) {
        this->data[i] += other.data[i];
    }
}

Neural_Matrix Neural_Matrix::transpose() const {
    Neural_Matrix result(this->cols, this->rows);

    for (int i = 0; i < this->rows; ++i) {
        for (int j = 0; j < this->cols; ++j) {
            result.data[j * result.cols + i] = this->data[i * this->cols + j];
        }
    }
    return result;
}

Neural_Matrix Neural_Matrix::multiply(const Neural_Matrix& other) const {
    if (this->cols != other.rows) {
        throw std::runtime_error("Matrix dimensions are incompatible.");
    }

    Neural_Matrix result(this->rows, other.cols);

    if (s_backend == ComputeBackend::ASM) {
        asm_matmul_f32(
            this->data.data(),
            other.data.data(),
            result.data.data(),
            this->rows,
            this->cols,
            other.cols
        );
        return result;
    }

    for (int i = 0; i < result.rows; ++i) {
        for (int j = 0; j < result.cols; ++j) {
            float sum = 0.0f;
            for (int k = 0; k < this->cols; ++k) {
                sum += this->data[i * this->cols + k] * other.data[k * other.cols + j];
            }
            result.data[i * result.cols + j] = sum;
        }
    }

    return result;
}

Neural_Network::Neural_Network(std::vector<int> topology) {
    this->topology = std::move(topology);

    for (std::size_t i = 0; i + 1 < this->topology.size(); ++i) {
        Neural_Matrix weight_matrix(this->topology[i + 1], this->topology[i]);
        weight_matrix.randomize();
        weights.push_back(std::move(weight_matrix));

        Neural_Matrix bias_matrix(this->topology[i + 1], 1);
        bias_matrix.randomize();
        biases.push_back(std::move(bias_matrix));
    }
}

std::vector<float> Neural_Network::forward(const std::vector<float>& input) {
    layer_activations.clear();
    layer_outputs.clear();

    Neural_Matrix current_layer(static_cast<int>(input.size()), 1);
    current_layer.data = input;

    layer_activations.push_back(current_layer);

    for (std::size_t i = 0; i < weights.size(); ++i) {
        current_layer = weights[i].multiply(current_layer); // W * X
        current_layer.add(biases[i]);                       // (W * X) + B

        layer_outputs.push_back(current_layer);

        if (i < weights.size() - 1) {
            current_layer.apply_relu();    // ReLU(W * X + B)
        } else {
            current_layer.apply_sigmoid(); // Sigmoid(W * X + B)
        }

        layer_activations.push_back(current_layer);
    }

    return current_layer.data;
}

float Neural_Network::calculate_mse(const std::vector<float>& predicted, const std::vector<float>& target) {
    if (predicted.size() != target.size()) {
        throw std::runtime_error("MSE calculation: vector sizes not the same!");
    }
    if (predicted.empty()) {
        throw std::runtime_error("MSE calculation: vector size is zero!");
    }

    float difference = 0.0f;
    for (std::size_t i = 0; i < predicted.size(); ++i) {
        float diff = predicted[i] - target[i];
        difference += diff * diff;
    }
    return difference / static_cast<float>(predicted.size());
}

void Neural_Network::backpropagate(const std::vector<float>& target, float learning_rate) {
    Neural_Matrix error(static_cast<int>(target.size()), 1);
    for (std::size_t i = 0; i < target.size(); ++i) {
        float pred = layer_activations.back().data[i];
        error.data[i] = 2.0f * (pred - target[i]);
    }

    for (int i = static_cast<int>(weights.size()) - 1; i >= 0; --i) {
        Neural_Matrix gradients = error;

        if (i < static_cast<int>(weights.size()) - 1) {
            gradients.relu_derivative(layer_outputs[i]);
        } else {
            gradients.sigmoid_derivative(layer_outputs[i]);
        }

        Neural_Matrix prev_activation_T = layer_activations[i].transpose();
        Neural_Matrix weight_deltas = gradients.multiply(prev_activation_T);

        Neural_Matrix bias_deltas = gradients;
        bias_deltas.multiply_scalar(learning_rate);
        biases[i].subtract(bias_deltas);

        weight_deltas.multiply_scalar(learning_rate);
        Neural_Matrix old_weights = weights[i];
        weights[i].subtract(weight_deltas);

        if (i > 0) {
            Neural_Matrix weights_T = old_weights.transpose();
            error = weights_T.multiply(gradients);
        }
    }
}

void Neural_Network::save_model(const std::string& filename) const {
    std::ofstream out(filename, std::ios::out | std::ios::binary);
    if (!out.is_open()) {
        throw std::runtime_error("Save model: File could not be opened.");
    }

    std::size_t topology_size = topology.size();
    out.write(reinterpret_cast<const char*>(&topology_size), sizeof(std::size_t));
    out.write(reinterpret_cast<const char*>(topology.data()),
              static_cast<std::streamsize>(topology_size * sizeof(int)));

    for (std::size_t i = 0; i < weights.size(); ++i) {
        std::size_t weights_size = weights[i].data.size();
        out.write(reinterpret_cast<const char*>(weights[i].data.data()),
                  static_cast<std::streamsize>(weights_size * sizeof(float)));

        std::size_t biases_size = biases[i].data.size();
        out.write(reinterpret_cast<const char*>(biases[i].data.data()),
                  static_cast<std::streamsize>(biases_size * sizeof(float)));
    }

    out.close();
}

void Neural_Network::load_model(const std::string& filename) {
    std::ifstream in(filename, std::ios::in | std::ios::binary);
    if (!in.is_open()) {
        throw std::runtime_error("Load model: File could not be opened: " + filename);
    }

    std::size_t topology_size = 0;
    in.read(reinterpret_cast<char*>(&topology_size), sizeof(std::size_t));

    topology.resize(topology_size);
    in.read(reinterpret_cast<char*>(topology.data()),
            static_cast<std::streamsize>(topology_size * sizeof(int)));

    weights.clear();
    biases.clear();
    for (std::size_t i = 0; i + 1 < topology_size; ++i) {
        weights.emplace_back(topology[i + 1], topology[i]);
        biases.emplace_back(topology[i + 1], 1);
    }

    for (std::size_t i = 0; i < weights.size(); ++i) {
        std::size_t weights_size = weights[i].data.size();
        in.read(reinterpret_cast<char*>(weights[i].data.data()),
                static_cast<std::streamsize>(weights_size * sizeof(float)));

        std::size_t biases_size = biases[i].data.size();
        in.read(reinterpret_cast<char*>(biases[i].data.data()),
                static_cast<std::streamsize>(biases_size * sizeof(float)));
    }

    in.close();
}
```

### 6.3 `src/main.cpp`
```cpp
#include "Neural_Network.h"
#include "asm_kernels.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using Clock = std::chrono::high_resolution_clock;

static uint32_t reverse_int_cpp(uint32_t i) {
    uint32_t c1 = i & 255u;
    uint32_t c2 = (i >> 8) & 255u;
    uint32_t c3 = (i >> 16) & 255u;
    uint32_t c4 = (i >> 24) & 255u;
    return (c1 << 24) | (c2 << 16) | (c3 << 8) | c4;
}

static uint32_t reverse_int(uint32_t i) {
    if (Neural_Matrix::get_backend() == ComputeBackend::ASM) {
        return asm_bswap32(i);
    }
    return reverse_int_cpp(i);
}

static std::vector<float> load_custom_bmp(const std::string& filepath) {
    std::ifstream f(filepath, std::ios::binary);
    if (!f) {
        throw std::runtime_error("BMP file not found: " + filepath);
    }

    unsigned char info[54];
    f.read(reinterpret_cast<char*>(info), 54);

    std::vector<float> pixels(784);
    unsigned char rgb[3];

    for (int y = 27; y >= 0; --y) {
        for (int x = 0; x < 28; ++x) {
            f.read(reinterpret_cast<char*>(rgb), 3);
            float gray = (rgb[0] + rgb[1] + rgb[2]) / 3.0f;
            pixels[y * 28 + x] = 1.0f - (gray / 255.0f);
        }
    }
    return pixels;
}

static void read_mnist(const std::string& image_path,
                       const std::string& label_path,
                       std::vector<std::vector<float>>& images,
                       std::vector<std::vector<float>>& labels,
                       int max_images = -1) {
    std::ifstream file_images(image_path, std::ios::binary);
    std::ifstream file_labels(label_path, std::ios::binary);

    if (!file_images.is_open() || !file_labels.is_open()) {
        throw std::runtime_error("MNIST files not found: " + image_path + " / " + label_path);
    }

    uint32_t magic = 0, num_images = 0, n_rows = 0, n_cols = 0;
    file_images.read(reinterpret_cast<char*>(&magic), sizeof(magic));
    file_images.read(reinterpret_cast<char*>(&num_images), sizeof(num_images));
    file_images.read(reinterpret_cast<char*>(&n_rows), sizeof(n_rows));
    file_images.read(reinterpret_cast<char*>(&n_cols), sizeof(n_cols));

    num_images = reverse_int(num_images);
    n_rows = reverse_int(n_rows);
    n_cols = reverse_int(n_cols);

    uint32_t label_magic = 0, label_count = 0;
    file_labels.read(reinterpret_cast<char*>(&label_magic), sizeof(label_magic));
    file_labels.read(reinterpret_cast<char*>(&label_count), sizeof(label_count));

    int count = static_cast<int>(num_images);
    if (max_images > 0 && max_images < count) {
        count = max_images;
    }

    const int img_pixels = static_cast<int>(n_rows * n_cols);
    std::vector<unsigned char> raw_img(img_pixels);
    std::vector<unsigned char> raw_labels(count);
    file_labels.read(reinterpret_cast<char*>(raw_labels.data()), count);

    images.reserve(count);
    labels.reserve(count);

    for (int i = 0; i < count; ++i) {
        file_images.read(reinterpret_cast<char*>(raw_img.data()), img_pixels);
        std::vector<float> image(img_pixels);
        for (int p = 0; p < img_pixels; ++p) {
            image[p] = static_cast<float>(raw_img[p]) / 255.0f;
        }
        images.push_back(std::move(image));

        std::vector<float> label(10, 0.0f);
        label[raw_labels[i]] = 1.0f;
        labels.push_back(std::move(label));
    }
}

static int argmax(const std::vector<float>& v) {
    int best = 0;
    for (std::size_t i = 1; i < v.size(); ++i) {
        if (v[i] > v[best]) {
            best = static_cast<int>(i);
        }
    }
    return best;
}

static float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    float m = 0.0f;
    for (std::size_t i = 0; i < a.size(); ++i) {
        m = std::max(m, std::fabs(a[i] - b[i]));
    }
    return m;
}

static int run_verify() {
    std::cout << "=== x86-64 AVX2/FMA Assembly Kernel Verification ===\n\n";
    std::mt19937 gen(42);
    std::uniform_real_distribution<float> dis(-2.0f, 2.0f);

    bool all_ok = true;
    auto check = [&](const std::string& name, float diff, float tol = 1e-4f) {
        bool pass = diff <= tol;
        all_ok = all_ok && pass;
        std::cout << std::left << std::setw(34) << name
                  << " | max_diff = " << std::scientific << std::setprecision(2) << diff
                  << " | " << (pass ? "PASS" : "FAIL") << "\n";
    };

    // 1. Test odd/non-multiple-of-8 vector sizes (e.g. 103) and large sizes (e.g. 784)
    for (int sz : {1, 7, 8, 15, 37, 103, 784}) {
        std::vector<float> a(sz), b(sz);
        for (int i = 0; i < sz; ++i) {
            a[i] = dis(gen);
            b[i] = dis(gen);
        }

        // vec_add
        auto a_cpp = a, a_asm = a;
        for (int i = 0; i < sz; ++i) a_cpp[i] += b[i];
        asm_vec_add_f32(a_asm.data(), b.data(), sz);
        if (sz == 103) check("asm_vec_add_f32 (n=103)", max_abs_diff(a_cpp, a_asm));
        else if (max_abs_diff(a_cpp, a_asm) > 1e-5f) all_ok = false;

        // vec_sub
        a_cpp = a; a_asm = a;
        for (int i = 0; i < sz; ++i) a_cpp[i] -= b[i];
        asm_vec_sub_f32(a_asm.data(), b.data(), sz);
        if (sz == 103) check("asm_vec_sub_f32 (n=103)", max_abs_diff(a_cpp, a_asm));
        else if (max_abs_diff(a_cpp, a_asm) > 1e-5f) all_ok = false;

        // vec_scale
        a_cpp = a; a_asm = a;
        float s = 0.375f;
        for (int i = 0; i < sz; ++i) a_cpp[i] *= s;
        asm_vec_scale_f32(a_asm.data(), s, sz);
        if (sz == 103) check("asm_vec_scale_f32 (n=103)", max_abs_diff(a_cpp, a_asm));
        else if (max_abs_diff(a_cpp, a_asm) > 1e-5f) all_ok = false;

        // relu
        a_cpp = a; a_asm = a;
        for (int i = 0; i < sz; ++i) a_cpp[i] = std::max(0.0f, a_cpp[i]);
        asm_relu_f32(a_asm.data(), sz);
        if (sz == 103) check("asm_relu_f32 (n=103)", max_abs_diff(a_cpp, a_asm));
        else if (max_abs_diff(a_cpp, a_asm) > 1e-5f) all_ok = false;

        // relu_deriv
        a_cpp = a; a_asm = a;
        for (int i = 0; i < sz; ++i) if (b[i] <= 0.0f) a_cpp[i] = 0.0f;
        asm_relu_deriv_f32(a_asm.data(), b.data(), sz);
        if (sz == 103) check("asm_relu_deriv_f32 (n=103)", max_abs_diff(a_cpp, a_asm));
        else if (max_abs_diff(a_cpp, a_asm) > 1e-5f) all_ok = false;
    }

    // 2. Test GEMV (N == 1) with unaligned K (e.g. 784, 73, 35, 7)
    for (auto [M, K] : std::vector<std::pair<int, int>>{{128, 784}, {10, 128}, {19, 73}, {5, 7}}) {
        Neural_Matrix A(M, K), B(K, 1);
        for (auto& x : A.raw_data()) x = dis(gen);
        for (auto& x : B.raw_data()) x = dis(gen);

        Neural_Matrix::set_backend(ComputeBackend::CPP);
        Neural_Matrix C_cpp = A.multiply(B);
        Neural_Matrix::set_backend(ComputeBackend::ASM);
        Neural_Matrix C_asm = A.multiply(B);

        check("asm_matmul_f32 GEMV (" + std::to_string(M) + "x" + std::to_string(K) + ")",
              max_abs_diff(C_cpp.raw_data(), C_asm.raw_data()));
    }

    // 3. Test GEMM (N > 1) including outer product and square/rectangular sizes
    struct Shape { int M, K, N; };
    for (auto [M, K, N] : std::vector<Shape>{{128, 1, 784}, {17, 29, 35}, {64, 64, 64}}) {
        Neural_Matrix A(M, K), B(K, N);
        for (auto& x : A.raw_data()) x = dis(gen);
        for (auto& x : B.raw_data()) x = dis(gen);

        Neural_Matrix::set_backend(ComputeBackend::CPP);
        Neural_Matrix C_cpp = A.multiply(B);
        Neural_Matrix::set_backend(ComputeBackend::ASM);
        Neural_Matrix C_asm = A.multiply(B);

        check("asm_matmul_f32 GEMM (" + std::to_string(M) + "x" + std::to_string(K) + "x" + std::to_string(N) + ")",
              max_abs_diff(C_cpp.raw_data(), C_asm.raw_data()));
    }

    // 4. Test hardware bswap32 & rdtsc
    uint32_t sample = 0x12345678u;
    uint32_t sw_cpp = reverse_int_cpp(sample);
    uint32_t sw_asm = asm_bswap32(sample);
    check("asm_bswap32 (0x12345678)", sw_cpp == sw_asm ? 0.0f : 1.0f, 0.0f);

    uint64_t t0 = asm_rdtsc();
    uint64_t t1 = asm_rdtsc();
    check("asm_rdtsc (monotonic)", t1 >= t0 ? 0.0f : 1.0f, 0.0f);

    std::cout << "\nOverall Verification: " << (all_ok ? "ALL TESTS PASSED" : "FAILED") << "\n";
    return all_ok ? 0 : 1;
}

static int run_test(ComputeBackend backend) {
    Neural_Matrix::set_backend(backend);
    std::string bname = (backend == ComputeBackend::ASM) ? "x86-64 AVX2/FMA ASM" : "Pure C++";

    std::cout << "=== MNIST 10,000 Test Evaluation (" << bname << ") ===\n";

    std::vector<std::vector<float>> test_images, test_labels;
    read_mnist("data/t10k-images.idx3-ubyte", "data/t10k-labels.idx1-ubyte", test_images, test_labels);

    Neural_Network nn({784, 128, 10});
    nn.load_model("data/mnist_model.bin");

    int correct = 0;
    const int total = static_cast<int>(test_images.size());

    auto t_start = Clock::now();
    uint64_t c_start = asm_rdtsc();

    for (int i = 0; i < total; ++i) {
        std::vector<float> pred = nn.forward(test_images[i]);
        if (argmax(pred) == argmax(test_labels[i])) {
            ++correct;
        }
    }

    uint64_t c_end = asm_rdtsc();
    auto t_end = Clock::now();

    double ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    double accuracy = (100.0 * correct) / total;

    std::cout << std::fixed << std::setprecision(2);
    std::cout << "Backend        : " << bname << "\n";
    std::cout << "Total Images   : " << total << "\n";
    std::cout << "Correct        : " << correct << "\n";
    std::cout << "Incorrect      : " << (total - correct) << "\n";
    std::cout << "Accuracy       : " << accuracy << "%\n";
    std::cout << "Elapsed Time   : " << ms << " ms (" << (ms * 1000.0 / total) << " us/image)\n";
    std::cout << "CPU Cycles     : " << (c_end - c_start) << " (" << ((c_end - c_start) / total) << " cycles/image)\n";
    return 0;
}

static int run_bmp(const std::string& path, ComputeBackend backend) {
    Neural_Matrix::set_backend(backend);
    Neural_Network nn({784, 128, 10});
    nn.load_model("data/mnist_model.bin");

    std::vector<std::string> files;
    if (!path.empty()) {
        files.push_back(path);
    } else {
        files = {
            "data/1test.bmp", "data/2test.bmp", "data/3test.bmp",
            "data/5test.bmp", "data/6test.bmp", "data/7test.bmp",
            "data/8test.bmp", "data/9test.bmp"
        };
    }

    std::cout << "=== Hand-Drawn BMP Digit Recognition ("
              << (backend == ComputeBackend::ASM ? "x86-64 AVX2/FMA ASM" : "Pure C++")
              << ") ===\n";

    for (const auto& f : files) {
        std::vector<float> img = load_custom_bmp(f);
        std::vector<float> pred = nn.forward(img);
        int digit = argmax(pred);
        std::cout << std::left << std::setw(20) << f
                  << " -> Predicted: " << digit
                  << " (confidence: " << std::fixed << std::setprecision(2)
                  << (pred[digit] * 100.0f) << "%)\n";
    }
    return 0;
}

static int run_bench() {
    std::cout << "=======================================================================\n";
    std::cout << "   HYBRID NEURAL NETWORK BENCHMARK: Pure C++ vs x86-64 AVX2/FMA ASM\n";
    std::cout << "=======================================================================\n\n";

    // --- Part 1: Kernel Micro-Benchmarks ---
    std::mt19937 gen(123);
    std::uniform_real_distribution<float> dis(-1.0f, 1.0f);

    auto print_row = [](const std::string& label, double cpp_ms, double asm_ms,
                        uint64_t cpp_cyc, uint64_t asm_cyc) {
        double speedup = cpp_ms / asm_ms;
        std::cout << std::left << std::setw(30) << label
                  << std::right << std::fixed << std::setprecision(2)
                  << std::setw(10) << cpp_ms << " ms"
                  << std::setw(10) << asm_ms << " ms"
                  << std::setw(9) << speedup << "x"
                  << std::setw(12) << (cpp_cyc / 1000000ULL) << "M"
                  << std::setw(11) << (asm_cyc / 1000000ULL) << "M\n";
    };

    std::cout << std::left << std::setw(30) << "Benchmark"
              << std::right << std::setw(13) << "Pure C++"
              << std::setw(13) << "x86-64 ASM"
              << std::setw(10) << "Speedup"
              << std::setw(13) << "C++ Cycles"
              << std::setw(12) << "ASM Cycles\n";
    std::cout << std::string(91, '-') << "\n";

    // Micro 1: GEMV 128 x 784 (Layer 1 forward) x 10,000 iters
    {
        Neural_Matrix W(128, 784), X(784, 1);
        for (auto& v : W.raw_data()) v = dis(gen);
        for (auto& v : X.raw_data()) v = dis(gen);
        constexpr int ITERS = 10000;
        volatile float sink = 0.0f;

        Neural_Matrix::set_backend(ComputeBackend::CPP);
        auto t0 = Clock::now();
        uint64_t c0 = asm_rdtsc();
        for (int i = 0; i < ITERS; ++i) {
            auto r = W.multiply(X);
            sink += r.raw_data()[0];
        }
        uint64_t c1 = asm_rdtsc();
        auto t1 = Clock::now();
        double cpp_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        Neural_Matrix::set_backend(ComputeBackend::ASM);
        auto t2 = Clock::now();
        uint64_t c2 = asm_rdtsc();
        for (int i = 0; i < ITERS; ++i) {
            auto r = W.multiply(X);
            sink += r.raw_data()[0];
        }
        uint64_t c3 = asm_rdtsc();
        auto t3 = Clock::now();
        double asm_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
        (void)sink;

        print_row("GEMV 128x784 (10k iters)", cpp_ms, asm_ms, c1 - c0, c3 - c2);
    }

    // Micro 2: GEMM 128x1 * 1x784 (Layer 1 backprop outer product) x 10,000 iters
    {
        Neural_Matrix G(128, 1), A_T(1, 784);
        for (auto& v : G.raw_data()) v = dis(gen);
        for (auto& v : A_T.raw_data()) v = dis(gen);
        constexpr int ITERS = 10000;
        volatile float sink = 0.0f;

        Neural_Matrix::set_backend(ComputeBackend::CPP);
        auto t0 = Clock::now();
        uint64_t c0 = asm_rdtsc();
        for (int i = 0; i < ITERS; ++i) {
            auto r = G.multiply(A_T);
            sink += r.raw_data()[0];
        }
        uint64_t c1 = asm_rdtsc();
        auto t1 = Clock::now();
        double cpp_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        Neural_Matrix::set_backend(ComputeBackend::ASM);
        auto t2 = Clock::now();
        uint64_t c2 = asm_rdtsc();
        for (int i = 0; i < ITERS; ++i) {
            auto r = G.multiply(A_T);
            sink += r.raw_data()[0];
        }
        uint64_t c3 = asm_rdtsc();
        auto t3 = Clock::now();
        double asm_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
        (void)sink;

        print_row("GEMM 128x1 * 1x784 (10k)", cpp_ms, asm_ms, c1 - c0, c3 - c2);
    }

    // Micro 3: Dense GEMM 128x128 * 128x128 x 200 iters
    {
        Neural_Matrix A(128, 128), B(128, 128);
        for (auto& v : A.raw_data()) v = dis(gen);
        for (auto& v : B.raw_data()) v = dis(gen);
        constexpr int ITERS = 200;
        volatile float sink = 0.0f;

        Neural_Matrix::set_backend(ComputeBackend::CPP);
        auto t0 = Clock::now();
        uint64_t c0 = asm_rdtsc();
        for (int i = 0; i < ITERS; ++i) {
            auto r = A.multiply(B);
            sink += r.raw_data()[0];
        }
        uint64_t c1 = asm_rdtsc();
        auto t1 = Clock::now();
        double cpp_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        Neural_Matrix::set_backend(ComputeBackend::ASM);
        auto t2 = Clock::now();
        uint64_t c2 = asm_rdtsc();
        for (int i = 0; i < ITERS; ++i) {
            auto r = A.multiply(B);
            sink += r.raw_data()[0];
        }
        uint64_t c3 = asm_rdtsc();
        auto t3 = Clock::now();
        double asm_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
        (void)sink;

        print_row("GEMM 128x128x128 (200 iters)", cpp_ms, asm_ms, c1 - c0, c3 - c2);
    }

    // Micro 4: ReLU on 100,352 floats (weight-sized buffer) x 2,000 iters
    {
        Neural_Matrix M_orig(128, 784);
        for (auto& v : M_orig.raw_data()) v = dis(gen);
        constexpr int ITERS = 2000;

        Neural_Matrix M_cpp = M_orig;
        Neural_Matrix::set_backend(ComputeBackend::CPP);
        auto t0 = Clock::now();
        uint64_t c0 = asm_rdtsc();
        for (int i = 0; i < ITERS; ++i) {
            M_cpp.apply_relu();
        }
        uint64_t c1 = asm_rdtsc();
        auto t1 = Clock::now();
        double cpp_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        Neural_Matrix M_asm = M_orig;
        Neural_Matrix::set_backend(ComputeBackend::ASM);
        auto t2 = Clock::now();
        uint64_t c2 = asm_rdtsc();
        for (int i = 0; i < ITERS; ++i) {
            M_asm.apply_relu();
        }
        uint64_t c3 = asm_rdtsc();
        auto t3 = Clock::now();
        double asm_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();

        print_row("ReLU 100,352 floats (2k)", cpp_ms, asm_ms, c1 - c0, c3 - c2);
    }

    // --- Part 2: End-to-End 10,000 MNIST Inference ---
    std::vector<std::vector<float>> test_images, test_labels;
    read_mnist("data/t10k-images.idx3-ubyte", "data/t10k-labels.idx1-ubyte", test_images, test_labels);

    Neural_Network nn({784, 128, 10});
    nn.load_model("data/mnist_model.bin");

    const int N = static_cast<int>(test_images.size());
    std::vector<std::vector<float>> out_cpp(N), out_asm(N);
    int correct_cpp = 0, correct_asm = 0;

    // Warmup
    Neural_Matrix::set_backend(ComputeBackend::CPP);
    (void)nn.forward(test_images[0]);

    auto t0 = Clock::now();
    uint64_t c0 = asm_rdtsc();
    for (int i = 0; i < N; ++i) {
        out_cpp[i] = nn.forward(test_images[i]);
        if (argmax(out_cpp[i]) == argmax(test_labels[i])) ++correct_cpp;
    }
    uint64_t c1 = asm_rdtsc();
    auto t1 = Clock::now();
    double inf_cpp_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    Neural_Matrix::set_backend(ComputeBackend::ASM);
    (void)nn.forward(test_images[0]);

    auto t2 = Clock::now();
    uint64_t c2 = asm_rdtsc();
    for (int i = 0; i < N; ++i) {
        out_asm[i] = nn.forward(test_images[i]);
        if (argmax(out_asm[i]) == argmax(test_labels[i])) ++correct_asm;
    }
    uint64_t c3 = asm_rdtsc();
    auto t3 = Clock::now();
    double inf_asm_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();

    print_row("MNIST Inference (10,000 img)", inf_cpp_ms, inf_asm_ms, c1 - c0, c3 - c2);

    // --- Part 3: End-to-End Training (1,000 forward + backprop steps) ---
    {
        constexpr int STEPS = 1000;
        Neural_Network nn_cpp({784, 128, 10});
        nn_cpp.load_model("data/mnist_model.bin");
        Neural_Network nn_asm({784, 128, 10});
        nn_asm.load_model("data/mnist_model.bin");

        Neural_Matrix::set_backend(ComputeBackend::CPP);
        auto ts0 = Clock::now();
        uint64_t cs0 = asm_rdtsc();
        for (int i = 0; i < STEPS; ++i) {
            (void)nn_cpp.forward(test_images[i]);
            nn_cpp.backpropagate(test_labels[i], 0.001f);
        }
        uint64_t cs1 = asm_rdtsc();
        auto ts1 = Clock::now();
        double tr_cpp_ms = std::chrono::duration<double, std::milli>(ts1 - ts0).count();

        Neural_Matrix::set_backend(ComputeBackend::ASM);
        auto ts2 = Clock::now();
        uint64_t cs2 = asm_rdtsc();
        for (int i = 0; i < STEPS; ++i) {
            (void)nn_asm.forward(test_images[i]);
            nn_asm.backpropagate(test_labels[i], 0.001f);
        }
        uint64_t cs3 = asm_rdtsc();
        auto ts3 = Clock::now();
        double tr_asm_ms = std::chrono::duration<double, std::milli>(ts3 - ts2).count();

        print_row("Train Fwd+Backprop (1k img)", tr_cpp_ms, tr_asm_ms, cs1 - cs0, cs3 - cs2);
    }

    float max_diff_all = 0.0f;
    for (int i = 0; i < N; ++i) {
        max_diff_all = std::max(max_diff_all, max_abs_diff(out_cpp[i], out_asm[i]));
    }

    std::cout << std::string(91, '-') << "\n";
    std::cout << std::fixed << std::setprecision(2);
    std::cout << "MNIST Accuracy (Pure C++)  : " << (100.0 * correct_cpp / N) << "% (" << correct_cpp << "/" << N << ")\n";
    std::cout << "MNIST Accuracy (x86-64 ASM): " << (100.0 * correct_asm / N) << "% (" << correct_asm << "/" << N << ")\n";
    std::cout << "Max Output Difference      : " << std::scientific << std::setprecision(2) << max_diff_all << "\n";
    return 0;
}

static int run_train(int epochs, ComputeBackend backend) {
    Neural_Matrix::set_backend(backend);
    std::cout << "=== MNIST Training (" << epochs << " epochs, "
              << (backend == ComputeBackend::ASM ? "x86-64 AVX2/FMA ASM" : "Pure C++")
              << ") ===\n";

    std::vector<std::vector<float>> inputs, targets;
    read_mnist("data/train-images.idx3-ubyte", "data/train-labels.idx1-ubyte", inputs, targets);
    std::cout << "Loaded " << inputs.size() << " training images.\n";

    Neural_Network nn({784, 128, 10});
    const float lr = 0.001f;

    auto total_start = Clock::now();
    for (int epoch = 0; epoch < epochs; ++epoch) {
        auto ep_start = Clock::now();
        float total_loss = 0.0f;

        for (std::size_t i = 0; i < inputs.size(); ++i) {
            std::vector<float> pred = nn.forward(inputs[i]);
            total_loss += nn.calculate_mse(pred, targets[i]);
            nn.backpropagate(targets[i], lr);
        }

        double ep_sec = std::chrono::duration<double>(Clock::now() - ep_start).count();
        std::cout << "Epoch " << (epoch + 1) << "/" << epochs
                  << " | Mean MSE: " << std::fixed << std::setprecision(6) << (total_loss / inputs.size())
                  << " | Time: " << std::setprecision(2) << ep_sec << " s\n";
    }

    double total_sec = std::chrono::duration<double>(Clock::now() - total_start).count();
    nn.save_model("data/mnist_model_trained.bin");
    std::cout << "Saved model to data/mnist_model_trained.bin (total " << total_sec << " s)\n";
    return 0;
}

static void print_usage(const char* prog) {
    std::cout << "Usage: " << prog << " <mode> [options]\n\n"
              << "Modes:\n"
              << "  verify                     Verify all x86-64 AVX2/FMA kernels against C++\n"
              << "  test [--cpp|--asm]         Evaluate trained model on 10,000 MNIST test images\n"
              << "  bmp [file.bmp] [--cpp]     Predict hand-drawn 28x28 BMP digit(s)\n"
              << "  bench                      Benchmark Pure C++ vs x86-64 AVX2/FMA Assembly\n"
              << "  train [epochs] [--cpp]     Train MLP on 60,000 MNIST images (default 5 epochs)\n";
}

int main(int argc, char** argv) {
    try {
        std::string mode = (argc > 1) ? argv[1] : "bench";
        ComputeBackend backend = ComputeBackend::ASM;
        std::string extra_arg;

        for (int i = 2; i < argc; ++i) {
            std::string arg = argv[i];
            if (arg == "--cpp") {
                backend = ComputeBackend::CPP;
            } else if (arg == "--asm") {
                backend = ComputeBackend::ASM;
            } else if (extra_arg.empty()) {
                extra_arg = arg;
            }
        }

        if (mode == "verify") {
            return run_verify();
        } else if (mode == "test") {
            return run_test(backend);
        } else if (mode == "bmp") {
            return run_bmp(extra_arg, backend);
        } else if (mode == "bench") {
            return run_bench();
        } else if (mode == "train") {
            int epochs = extra_arg.empty() ? 5 : std::stoi(extra_arg);
            return run_train(epochs, backend);
        } else {
            print_usage(argv[0]);
            return (mode == "-h" || mode == "--help") ? 0 : 1;
        }
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
```

### 6.4 `zen5_avx512/src/Neural_Network.hpp`
```cpp
#pragma once

#include <algorithm>
#include <cstddef>
#include <expected>
#include <mdspan>
#include <memory>
#include <new>
#include <span>
#include <string>
#include <vector>

enum class ComputeBackend {
    CPP,
    AVX2,
    AVX512
};

/// @brief 64-byte aligned (cache-line & AVX-512 ZMM aligned) contiguous float buffer.
class AlignedFloatBuffer {
private:
    static constexpr std::size_t kAlign = 64;
    float* ptr_ = nullptr;
    std::size_t size_ = 0;

    static float* allocate_aligned(std::size_t count) {
        if (count == 0) return nullptr;
        std::size_t bytes = ((count * sizeof(float) + kAlign - 1) / kAlign) * kAlign;
        auto* p = static_cast<float*>(::operator new(bytes, std::align_val_t{kAlign}));
        std::fill_n(p, count, 0.0f);
        return p;
    }

    static void deallocate_aligned(float* p) noexcept {
        if (p != nullptr) {
            ::operator delete(p, std::align_val_t{kAlign});
        }
    }

public:
    AlignedFloatBuffer() noexcept = default;

    explicit AlignedFloatBuffer(std::size_t count)
        : ptr_(allocate_aligned(count)), size_(count) {}

    ~AlignedFloatBuffer() noexcept {
        deallocate_aligned(ptr_);
    }

    AlignedFloatBuffer(const AlignedFloatBuffer& other)
        : ptr_(allocate_aligned(other.size_)), size_(other.size_) {
        if (size_ > 0) {
            std::copy_n(other.ptr_, size_, ptr_);
        }
    }

    AlignedFloatBuffer& operator=(const AlignedFloatBuffer& other) {
        if (this == &other) return *this;
        if (size_ != other.size_) {
            float* next = allocate_aligned(other.size_);
            if (other.size_ > 0) {
                std::copy_n(other.ptr_, other.size_, next);
            }
            deallocate_aligned(ptr_);
            ptr_ = next;
            size_ = other.size_;
        } else if (size_ > 0) {
            std::copy_n(other.ptr_, size_, ptr_);
        }
        return *this;
    }

    AlignedFloatBuffer(AlignedFloatBuffer&& other) noexcept
        : ptr_(other.ptr_), size_(other.size_) {
        other.ptr_ = nullptr;
        other.size_ = 0;
    }

    AlignedFloatBuffer& operator=(AlignedFloatBuffer&& other) noexcept {
        if (this == &other) return *this;
        deallocate_aligned(ptr_);
        ptr_ = other.ptr_;
        size_ = other.size_;
        other.ptr_ = nullptr;
        other.size_ = 0;
        return *this;
    }

    void resize(std::size_t new_size) {
        if (new_size == size_) return;
        float* next = allocate_aligned(new_size);
        deallocate_aligned(ptr_);
        ptr_ = next;
        size_ = new_size;
    }

    [[nodiscard]] float* data() noexcept {
        return ptr_ ? std::assume_aligned<kAlign>(ptr_) : nullptr;
    }

    [[nodiscard]] const float* data() const noexcept {
        return ptr_ ? std::assume_aligned<kAlign>(ptr_) : nullptr;
    }

    [[nodiscard]] std::size_t size() const noexcept { return size_; }
    [[nodiscard]] bool empty() const noexcept { return size_ == 0; }

    [[nodiscard]] float& operator[](std::size_t idx) noexcept { return ptr_[idx]; }
    [[nodiscard]] const float& operator[](std::size_t idx) const noexcept { return ptr_[idx]; }

    [[nodiscard]] std::span<float> span() noexcept { return {data(), size_}; }
    [[nodiscard]] std::span<const float> cspan() const noexcept { return {data(), size_}; }

    [[nodiscard]] float* begin() noexcept { return ptr_; }
    [[nodiscard]] float* end() noexcept { return ptr_ + size_; }
    [[nodiscard]] const float* begin() const noexcept { return ptr_; }
    [[nodiscard]] const float* end() const noexcept { return ptr_ + size_; }
};

class Neural_Matrix {
private:
    int rows_ = 0;
    int cols_ = 0;
    AlignedFloatBuffer data_;
    static ComputeBackend s_backend;

    friend class Neural_Network;

public:
    Neural_Matrix() = default;
    Neural_Matrix(int r, int c);

    static void set_backend(ComputeBackend backend) noexcept { s_backend = backend; }
    [[nodiscard]] static ComputeBackend get_backend() noexcept { return s_backend; }

    [[nodiscard]] int get_rows() const noexcept { return rows_; }
    [[nodiscard]] int get_cols() const noexcept { return cols_; }
    [[nodiscard]] std::size_t size() const noexcept { return data_.size(); }

    [[nodiscard]] float* raw_ptr() noexcept { return data_.data(); }
    [[nodiscard]] const float* raw_ptr() const noexcept { return data_.data(); }
    [[nodiscard]] std::span<float> span() noexcept { return data_.span(); }
    [[nodiscard]] std::span<const float> cspan() const noexcept { return data_.cspan(); }

    /// @brief C++23/26 2D mdspan view for bounds-clear matrix indexing in C++ reference paths.
    [[nodiscard]] auto view() noexcept {
        return std::mdspan<float, std::dextents<int, 2>>(data_.data(), rows_, cols_);
    }
    [[nodiscard]] auto cview() const noexcept {
        return std::mdspan<const float, std::dextents<int, 2>>(data_.data(), rows_, cols_);
    }

    void randomize(unsigned int seed = 0);
    void apply_relu();
    void relu_derivative(const Neural_Matrix& pre_act);
    void apply_sigmoid();
    void sigmoid_derivative(const Neural_Matrix& pre_act);
    void multiply_scalar(float scalar);
    void add(const Neural_Matrix& other);
    void subtract(const Neural_Matrix& other);
    void axpy(const Neural_Matrix& other, float alpha);

    /// @brief Zero-allocation in-place destinations
    void multiply_into(const Neural_Matrix& other, Neural_Matrix& out) const;
    void transpose_into(Neural_Matrix& out) const;

    [[nodiscard]] Neural_Matrix transpose() const;
    [[nodiscard]] Neural_Matrix multiply(const Neural_Matrix& other) const;
};

class Neural_Network {
private:
    std::vector<int> topology_;
    std::vector<Neural_Matrix> weights_;
    std::vector<Neural_Matrix> biases_;

    // Pre-allocated 64-byte aligned scratch buffers (zero heap allocation in forward/backprop)
    std::vector<Neural_Matrix> layer_outputs_;
    std::vector<Neural_Matrix> layer_activations_;
    std::vector<Neural_Matrix> error_bufs_;
    std::vector<Neural_Matrix> grad_bufs_;
    std::vector<Neural_Matrix> bias_delta_bufs_;
    std::vector<Neural_Matrix> prev_act_row_bufs_;
    std::vector<Neural_Matrix> delta_bufs_;
    std::vector<Neural_Matrix> weights_t_bufs_;

    void allocate_scratch();

public:
    explicit Neural_Network(std::vector<int> topology);

    /// @brief Zero-allocation forward pass returning a span view of output activations.
    std::span<const float> forward_view(std::span<const float> input);

    /// @brief Convenience overload returning an owning copy.
    [[nodiscard]] std::vector<float> forward(std::span<const float> input);

    /// @brief Const, thread-safe single-image inference using caller-owned scratch buffers.
    void predict_into(std::span<const float> input,
                      AlignedFloatBuffer& buf_a,
                      AlignedFloatBuffer& buf_b,
                      std::span<float> out) const;

    /// @brief Multi-threaded batch inference across Ryzen 9 9950X3D hardware threads (std::jthread).
    [[nodiscard]] std::vector<int> predict_batch_mt(
        const std::vector<std::vector<float>>& images,
        unsigned int num_threads = 0) const;

    /// @brief High-arithmetic-intensity batched GEMM inference (breaks L2 memory wall).
    /// Converts N x 784 GEMVs into (128 x 784) * (784 x B) GEMM tiles (B=32 matches 4x32 ZMM kernel).
    [[nodiscard]] std::vector<int> predict_batch_gemm(
        const std::vector<std::vector<float>>& images,
        int batch_size = 32,
        unsigned int num_threads = 1) const;

    [[nodiscard]] static float calculate_mse(std::span<const float> predicted,
                                             std::span<const float> target);

    /// @brief Zero-allocation backpropagation; uses fused Zen 5 AVX-512 kernels when backend == AVX512.
    void backpropagate(std::span<const float> target, float learning_rate);

    [[nodiscard]] std::expected<void, std::string> save_model(const std::string& filename) const;
    [[nodiscard]] std::expected<void, std::string> load_model(const std::string& filename);

    [[nodiscard]] const std::vector<int>& get_topology() const noexcept { return topology_; }
    [[nodiscard]] const std::vector<Neural_Matrix>& get_weights() const noexcept { return weights_; }
    [[nodiscard]] const std::vector<Neural_Matrix>& get_biases() const noexcept { return biases_; }
};
```

### 6.5 `zen5_avx512/src/Neural_Network.cpp`
```cpp
#include "Neural_Network.hpp"
#include "asm_kernels_avx512.h"
#include "../../src/asm_kernels.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <random>
#include <stdexcept>
#include <thread>

ComputeBackend Neural_Matrix::s_backend = ComputeBackend::AVX512;

Neural_Matrix::Neural_Matrix(int r, int c)
    : rows_(r), cols_(c), data_(static_cast<std::size_t>(r) * static_cast<std::size_t>(c)) {}

void Neural_Matrix::randomize(unsigned int seed) {
    std::mt19937 gen(seed == 0 ? std::random_device{}() : seed);
    std::uniform_real_distribution<float> dis(-1.0f, 1.0f);
    for (float& v : data_) {
        v = dis(gen);
    }
}

void Neural_Matrix::apply_relu() {
    if (s_backend == ComputeBackend::AVX512) {
        asm_relu_avx512_f32(data_.data(), data_.size());
        return;
    }
    if (s_backend == ComputeBackend::AVX2) {
        asm_relu_f32(data_.data(), data_.size());
        return;
    }
    for (float& v : data_) {
        v = std::max(0.0f, v);
    }
}

void Neural_Matrix::relu_derivative(const Neural_Matrix& pre_act) {
    if (data_.size() != pre_act.data_.size()) {
        throw std::runtime_error("ReLU derivative: matrix sizes do not match.");
    }
    if (s_backend == ComputeBackend::AVX512) {
        asm_relu_deriv_avx512_f32(data_.data(), pre_act.data_.data(), data_.size());
        return;
    }
    if (s_backend == ComputeBackend::AVX2) {
        asm_relu_deriv_f32(data_.data(), pre_act.data_.data(), data_.size());
        return;
    }
    for (std::size_t i = 0; i < data_.size(); ++i) {
        if (pre_act.data_[i] <= 0.0f) {
            data_[i] = 0.0f;
        }
    }
}

void Neural_Matrix::apply_sigmoid() {
    for (float& v : data_) {
        const float x = std::clamp(v, -40.0f, 40.0f);
        v = 1.0f / (1.0f + std::exp(-x));
    }
}

void Neural_Matrix::sigmoid_derivative(const Neural_Matrix& pre_act) {
    if (data_.size() != pre_act.data_.size()) {
        throw std::runtime_error("Sigmoid derivative: matrix sizes do not match.");
    }
    for (std::size_t i = 0; i < data_.size(); ++i) {
        const float x = std::clamp(pre_act.data_[i], -40.0f, 40.0f);
        const float sig = 1.0f / (1.0f + std::exp(-x));
        data_[i] *= sig * (1.0f - sig);
    }
}

void Neural_Matrix::multiply_scalar(float scalar) {
    if (s_backend == ComputeBackend::AVX512) {
        asm_vec_scale_avx512_f32(data_.data(), scalar, data_.size());
        return;
    }
    if (s_backend == ComputeBackend::AVX2) {
        asm_vec_scale_f32(data_.data(), scalar, data_.size());
        return;
    }
    for (float& v : data_) {
        v *= scalar;
    }
}

void Neural_Matrix::add(const Neural_Matrix& other) {
    if (rows_ != other.rows_ || cols_ != other.cols_) {
        throw std::runtime_error("Add: matrix dimensions mismatch.");
    }
    if (s_backend == ComputeBackend::AVX512) {
        asm_vec_add_avx512_f32(data_.data(), other.data_.data(), data_.size());
        return;
    }
    if (s_backend == ComputeBackend::AVX2) {
        asm_vec_add_f32(data_.data(), other.data_.data(), data_.size());
        return;
    }
    for (std::size_t i = 0; i < data_.size(); ++i) {
        data_[i] += other.data_[i];
    }
}

void Neural_Matrix::subtract(const Neural_Matrix& other) {
    if (rows_ != other.rows_ || cols_ != other.cols_) {
        throw std::runtime_error("Subtract: matrix dimensions mismatch.");
    }
    if (s_backend == ComputeBackend::AVX512) {
        asm_vec_sub_avx512_f32(data_.data(), other.data_.data(), data_.size());
        return;
    }
    if (s_backend == ComputeBackend::AVX2) {
        asm_vec_sub_f32(data_.data(), other.data_.data(), data_.size());
        return;
    }
    for (std::size_t i = 0; i < data_.size(); ++i) {
        data_[i] -= other.data_[i];
    }
}

void Neural_Matrix::axpy(const Neural_Matrix& other, float alpha) {
    if (rows_ != other.rows_ || cols_ != other.cols_) {
        throw std::runtime_error("AXPY: matrix dimensions mismatch.");
    }
    if (s_backend == ComputeBackend::AVX512) {
        asm_vec_axpy_avx512_f32(data_.data(), other.data_.data(), alpha, data_.size());
        return;
    }
    for (std::size_t i = 0; i < data_.size(); ++i) {
        data_[i] += alpha * other.data_[i];
    }
}

void Neural_Matrix::transpose_into(Neural_Matrix& out) const {
    if (out.rows_ != cols_ || out.cols_ != rows_) {
        throw std::runtime_error("Transpose: destination dimensions mismatch.");
    }
    if (s_backend == ComputeBackend::AVX512) {
        asm_transpose_avx512_f32(data_.data(), out.data_.data(), rows_, cols_);
        return;
    }
    auto src = cview();
    auto dst = out.view();
    for (int i = 0; i < rows_; ++i) {
        for (int j = 0; j < cols_; ++j) {
            dst[j, i] = src[i, j];
        }
    }
}

Neural_Matrix Neural_Matrix::transpose() const {
    Neural_Matrix out(cols_, rows_);
    transpose_into(out);
    return out;
}

void Neural_Matrix::multiply_into(const Neural_Matrix& other, Neural_Matrix& out) const {
    if (cols_ != other.rows_ || out.rows_ != rows_ || out.cols_ != other.cols_) {
        throw std::runtime_error("Multiply: incompatible matrix dimensions.");
    }

    if (s_backend == ComputeBackend::AVX512) {
        asm_matmul_avx512_f32(data_.data(), other.data_.data(), out.data_.data(),
                              rows_, cols_, other.cols_);
        return;
    }
    if (s_backend == ComputeBackend::AVX2) {
        asm_matmul_f32(data_.data(), other.data_.data(), out.data_.data(),
                       rows_, cols_, other.cols_);
        return;
    }

    // C++23/26 reference implementation using std::mdspan
    auto A = cview();
    auto B = other.cview();
    auto C = out.view();
    for (int i = 0; i < rows_; ++i) {
        for (int j = 0; j < other.cols_; ++j) {
            float sum = 0.0f;
            for (int k = 0; k < cols_; ++k) {
                sum += A[i, k] * B[k, j];
            }
            C[i, j] = sum;
        }
    }
}

Neural_Matrix Neural_Matrix::multiply(const Neural_Matrix& other) const {
    Neural_Matrix out(rows_, other.cols_);
    multiply_into(other, out);
    return out;
}

// ============================================================================
// Neural_Network
// ============================================================================

Neural_Network::Neural_Network(std::vector<int> topology)
    : topology_(std::move(topology)) {
    for (std::size_t i = 0; i + 1 < topology_.size(); ++i) {
        Neural_Matrix w(topology_[i + 1], topology_[i]);
        w.randomize();
        weights_.push_back(std::move(w));

        Neural_Matrix b(topology_[i + 1], 1);
        b.randomize();
        biases_.push_back(std::move(b));
    }
    allocate_scratch();
}

void Neural_Network::allocate_scratch() {
    layer_activations_.clear();
    layer_outputs_.clear();
    error_bufs_.clear();
    grad_bufs_.clear();
    bias_delta_bufs_.clear();
    prev_act_row_bufs_.clear();
    delta_bufs_.clear();
    weights_t_bufs_.clear();

    if (topology_.empty()) return;

    layer_activations_.reserve(topology_.size());
    error_bufs_.reserve(topology_.size());
    for (int neurons : topology_) {
        layer_activations_.emplace_back(neurons, 1);
        error_bufs_.emplace_back(neurons, 1);
    }

    const std::size_t num_layers = weights_.size();
    layer_outputs_.reserve(num_layers);
    grad_bufs_.reserve(num_layers);
    bias_delta_bufs_.reserve(num_layers);
    prev_act_row_bufs_.reserve(num_layers);
    delta_bufs_.reserve(num_layers);
    weights_t_bufs_.reserve(num_layers);

    for (std::size_t i = 0; i < num_layers; ++i) {
        const int out_dim = topology_[i + 1];
        const int in_dim = topology_[i];
        layer_outputs_.emplace_back(out_dim, 1);
        grad_bufs_.emplace_back(out_dim, 1);
        bias_delta_bufs_.emplace_back(out_dim, 1);
        prev_act_row_bufs_.emplace_back(1, in_dim);
        delta_bufs_.emplace_back(out_dim, in_dim);
        weights_t_bufs_.emplace_back(in_dim, out_dim);
    }
}

std::span<const float> Neural_Network::forward_view(std::span<const float> input) {
    if (topology_.size() < 2 || input.size() != layer_activations_[0].size()) {
        throw std::runtime_error("forward_view: input size does not match network input layer.");
    }
    std::copy(input.begin(), input.end(), layer_activations_[0].raw_ptr());

    const std::size_t num_layers = weights_.size();
    for (std::size_t i = 0; i < num_layers; ++i) {
        weights_[i].multiply_into(layer_activations_[i], layer_outputs_[i]);
        layer_outputs_[i].add(biases_[i]);

        std::copy_n(layer_outputs_[i].raw_ptr(),
                    layer_outputs_[i].size(),
                    layer_activations_[i + 1].raw_ptr());

        if (i + 1 < num_layers) {
            layer_activations_[i + 1].apply_relu();
        } else {
            layer_activations_[i + 1].apply_sigmoid();
        }
    }

    return layer_activations_.back().cspan();
}

std::vector<float> Neural_Network::forward(std::span<const float> input) {
    auto out = forward_view(input);
    return std::vector<float>(out.begin(), out.end());
}

void Neural_Network::predict_into(std::span<const float> input,
                                  AlignedFloatBuffer& buf_a,
                                  AlignedFloatBuffer& buf_b,
                                  std::span<float> out) const {
    const std::size_t num_layers = weights_.size();
    const ComputeBackend backend = Neural_Matrix::get_backend();

    const float* cur_in = input.data();
    float* cur_out = buf_a.data();

    for (std::size_t i = 0; i < num_layers; ++i) {
        const int M = weights_[i].get_rows();
        const int K = weights_[i].get_cols();
        const float* W = weights_[i].raw_ptr();
        const float* B = biases_[i].raw_ptr();

        if (backend == ComputeBackend::AVX512) {
            asm_matmul_avx512_f32(W, cur_in, cur_out, M, K, 1);
            asm_vec_add_avx512_f32(cur_out, B, static_cast<std::size_t>(M));
            if (i + 1 < num_layers) {
                asm_relu_avx512_f32(cur_out, static_cast<std::size_t>(M));
            } else {
                for (int r = 0; r < M; ++r) {
                    const float x = std::clamp(cur_out[r], -40.0f, 40.0f);
                    cur_out[r] = 1.0f / (1.0f + std::exp(-x));
                }
            }
        } else if (backend == ComputeBackend::AVX2) {
            asm_matmul_f32(W, cur_in, cur_out, M, K, 1);
            asm_vec_add_f32(cur_out, B, static_cast<std::size_t>(M));
            if (i + 1 < num_layers) {
                asm_relu_f32(cur_out, static_cast<std::size_t>(M));
            } else {
                for (int r = 0; r < M; ++r) {
                    const float x = std::clamp(cur_out[r], -40.0f, 40.0f);
                    cur_out[r] = 1.0f / (1.0f + std::exp(-x));
                }
            }
        } else {
            for (int r = 0; r < M; ++r) {
                float sum = B[r];
                const float* w_row = W + static_cast<std::size_t>(r) * K;
                for (int k = 0; k < K; ++k) {
                    sum += w_row[k] * cur_in[k];
                }
                if (i + 1 < num_layers) {
                    cur_out[r] = std::max(0.0f, sum);
                } else {
                    const float x = std::clamp(sum, -40.0f, 40.0f);
                    cur_out[r] = 1.0f / (1.0f + std::exp(-x));
                }
            }
        }

        cur_in = cur_out;
        cur_out = (cur_out == buf_a.data()) ? buf_b.data() : buf_a.data();
    }

    std::copy_n(cur_in, out.size(), out.data());
}

std::vector<int> Neural_Network::predict_batch_mt(
    const std::vector<std::vector<float>>& images,
    unsigned int num_threads) const {
    const std::size_t n = images.size();
    std::vector<int> preds(n, 0);
    if (n == 0) return preds;

    if (num_threads == 0) {
        num_threads = std::max(1u, std::thread::hardware_concurrency());
    }
    num_threads = static_cast<unsigned int>(std::min<std::size_t>(num_threads, n));

    int max_dim = 0;
    for (int d : topology_) max_dim = std::max(max_dim, d);
    const int out_dim = topology_.back();

    {
        std::vector<std::jthread> workers;
        workers.reserve(num_threads);
        const std::size_t chunk = (n + num_threads - 1) / num_threads;

        for (unsigned int t = 0; t < num_threads; ++t) {
            const std::size_t start = t * chunk;
            const std::size_t end = std::min(n, start + chunk);
            if (start >= end) break;

            workers.emplace_back([&, start, end, max_dim, out_dim]() {
                AlignedFloatBuffer buf_a(static_cast<std::size_t>(max_dim));
                AlignedFloatBuffer buf_b(static_cast<std::size_t>(max_dim));
                AlignedFloatBuffer out_buf(static_cast<std::size_t>(out_dim));

                for (std::size_t i = start; i < end; ++i) {
                    predict_into(images[i], buf_a, buf_b, out_buf.span());
                    int best = 0;
                    float best_val = out_buf[0];
                    for (int c = 1; c < out_dim; ++c) {
                        if (out_buf[c] > best_val) {
                            best_val = out_buf[c];
                            best = c;
                        }
                    }
                    preds[i] = best;
                }
            });
        }
    } // std::jthread automatically joins here

    return preds;
}

std::vector<int> Neural_Network::predict_batch_gemm(
    const std::vector<std::vector<float>>& images,
    int batch_size,
    unsigned int num_threads) const {
    const std::size_t n = images.size();
    std::vector<int> preds(n, 0);
    if (n == 0) return preds;

    if (batch_size <= 0) batch_size = 32;
    if (num_threads == 0) {
        num_threads = std::max(1u, std::thread::hardware_concurrency());
    }

    const int in_dim = topology_.front();
    const int out_dim = topology_.back();
    int max_dim = 0;
    for (int d : topology_) max_dim = std::max(max_dim, d);
    const std::size_t num_layers = weights_.size();
    const ComputeBackend backend = Neural_Matrix::get_backend();

    auto run_range = [&](std::size_t start, std::size_t end) {
        AlignedFloatBuffer pack_in(static_cast<std::size_t>(batch_size) * in_dim);
        AlignedFloatBuffer buf_a(static_cast<std::size_t>(max_dim) * batch_size);
        AlignedFloatBuffer buf_b(static_cast<std::size_t>(max_dim) * batch_size);

        for (std::size_t base = start; base < end; base += static_cast<std::size_t>(batch_size)) {
            const int B = static_cast<int>(std::min<std::size_t>(batch_size, end - base));

            // Pack B images into (in_dim x B) column-batched matrix
            if (backend == ComputeBackend::AVX512) {
                for (int b = 0; b < B; ++b) {
                    std::copy_n(images[base + b].data(), in_dim,
                                pack_in.data() + static_cast<std::size_t>(b) * in_dim);
                }
                asm_transpose_avx512_f32(pack_in.data(), buf_a.data(), B, in_dim);
            } else {
                float* dst = buf_a.data();
                for (int b = 0; b < B; ++b) {
                    const float* src = images[base + b].data();
                    for (int k = 0; k < in_dim; ++k) {
                        dst[static_cast<std::size_t>(k) * B + b] = src[k];
                    }
                }
            }

            float* cur_in = buf_a.data();
            float* cur_out = buf_b.data();

            for (std::size_t l = 0; l < num_layers; ++l) {
                const int M = weights_[l].get_rows();
                const int K = weights_[l].get_cols();
                const float* W = weights_[l].raw_ptr();
                const float* bias = biases_[l].raw_ptr();

                if (backend == ComputeBackend::AVX512) {
                    asm_matmul_avx512_f32(W, cur_in, cur_out, M, K, B);
                    if (l + 1 < num_layers) {
                        asm_add_bias_relu_batch_avx512_f32(cur_out, bias, M, B);
                    } else {
                        for (int r = 0; r < M; ++r) {
                            const float br = bias[r];
                            float* row = cur_out + static_cast<std::size_t>(r) * B;
                            for (int b = 0; b < B; ++b) {
                                const float x = std::clamp(row[b] + br, -40.0f, 40.0f);
                                row[b] = 1.0f / (1.0f + std::exp(-x));
                            }
                        }
                    }
                } else if (backend == ComputeBackend::AVX2) {
                    asm_matmul_f32(W, cur_in, cur_out, M, K, B);
                    if (l + 1 < num_layers) {
                        for (int r = 0; r < M; ++r) {
                            const float br = bias[r];
                            float* row = cur_out + static_cast<std::size_t>(r) * B;
                            for (int b = 0; b < B; ++b) {
                                row[b] = std::max(0.0f, row[b] + br);
                            }
                        }
                    } else {
                        for (int r = 0; r < M; ++r) {
                            const float br = bias[r];
                            float* row = cur_out + static_cast<std::size_t>(r) * B;
                            for (int b = 0; b < B; ++b) {
                                const float x = std::clamp(row[b] + br, -40.0f, 40.0f);
                                row[b] = 1.0f / (1.0f + std::exp(-x));
                            }
                        }
                    }
                } else {
                    for (int r = 0; r < M; ++r) {
                        const float* w_row = W + static_cast<std::size_t>(r) * K;
                        float* out_row = cur_out + static_cast<std::size_t>(r) * B;
                        const float br = bias[r];
                        for (int b = 0; b < B; ++b) {
                            float sum = br;
                            for (int k = 0; k < K; ++k) {
                                sum += w_row[k] * cur_in[static_cast<std::size_t>(k) * B + b];
                            }
                            if (l + 1 < num_layers) {
                                out_row[b] = std::max(0.0f, sum);
                            } else {
                                const float x = std::clamp(sum, -40.0f, 40.0f);
                                out_row[b] = 1.0f / (1.0f + std::exp(-x));
                            }
                        }
                    }
                }

                std::swap(cur_in, cur_out);
            }

            // Argmax per image column in cur_in (out_dim x B)
            for (int b = 0; b < B; ++b) {
                int best = 0;
                float best_val = cur_in[b];
                for (int c = 1; c < out_dim; ++c) {
                    const float val = cur_in[static_cast<std::size_t>(c) * B + b];
                    if (val > best_val) {
                        best_val = val;
                        best = c;
                    }
                }
                preds[base + b] = best;
            }
        }
    };

    if (num_threads <= 1) {
        run_range(0, n);
        return preds;
    }

    const std::size_t num_batches = (n + batch_size - 1) / batch_size;
    num_threads = static_cast<unsigned int>(std::min<std::size_t>(num_threads, num_batches));
    const std::size_t batches_per_thread = (num_batches + num_threads - 1) / num_threads;

    {
        std::vector<std::jthread> workers;
        workers.reserve(num_threads);
        for (unsigned int t = 0; t < num_threads; ++t) {
            const std::size_t start = t * batches_per_thread * batch_size;
            const std::size_t end = std::min(n, start + batches_per_thread * batch_size);
            if (start >= end) break;
            workers.emplace_back(run_range, start, end);
        }
    } // std::jthread strictly joins all workers BEFORE returning preds

    return preds;
}

float Neural_Network::calculate_mse(std::span<const float> predicted,
                                    std::span<const float> target) {
    if (predicted.size() != target.size() || predicted.empty()) {
        throw std::runtime_error("MSE calculation: invalid vector sizes.");
    }
    float diff_sq = 0.0f;
    for (std::size_t i = 0; i < predicted.size(); ++i) {
        const float d = predicted[i] - target[i];
        diff_sq += d * d;
    }
    return diff_sq / static_cast<float>(predicted.size());
}

void Neural_Network::backpropagate(std::span<const float> target, float learning_rate) {
    if (topology_.size() < 2 || target.size() != layer_activations_.back().size()) {
        throw std::runtime_error("backpropagate: target size does not match network output layer.");
    }
    const int num_layers = static_cast<int>(weights_.size());
    const ComputeBackend backend = Neural_Matrix::get_backend();

    auto& out_err = error_bufs_[num_layers];
    const auto& pred = layer_activations_[num_layers];
    for (std::size_t i = 0; i < target.size(); ++i) {
        out_err.raw_ptr()[i] = 2.0f * (pred.raw_ptr()[i] - target[i]);
    }

    for (int i = num_layers - 1; i >= 0; --i) {
        Neural_Matrix& grad = grad_bufs_[i];
        std::copy_n(error_bufs_[i + 1].raw_ptr(), grad.size(), grad.raw_ptr());

        if (i < num_layers - 1) {
            grad.relu_derivative(layer_outputs_[i]);
        } else {
            grad.sigmoid_derivative(layer_outputs_[i]);
        }

        if (backend == ComputeBackend::AVX512) {
            // 1. Propagate error using old weights BEFORE in-place weight update (zero transpose!)
            if (i > 0) {
                asm_gemv_t_avx512_f32(weights_[i].raw_ptr(),
                                      grad.raw_ptr(),
                                      error_bufs_[i].raw_ptr(),
                                      weights_[i].get_rows(),
                                      weights_[i].get_cols());
            }
            // 2. Fused bias update: biases[i] += (-lr) * grad
            asm_vec_axpy_avx512_f32(biases_[i].raw_ptr(), grad.raw_ptr(),
                                    -learning_rate, biases_[i].size());
            // 3. Fused single-pass SGD weight update: W += (-lr * grad) * prev_act^T
            asm_fused_sgd_outer_avx512_f32(weights_[i].raw_ptr(),
                                           grad.raw_ptr(),
                                           layer_activations_[i].raw_ptr(),
                                           -learning_rate,
                                           weights_[i].get_rows(),
                                           weights_[i].get_cols());
        } else {
            // Strictly zero-allocation non-fused path (identical algorithm for CPP & AVX2 baselines)
            if (i > 0) {
                weights_[i].transpose_into(weights_t_bufs_[i]);
                weights_t_bufs_[i].multiply_into(grad, error_bufs_[i]);
            }

            std::copy_n(layer_activations_[i].raw_ptr(),
                        layer_activations_[i].size(),
                        prev_act_row_bufs_[i].raw_ptr());
            grad.multiply_into(prev_act_row_bufs_[i], delta_bufs_[i]);
            delta_bufs_[i].multiply_scalar(learning_rate);
            weights_[i].subtract(delta_bufs_[i]);

            std::copy_n(grad.raw_ptr(), grad.size(), bias_delta_bufs_[i].raw_ptr());
            bias_delta_bufs_[i].multiply_scalar(learning_rate);
            biases_[i].subtract(bias_delta_bufs_[i]);
        }
    }
}

std::expected<void, std::string> Neural_Network::save_model(const std::string& filename) const {
    std::ofstream out(filename, std::ios::out | std::ios::binary);
    if (!out.is_open()) {
        return std::unexpected("Save model: could not open " + filename);
    }

    const std::size_t topology_size = topology_.size();
    out.write(reinterpret_cast<const char*>(&topology_size), sizeof(std::size_t));
    out.write(reinterpret_cast<const char*>(topology_.data()),
              static_cast<std::streamsize>(topology_size * sizeof(int)));

    for (std::size_t i = 0; i < weights_.size(); ++i) {
        out.write(reinterpret_cast<const char*>(weights_[i].raw_ptr()),
                  static_cast<std::streamsize>(weights_[i].size() * sizeof(float)));
        out.write(reinterpret_cast<const char*>(biases_[i].raw_ptr()),
                  static_cast<std::streamsize>(biases_[i].size() * sizeof(float)));
    }
    if (!out) {
        return std::unexpected("Save model: write failed for " + filename);
    }
    return {};
}

std::expected<void, std::string> Neural_Network::load_model(const std::string& filename) {
    std::ifstream in(filename, std::ios::in | std::ios::binary);
    if (!in.is_open()) {
        return std::unexpected("Load model: could not open " + filename);
    }

    std::size_t topology_size = 0;
    in.read(reinterpret_cast<char*>(&topology_size), sizeof(std::size_t));
    if (!in || topology_size < 2 || topology_size > 1024) {
        return std::unexpected("Load model: corrupted header in " + filename);
    }

    std::vector<int> new_topology(topology_size);
    in.read(reinterpret_cast<char*>(new_topology.data()),
            static_cast<std::streamsize>(topology_size * sizeof(int)));
    if (!in) {
        return std::unexpected("Load model: truncated topology in " + filename);
    }
    for (int dim : new_topology) {
        if (dim <= 0) {
            return std::unexpected("Load model: invalid non-positive layer dimension in " + filename);
        }
    }

    std::vector<Neural_Matrix> new_weights;
    std::vector<Neural_Matrix> new_biases;
    new_weights.reserve(topology_size - 1);
    new_biases.reserve(topology_size - 1);
    for (std::size_t i = 0; i + 1 < topology_size; ++i) {
        new_weights.emplace_back(new_topology[i + 1], new_topology[i]);
        new_biases.emplace_back(new_topology[i + 1], 1);
    }

    for (std::size_t i = 0; i < new_weights.size(); ++i) {
        in.read(reinterpret_cast<char*>(new_weights[i].raw_ptr()),
                static_cast<std::streamsize>(new_weights[i].size() * sizeof(float)));
        in.read(reinterpret_cast<char*>(new_biases[i].raw_ptr()),
                static_cast<std::streamsize>(new_biases[i].size() * sizeof(float)));
        if (!in) {
            return std::unexpected("Load model: truncated weights/biases in " + filename);
        }
    }

    topology_ = std::move(new_topology);
    weights_ = std::move(new_weights);
    biases_ = std::move(new_biases);
    allocate_scratch();
    return {};
}
```

### 6.6 `zen5_avx512/src/main.cpp`
```cpp
#include "Neural_Network.hpp"
#include "asm_kernels_avx512.h"
#include "../../src/asm_kernels.h"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <fstream>
#include <print>
#include <random>
#include <span>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;
using Clock = std::chrono::high_resolution_clock;

static fs::path resolve_data_dir() {
    if (fs::exists("data/mnist_model.bin")) return "data";
    if (fs::exists("../data/mnist_model.bin")) return "../data";
    if (fs::exists("../../data/mnist_model.bin")) return "../../data";
    return "data";
}

static uint32_t reverse_int(uint32_t i) {
    if (Neural_Matrix::get_backend() == ComputeBackend::AVX512) {
        return asm_bswap32_zen5(i);
    }
    if (Neural_Matrix::get_backend() == ComputeBackend::AVX2) {
        return asm_bswap32(i);
    }
    return std::byteswap(i);
}

static std::expected<std::vector<float>, std::string> load_custom_bmp(const fs::path& filepath) {
    std::ifstream f(filepath, std::ios::binary);
    if (!f) {
        return std::unexpected("BMP file not found: " + filepath.string());
    }

    unsigned char info[54];
    f.read(reinterpret_cast<char*>(info), 54);

    std::vector<float> pixels(784);
    unsigned char rgb[3];
    for (int y = 27; y >= 0; --y) {
        for (int x = 0; x < 28; ++x) {
            f.read(reinterpret_cast<char*>(rgb), 3);
            const float gray = (rgb[0] + rgb[1] + rgb[2]) / 3.0f;
            pixels[y * 28 + x] = 1.0f - (gray / 255.0f);
        }
    }
    return pixels;
}

static std::expected<void, std::string> read_mnist(
    const fs::path& image_path,
    const fs::path& label_path,
    std::vector<std::vector<float>>& images,
    std::vector<std::vector<float>>& labels,
    int max_images = -1) {

    std::ifstream file_images(image_path, std::ios::binary);
    std::ifstream file_labels(label_path, std::ios::binary);
    if (!file_images.is_open() || !file_labels.is_open()) {
        return std::unexpected("MNIST files not found: " + image_path.string());
    }

    uint32_t magic = 0, num_images = 0, n_rows = 0, n_cols = 0;
    file_images.read(reinterpret_cast<char*>(&magic), sizeof(magic));
    file_images.read(reinterpret_cast<char*>(&num_images), sizeof(num_images));
    file_images.read(reinterpret_cast<char*>(&n_rows), sizeof(n_rows));
    file_images.read(reinterpret_cast<char*>(&n_cols), sizeof(n_cols));

    num_images = reverse_int(num_images);
    n_rows = reverse_int(n_rows);
    n_cols = reverse_int(n_cols);

    uint32_t label_magic = 0, label_count = 0;
    file_labels.read(reinterpret_cast<char*>(&label_magic), sizeof(label_magic));
    file_labels.read(reinterpret_cast<char*>(&label_count), sizeof(label_count));

    int count = static_cast<int>(num_images);
    if (max_images > 0 && max_images < count) count = max_images;

    const int img_pixels = static_cast<int>(n_rows * n_cols);
    std::vector<unsigned char> raw_img(img_pixels);
    std::vector<unsigned char> raw_labels(count);
    file_labels.read(reinterpret_cast<char*>(raw_labels.data()), count);

    images.reserve(count);
    labels.reserve(count);
    for (int i = 0; i < count; ++i) {
        file_images.read(reinterpret_cast<char*>(raw_img.data()), img_pixels);
        std::vector<float> img(img_pixels);
        for (int p = 0; p < img_pixels; ++p) {
            img[p] = static_cast<float>(raw_img[p]) / 255.0f;
        }
        images.push_back(std::move(img));

        std::vector<float> lbl(10, 0.0f);
        lbl[raw_labels[i]] = 1.0f;
        labels.push_back(std::move(lbl));
    }
    return {};
}

static int argmax(std::span<const float> v) {
    int best = 0;
    for (std::size_t i = 1; i < v.size(); ++i) {
        if (v[i] > v[best]) best = static_cast<int>(i);
    }
    return best;
}

static float max_abs_diff(std::span<const float> a, std::span<const float> b) {
    float m = 0.0f;
    for (std::size_t i = 0; i < a.size(); ++i) {
        m = std::max(m, std::fabs(a[i] - b[i]));
    }
    return m;
}

static const char* backend_name(ComputeBackend b) {
    switch (b) {
        case ComputeBackend::CPP:    return "C++26 (-O3 -march=znver5)";
        case ComputeBackend::AVX2:   return "x86-64 AVX2/FMA3 ASM (256-bit)";
        case ComputeBackend::AVX512: return "Zen 5 AVX-512 ASM (512-bit)";
    }
    return "Unknown";
}

static int run_verify() {
    std::println("=== Zen 5 AVX-512 + BMI2 Assembly Kernel Verification (C++26) ===\n");

    const int has512 = asm_has_avx512();
    std::println("{:<40} | detected = {} | {}",
                 "asm_has_avx512 (CPUID+XGETBV)", has512, has512 ? "PASS" : "FAIL");
    if (!has512) {
        std::println("ERROR: CPU/OS does not support AVX-512 F/DQ/BW/VL + BMI2.");
        return 1;
    }

    std::mt19937 gen(42);
    std::uniform_real_distribution<float> dis(-2.0f, 2.0f);
    bool all_ok = true;

    auto check = [&](const std::string& name, float diff, float tol = 1e-4f) {
        const bool pass = diff <= tol;
        all_ok = all_ok && pass;
        std::println("{:<40} | max_diff = {:8.2e} | {}",
                     name, diff, pass ? "PASS" : "FAIL");
    };

    // 1. Vector kernels across odd / boundary sizes (1, 7, 15, 16, 17, 31, 33, 103, 784)
    for (int sz : {1, 7, 15, 16, 17, 31, 33, 103, 784}) {
        std::vector<float> a(sz), b(sz);
        for (int i = 0; i < sz; ++i) { a[i] = dis(gen); b[i] = dis(gen); }

        auto run_vec = [&](const char* label, auto cpp_fn, auto asm_fn) {
            auto c = a, s = a;
            cpp_fn(c, b);
            asm_fn(s, b);
            const float d = max_abs_diff(c, s);
            if (sz == 103) check(std::string(label) + " (n=103)", d);
            else if (d > 1e-5f) { all_ok = false; check(std::string(label) + " (n=" + std::to_string(sz) + ")", d); }
        };

        run_vec("asm_vec_add_avx512_f32",
                [](auto& x, const auto& y){ for (size_t i=0;i<x.size();++i) x[i]+=y[i]; },
                [](auto& x, const auto& y){ asm_vec_add_avx512_f32(x.data(), y.data(), x.size()); });

        run_vec("asm_vec_sub_avx512_f32",
                [](auto& x, const auto& y){ for (size_t i=0;i<x.size();++i) x[i]-=y[i]; },
                [](auto& x, const auto& y){ asm_vec_sub_avx512_f32(x.data(), y.data(), x.size()); });

        run_vec("asm_vec_scale_avx512_f32",
                [](auto& x, const auto&){ for (auto& v : x) v *= 0.375f; },
                [](auto& x, const auto&){ asm_vec_scale_avx512_f32(x.data(), 0.375f, x.size()); });

        run_vec("asm_vec_axpy_avx512_f32",
                [](auto& x, const auto& y){ for (size_t i=0;i<x.size();++i) x[i] += -0.05f * y[i]; },
                [](auto& x, const auto& y){ asm_vec_axpy_avx512_f32(x.data(), y.data(), -0.05f, x.size()); });

        run_vec("asm_relu_avx512_f32",
                [](auto& x, const auto&){ for (auto& v : x) v = std::max(0.0f, v); },
                [](auto& x, const auto&){ asm_relu_avx512_f32(x.data(), x.size()); });

        run_vec("asm_relu_deriv_avx512_f32",
                [](auto& x, const auto& y){ for (size_t i=0;i<x.size();++i) if (y[i] <= 0.0f) x[i] = 0.0f; },
                [](auto& x, const auto& y){ asm_relu_deriv_avx512_f32(x.data(), y.data(), x.size()); });
    }

    // 2. GEMV (N == 1) including multiples of 4, non-multiples of 4, and masked K tails
    for (auto [M, K] : std::vector<std::pair<int,int>>{{128, 784}, {10, 128}, {19, 73}, {3, 15}, {7, 37}}) {
        Neural_Matrix A(M, K), B(K, 1);
        for (float& v : A.span()) v = dis(gen);
        for (float& v : B.span()) v = dis(gen);

        Neural_Matrix::set_backend(ComputeBackend::CPP);
        Neural_Matrix C_cpp = A.multiply(B);
        Neural_Matrix::set_backend(ComputeBackend::AVX512);
        Neural_Matrix C_asm = A.multiply(B);

        check("asm_matmul_avx512 GEMV (" + std::to_string(M) + "x" + std::to_string(K) + ")",
              max_abs_diff(C_cpp.cspan(), C_asm.cspan()));
    }

    // 3. Outer Product (K == 1, N > 1)
    for (auto [M, N] : std::vector<std::pair<int,int>>{{128, 784}, {10, 128}, {11, 35}}) {
        Neural_Matrix A(M, 1), B(1, N);
        for (float& v : A.span()) v = dis(gen);
        for (float& v : B.span()) v = dis(gen);

        Neural_Matrix::set_backend(ComputeBackend::CPP);
        Neural_Matrix C_cpp = A.multiply(B);
        Neural_Matrix::set_backend(ComputeBackend::AVX512);
        Neural_Matrix C_asm = A.multiply(B);

        check("asm_matmul_avx512 Outer (" + std::to_string(M) + "x1x" + std::to_string(N) + ")",
              max_abs_diff(C_cpp.cspan(), C_asm.cspan()));
    }

    // 4. Dense GEMM (K > 1, N > 1) testing 4x32, 4x16, 4xtail, 1x16, 1xtail paths
    struct Shape { int M, K, N; };
    for (auto [M, K, N] : std::vector<Shape>{{128, 128, 128}, {19, 29, 53}, {7, 13, 11}, {64, 33, 48}}) {
        Neural_Matrix A(M, K), B(K, N);
        for (float& v : A.span()) v = dis(gen);
        for (float& v : B.span()) v = dis(gen);

        Neural_Matrix::set_backend(ComputeBackend::CPP);
        Neural_Matrix C_cpp = A.multiply(B);
        Neural_Matrix::set_backend(ComputeBackend::AVX512);
        Neural_Matrix C_asm = A.multiply(B);

        check("asm_matmul_avx512 GEMM (" + std::to_string(M) + "x" + std::to_string(K) + "x" + std::to_string(N) + ")",
              max_abs_diff(C_cpp.cspan(), C_asm.cspan()));
    }

    // 5. Transposed GEMV (y = W^T * x)
    for (auto [R, C] : std::vector<std::pair<int,int>>{{10, 128}, {128, 784}, {13, 83}}) {
        Neural_Matrix W(R, C), x(R, 1);
        for (float& v : W.span()) v = dis(gen);
        for (float& v : x.span()) v = dis(gen);

        Neural_Matrix::set_backend(ComputeBackend::CPP);
        Neural_Matrix y_cpp = W.transpose().multiply(x);
        Neural_Matrix y_asm(C, 1);
        asm_gemv_t_avx512_f32(W.raw_ptr(), x.raw_ptr(), y_asm.raw_ptr(), R, C);

        check("asm_gemv_t_avx512 (" + std::to_string(R) + "x" + std::to_string(C) + ")",
              max_abs_diff(y_cpp.cspan(), y_asm.cspan()));
    }

    // 6. Fused SGD outer update: W += (-lr * grad) * act^T
    for (auto [M, N] : std::vector<std::pair<int,int>>{{128, 784}, {11, 37}}) {
        Neural_Matrix W_cpp(M, N), grad(M, 1), act(N, 1);
        for (float& v : W_cpp.span()) v = dis(gen);
        for (float& v : grad.span()) v = dis(gen);
        for (float& v : act.span()) v = dis(gen);
        Neural_Matrix W_asm = W_cpp;

        const float lr = 0.01f;
        for (int i = 0; i < M; ++i) {
            for (int j = 0; j < N; ++j) {
                W_cpp.raw_ptr()[i * N + j] -= lr * grad.raw_ptr()[i] * act.raw_ptr()[j];
            }
        }
        asm_fused_sgd_outer_avx512_f32(W_asm.raw_ptr(), grad.raw_ptr(), act.raw_ptr(), -lr, M, N);
        check("asm_fused_sgd_outer (" + std::to_string(M) + "x" + std::to_string(N) + ")",
              max_abs_diff(W_cpp.cspan(), W_asm.cspan()));
    }

    // 7. 8x8 SIMD block transpose (including rows < 8 and cols < 8 edge cases) + batched bias-add ReLU
    for (auto [R, C] : std::vector<std::pair<int,int>>{{128, 784}, {19, 27}, {5, 7}, {3, 19}}) {
        Neural_Matrix S(R, C);
        for (float& v : S.span()) v = dis(gen);
        Neural_Matrix::set_backend(ComputeBackend::CPP);
        Neural_Matrix T_cpp = S.transpose();
        Neural_Matrix::set_backend(ComputeBackend::AVX512);
        Neural_Matrix T_asm = S.transpose();
        check("asm_transpose_avx512 (" + std::to_string(R) + "x" + std::to_string(C) + ")",
              max_abs_diff(T_cpp.cspan(), T_asm.cspan()), 0.0f);
    }
    {
        Neural_Matrix Z_cpp(128, 35), bias(128, 1);
        for (float& v : Z_cpp.span()) v = dis(gen);
        for (float& v : bias.span()) v = dis(gen);
        Neural_Matrix Z_asm = Z_cpp;
        for (int r = 0; r < 128; ++r) {
            for (int c = 0; c < 35; ++c) {
                Z_cpp.raw_ptr()[r * 35 + c] = std::max(0.0f, Z_cpp.raw_ptr()[r * 35 + c] + bias.raw_ptr()[r]);
            }
        }
        asm_add_bias_relu_batch_avx512_f32(Z_asm.raw_ptr(), bias.raw_ptr(), 128, 35);
        check("asm_add_bias_relu_batch (128x35)", max_abs_diff(Z_cpp.cspan(), Z_asm.cspan()), 1e-6f);
    }

    // 7b. Zero-size / early-return safety checks
    {
        float dummy = 1.0f;
        asm_vec_add_avx512_f32(&dummy, &dummy, 0);
        asm_vec_sub_avx512_f32(&dummy, &dummy, 0);
        asm_vec_scale_avx512_f32(&dummy, 2.0f, 0);
        asm_vec_axpy_avx512_f32(&dummy, &dummy, 2.0f, 0);
        asm_relu_avx512_f32(&dummy, 0);
        asm_relu_deriv_avx512_f32(&dummy, &dummy, 0);
        asm_matmul_avx512_f32(&dummy, &dummy, &dummy, 0, 4, 4);
        asm_gemv_t_avx512_f32(&dummy, &dummy, &dummy, 0, 4);
        asm_fused_sgd_outer_avx512_f32(&dummy, &dummy, &dummy, -0.1f, 0, 4);
        asm_transpose_avx512_f32(&dummy, &dummy, 0, 4);
        asm_add_bias_relu_batch_avx512_f32(&dummy, &dummy, 0, 4);
        check("Zero-size early-return safety (all)", dummy == 1.0f ? 0.0f : 1.0f, 0.0f);
    }

    // 8. End-to-end Fused Backpropagation & Batch-32 GEMM Equivalence (C++ vs Zen 5 AVX-512)
    {
        const fs::path data_dir = resolve_data_dir();
        Neural_Network nn_cpp({784, 128, 10});
        Neural_Network nn_512({784, 128, 10});
        if (!nn_cpp.load_model((data_dir / "mnist_model.bin").string()) ||
            !nn_512.load_model((data_dir / "mnist_model.bin").string())) {
            // Self-contained fallback: sync both networks with deterministic weights
            nn_512 = nn_cpp;
        }

        // Batch-32 GEMM (including partial final batch, 37 samples) vs single-image forward_view
        std::vector<std::vector<float>> batch_imgs(37, std::vector<float>(784));
        for (auto& img : batch_imgs) {
            for (float& v : img) v = std::fabs(dis(gen)) * 0.5f;
        }
        Neural_Matrix::set_backend(ComputeBackend::AVX512);
        auto preds_batch = nn_512.predict_batch_gemm(batch_imgs, 32, 4);
        int batch_mismatch = 0;
        for (std::size_t i = 0; i < batch_imgs.size(); ++i) {
            if (preds_batch[i] != argmax(nn_512.forward_view(batch_imgs[i]))) ++batch_mismatch;
        }
        check("predict_batch_gemm (37 img, 4T)", batch_mismatch == 0 ? 0.0f : 1.0f, 0.0f);

        std::vector<float> tgt(10, 0.0f);
        tgt[3] = 1.0f;

        Neural_Matrix::set_backend(ComputeBackend::CPP);
        (void)nn_cpp.forward_view(batch_imgs[0]);
        nn_cpp.backpropagate(tgt, 0.005f);

        Neural_Matrix::set_backend(ComputeBackend::AVX512);
        (void)nn_512.forward_view(batch_imgs[0]);
        nn_512.backpropagate(tgt, 0.005f);

        float max_w_diff = 0.0f;
        for (std::size_t l = 0; l < nn_cpp.get_weights().size(); ++l) {
            max_w_diff = std::max(max_w_diff,
                max_abs_diff(nn_cpp.get_weights()[l].cspan(), nn_512.get_weights()[l].cspan()));
            max_w_diff = std::max(max_w_diff,
                max_abs_diff(nn_cpp.get_biases()[l].cspan(), nn_512.get_biases()[l].cspan()));
        }
        check("End-to-end Fused Backprop (C++ vs 512)", max_w_diff);
    }

    // 9. Hardware BSWAP & RDTSCP
    const uint32_t sample = 0x12345678u;
    check("asm_bswap32_zen5 (0x12345678)",
          std::byteswap(sample) == asm_bswap32_zen5(sample) ? 0.0f : 1.0f, 0.0f);

    const uint64_t t0 = asm_rdtscp();
    const uint64_t t1 = asm_rdtscp();
    check("asm_rdtscp (serialized monotonic)", t1 >= t0 ? 0.0f : 1.0f, 0.0f);

    std::println("\nOverall Verification: {}", all_ok ? "ALL TESTS PASSED" : "FAILED");
    return all_ok ? 0 : 1;
}

static int run_test(ComputeBackend backend, bool multi_thread) {
    Neural_Matrix::set_backend(backend);
    const fs::path data_dir = resolve_data_dir();

    std::vector<std::vector<float>> test_images, test_labels;
    if (auto res = read_mnist(data_dir / "t10k-images.idx3-ubyte",
                              data_dir / "t10k-labels.idx1-ubyte",
                              test_images, test_labels); !res) {
        std::println(stderr, "Error: {}", res.error());
        return 1;
    }

    Neural_Network nn({784, 128, 10});
    if (auto res = nn.load_model((data_dir / "mnist_model.bin").string()); !res) {
        std::println(stderr, "Error: {}", res.error());
        return 1;
    }

    const int total = static_cast<int>(test_images.size());
    int correct = 0;

    auto t_start = Clock::now();
    uint64_t c_start = asm_rdtscp();

    if (multi_thread) {
        auto preds = nn.predict_batch_gemm(test_images, 32, 0);
        for (int i = 0; i < total; ++i) {
            if (preds[i] == argmax(test_labels[i])) ++correct;
        }
    } else {
        for (int i = 0; i < total; ++i) {
            auto pred = nn.forward_view(test_images[i]);
            if (argmax(pred) == argmax(test_labels[i])) ++correct;
        }
    }

    uint64_t c_end = asm_rdtscp();
    auto t_end = Clock::now();

    const double ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    const double acc = (100.0 * correct) / total;

    std::println("=== MNIST 10,000 Test Evaluation ({}{}) ===",
                 backend_name(backend),
                 multi_thread ? " | Multi-Thread" : " | Single-Thread");
    std::println("Total Images   : {}", total);
    std::println("Correct        : {}", correct);
    std::println("Accuracy       : {:.2f}%", acc);
    std::println("Elapsed Time   : {:.2f} ms ({:.2f} us/image)", ms, ms * 1000.0 / total);
    std::println("Throughput     : {:.0f} images/sec", total / (ms / 1000.0));
    std::println("CPU Cycles     : {} ({} cycles/image)", c_end - c_start, (c_end - c_start) / total);
    return 0;
}

static int run_bmp(const std::string& path, ComputeBackend backend) {
    Neural_Matrix::set_backend(backend);
    const fs::path data_dir = resolve_data_dir();

    Neural_Network nn({784, 128, 10});
    if (auto res = nn.load_model((data_dir / "mnist_model.bin").string()); !res) {
        std::println(stderr, "Error: {}", res.error());
        return 1;
    }

    std::vector<fs::path> files;
    if (!path.empty()) {
        files.emplace_back(path);
    } else {
        for (const char* name : {"1test.bmp", "2test.bmp", "3test.bmp", "5test.bmp",
                                 "6test.bmp", "7test.bmp", "8test.bmp", "9test.bmp"}) {
            files.push_back(data_dir / name);
        }
    }

    std::println("=== Hand-Drawn BMP Digit Recognition ({}) ===", backend_name(backend));
    for (const auto& f : files) {
        auto img = load_custom_bmp(f);
        if (!img) {
            std::println(stderr, "Error: {}", img.error());
            return 1;
        }
        auto pred = nn.forward_view(*img);
        const int digit = argmax(pred);
        std::println("{:<22} -> Predicted: {} (confidence: {:.2f}%)",
                     f.string(), digit, pred[digit] * 100.0f);
    }
    return 0;
}

static int run_bench() {
    const unsigned int hw_threads = std::max(1u, std::thread::hardware_concurrency());
    std::println("======================================================================================================");
    std::println("   ZEN 5 HYBRID BENCHMARK: C++26 (-O3 -march=znver5) vs AVX2 (256-bit) vs Zen 5 AVX-512 (512-bit)");
    std::println("   Hardware Threads Detected: {} | AVX-512F/DQ/BW/VL + BMI2: {}",
                 hw_threads, asm_has_avx512() ? "ENABLED" : "DISABLED");
    std::println("======================================================================================================\n");

    std::mt19937 gen(123);
    std::uniform_real_distribution<float> dis(-1.0f, 1.0f);

    std::println("{:<30} {:>11} {:>11} {:>11} {:>10} {:>10} {:>11}",
                 "Benchmark", "C++26 O3", "AVX2 ASM", "AVX-512", "512/C++", "512/AVX2", "512 Cyc");
    std::println("{}", std::string(100, '-'));

    auto print_row = [](const std::string& label, double cpp_ms, double avx2_ms, double avx512_ms,
                        uint64_t cyc512) {
        std::println("{:<30} {:>8.2f} ms {:>8.2f} ms {:>8.2f} ms {:>9.2f}x {:>9.2f}x {:>9}M",
                     label, cpp_ms, avx2_ms, avx512_ms,
                     cpp_ms / avx512_ms, avx2_ms / avx512_ms, cyc512 / 1'000'000ULL);
    };

    auto time_backend = [](ComputeBackend b, auto&& fn) -> std::pair<double, uint64_t> {
        Neural_Matrix::set_backend(b);
        fn(); // warmup
        auto t0 = Clock::now();
        uint64_t c0 = asm_rdtscp();
        fn();
        uint64_t c1 = asm_rdtscp();
        auto t1 = Clock::now();
        return {std::chrono::duration<double, std::milli>(t1 - t0).count(), c1 - c0};
    };

    // 1. GEMV 128 x 784 (10,000 iters, zero-alloc into pre-allocated output)
    {
        Neural_Matrix W(128, 784), X(784, 1), Y(128, 1);
        for (float& v : W.span()) v = dis(gen);
        for (float& v : X.span()) v = dis(gen);
        volatile float sink = 0.0f;
        auto work = [&]() {
            for (int i = 0; i < 10000; ++i) {
                W.multiply_into(X, Y);
                sink += Y.raw_ptr()[0];
            }
        };
        auto [t_cpp, c_cpp]   = time_backend(ComputeBackend::CPP, work);
        auto [t_avx2, c_avx2] = time_backend(ComputeBackend::AVX2, work);
        auto [t_512, c_512]   = time_backend(ComputeBackend::AVX512, work);
        (void)sink; (void)c_cpp; (void)c_avx2;
        print_row("GEMV 128x784 (10k iters)", t_cpp, t_avx2, t_512, c_512);
    }

    // 2. Outer product 128x1 * 1x784 (10,000 iters, zero-alloc)
    {
        Neural_Matrix G(128, 1), AT(1, 784), D(128, 784);
        for (float& v : G.span()) v = dis(gen);
        for (float& v : AT.span()) v = dis(gen);
        volatile float sink = 0.0f;
        auto work = [&]() {
            for (int i = 0; i < 10000; ++i) {
                G.multiply_into(AT, D);
                sink += D.raw_ptr()[0];
            }
        };
        auto [t_cpp, c_cpp]   = time_backend(ComputeBackend::CPP, work);
        auto [t_avx2, c_avx2] = time_backend(ComputeBackend::AVX2, work);
        auto [t_512, c_512]   = time_backend(ComputeBackend::AVX512, work);
        (void)sink; (void)c_cpp; (void)c_avx2;
        print_row("Outer 128x1 * 1x784 (10k)", t_cpp, t_avx2, t_512, c_512);
    }

    // 3. Dense GEMM 128x128x128 (200 iters, zero-alloc)
    {
        Neural_Matrix A(128, 128), B(128, 128), C(128, 128);
        for (float& v : A.span()) v = dis(gen);
        for (float& v : B.span()) v = dis(gen);
        volatile float sink = 0.0f;
        auto work = [&]() {
            for (int i = 0; i < 200; ++i) {
                A.multiply_into(B, C);
                sink += C.raw_ptr()[0];
            }
        };
        auto [t_cpp, c_cpp]   = time_backend(ComputeBackend::CPP, work);
        auto [t_avx2, c_avx2] = time_backend(ComputeBackend::AVX2, work);
        auto [t_512, c_512]   = time_backend(ComputeBackend::AVX512, work);
        (void)sink; (void)c_cpp; (void)c_avx2;
        print_row("GEMM 128x128x128 (200 iters)", t_cpp, t_avx2, t_512, c_512);
    }

    // 4. ReLU 100,352 floats (2,000 iters)
    {
        Neural_Matrix M_orig(128, 784);
        for (float& v : M_orig.span()) v = dis(gen);
        Neural_Matrix M_buf = M_orig;
        auto work = [&]() {
            for (int i = 0; i < 2000; ++i) {
                M_buf.apply_relu();
            }
        };
        M_buf = M_orig; auto [t_cpp, c_cpp]   = time_backend(ComputeBackend::CPP, work);
        M_buf = M_orig; auto [t_avx2, c_avx2] = time_backend(ComputeBackend::AVX2, work);
        M_buf = M_orig; auto [t_512, c_512]   = time_backend(ComputeBackend::AVX512, work);
        (void)c_cpp; (void)c_avx2;
        print_row("ReLU 100,352 floats (2k)", t_cpp, t_avx2, t_512, c_512);
    }

    // 5. Transpose 128x784 (2,000 iters)
    {
        Neural_Matrix S(128, 784), T(784, 128);
        for (float& v : S.span()) v = dis(gen);
        volatile float sink = 0.0f;
        auto work = [&]() {
            for (int i = 0; i < 2000; ++i) {
                S.transpose_into(T);
                sink += T.raw_ptr()[0];
            }
        };
        auto [t_cpp, c_cpp]   = time_backend(ComputeBackend::CPP, work);
        auto [t_avx2, c_avx2] = time_backend(ComputeBackend::AVX2, work);
        auto [t_512, c_512]   = time_backend(ComputeBackend::AVX512, work);
        (void)sink; (void)c_cpp; (void)c_avx2;
        print_row("Transpose 128x784 (2k iters)", t_cpp, t_avx2, t_512, c_512);
    }

    // 6. End-to-end 10,000 MNIST Inference (Single-Thread + Multi-Thread)
    const fs::path data_dir = resolve_data_dir();
    std::vector<std::vector<float>> test_images, test_labels;
    if (auto res = read_mnist(data_dir / "t10k-images.idx3-ubyte",
                              data_dir / "t10k-labels.idx1-ubyte",
                              test_images, test_labels); !res) {
        std::println(stderr, "Error: {}", res.error());
        return 1;
    }

    Neural_Network nn({784, 128, 10});
    if (auto res = nn.load_model((data_dir / "mnist_model.bin").string()); !res) {
        std::println(stderr, "Error: {}", res.error());
        return 1;
    }

    const int N = static_cast<int>(test_images.size());
    std::vector<std::vector<float>> out_cpp(N), out_avx2(N), out_512(N);
    int corr_cpp = 0, corr_avx2 = 0, corr_512 = 0;

    auto run_inf = [&](ComputeBackend b, std::vector<std::vector<float>>& outs, int& corr) {
        Neural_Matrix::set_backend(b);
        (void)nn.forward_view(test_images[0]); // warmup
        corr = 0;
        auto t0 = Clock::now();
        uint64_t c0 = asm_rdtscp();
        for (int i = 0; i < N; ++i) {
            auto p = nn.forward_view(test_images[i]);
            outs[i].assign(p.begin(), p.end());
            if (argmax(p) == argmax(test_labels[i])) ++corr;
        }
        uint64_t c1 = asm_rdtscp();
        auto t1 = Clock::now();
        return std::pair{std::chrono::duration<double, std::milli>(t1 - t0).count(), c1 - c0};
    };

    auto [inf_cpp, ic_cpp]   = run_inf(ComputeBackend::CPP, out_cpp, corr_cpp);
    auto [inf_avx2, ic_avx2] = run_inf(ComputeBackend::AVX2, out_avx2, corr_avx2);
    auto [inf_512, ic_512]   = run_inf(ComputeBackend::AVX512, out_512, corr_512);
    (void)ic_cpp; (void)ic_avx2;
    print_row("MNIST Inference 10k (1T)", inf_cpp, inf_avx2, inf_512, ic_512);

    // 7. End-to-End Training (1,000 forward + backprop steps, 1T)
    {
        constexpr int STEPS = 1000;
        auto run_tr = [&](ComputeBackend b) {
            Neural_Network nnt({784, 128, 10});
            (void)nnt.load_model((data_dir / "mnist_model.bin").string());
            Neural_Matrix::set_backend(b);
            auto t0 = Clock::now();
            uint64_t c0 = asm_rdtscp();
            for (int i = 0; i < STEPS; ++i) {
                (void)nnt.forward_view(test_images[i]);
                nnt.backpropagate(test_labels[i], 0.001f);
            }
            uint64_t c1 = asm_rdtscp();
            auto t1 = Clock::now();
            return std::pair{std::chrono::duration<double, std::milli>(t1 - t0).count(), c1 - c0};
        };

        auto [tr_cpp, tc_cpp]   = run_tr(ComputeBackend::CPP);
        auto [tr_avx2, tc_avx2] = run_tr(ComputeBackend::AVX2);
        auto [tr_512, tc_512]   = run_tr(ComputeBackend::AVX512);
        (void)tc_cpp; (void)tc_avx2;
        print_row("Train Fwd+Backprop 1k (1T)", tr_cpp, tr_avx2, tr_512, tc_512);
    }

    // 8. Batched GEMM 10,000 MNIST Inference (B=32, 1T & MT — breaks L2 memory wall!)
    int bg_512 = 0, bm_512 = 0;
    {
        auto run_bgemm = [&](ComputeBackend b, unsigned int threads, int& corr_out) {
            Neural_Matrix::set_backend(b);
            (void)nn.predict_batch_gemm(test_images, 32, threads); // warmup
            auto t0 = Clock::now();
            uint64_t c0 = asm_rdtscp();
            auto preds = nn.predict_batch_gemm(test_images, 32, threads);
            uint64_t c1 = asm_rdtscp();
            auto t1 = Clock::now();
            corr_out = 0;
            for (int i = 0; i < N; ++i) {
                if (preds[i] == argmax(test_labels[i])) ++corr_out;
            }
            return std::pair{std::chrono::duration<double, std::milli>(t1 - t0).count(), c1 - c0};
        };

        int bg1 = 0, bg2 = 0;
        auto [b1_cpp, bc1_cpp]   = run_bgemm(ComputeBackend::CPP, 1, bg1);
        auto [b1_avx2, bc1_avx2] = run_bgemm(ComputeBackend::AVX2, 1, bg2);
        auto [b1_512, bc1_512]   = run_bgemm(ComputeBackend::AVX512, 1, bg_512);
        (void)bc1_cpp; (void)bc1_avx2; (void)bg1; (void)bg2;
        print_row("MNIST Batch-32 GEMM 10k (1T)", b1_cpp, b1_avx2, b1_512, bc1_512);

        int bm1 = 0, bm2 = 0;
        auto [bm_cpp, bcm_cpp]   = run_bgemm(ComputeBackend::CPP, hw_threads, bm1);
        auto [bm_avx2, bcm_avx2] = run_bgemm(ComputeBackend::AVX2, hw_threads, bm2);
        auto [bm_512_ms, bcm_512] = run_bgemm(ComputeBackend::AVX512, hw_threads, bm_512);
        (void)bcm_cpp; (void)bcm_avx2; (void)bm1; (void)bm2;
        print_row("MNIST Batch-32 GEMM 10k (" + std::to_string(hw_threads) + "T)",
                  bm_cpp, bm_avx2, bm_512_ms, bcm_512);
    }

    float max_diff_512 = 0.0f;
    for (int i = 0; i < N; ++i) {
        max_diff_512 = std::max(max_diff_512, max_abs_diff(out_cpp[i], out_512[i]));
    }

    std::println("{}", std::string(100, '-'));
    std::println("MNIST Accuracy (C++26)         : {:.2f}% ({}/{})", 100.0 * corr_cpp / N, corr_cpp, N);
    std::println("MNIST Accuracy (AVX2 ASM)      : {:.2f}% ({}/{})", 100.0 * corr_avx2 / N, corr_avx2, N);
    std::println("MNIST Accuracy (Zen 5 AVX-512) : {:.2f}% ({}/{}) | Batch-32 1T: {}/{} | {}T: {}/{}",
                 100.0 * corr_512 / N, corr_512, N, bg_512, N, hw_threads, bm_512, N);
    std::println("Max Output Diff (C++ vs 512)   : {:.2e}", max_diff_512);
    return 0;
}

static int run_train(int epochs, ComputeBackend backend) {
    if (epochs <= 0) {
        std::println(stderr, "Error: epochs must be a positive integer.");
        return 1;
    }
    Neural_Matrix::set_backend(backend);
    const fs::path data_dir = resolve_data_dir();

    std::println("=== MNIST Training ({} epochs, {}) ===", epochs, backend_name(backend));
    std::vector<std::vector<float>> inputs, targets;
    if (auto res = read_mnist(data_dir / "train-images.idx3-ubyte",
                              data_dir / "train-labels.idx1-ubyte",
                              inputs, targets); !res) {
        std::println(stderr, "Error: {}", res.error());
        return 1;
    }
    std::println("Loaded {} training images.", inputs.size());

    Neural_Network nn({784, 128, 10});
    constexpr float lr = 0.001f;

    auto total_start = Clock::now();
    for (int epoch = 0; epoch < epochs; ++epoch) {
        auto ep_start = Clock::now();
        float total_loss = 0.0f;
        for (std::size_t i = 0; i < inputs.size(); ++i) {
            auto pred = nn.forward_view(inputs[i]);
            total_loss += Neural_Network::calculate_mse(pred, targets[i]);
            nn.backpropagate(targets[i], lr);
        }
        const double ep_sec = std::chrono::duration<double>(Clock::now() - ep_start).count();
        std::println("Epoch {}/{} | Mean MSE: {:.6f} | Time: {:.2f} s",
                     epoch + 1, epochs, total_loss / inputs.size(), ep_sec);
    }

    const double total_sec = std::chrono::duration<double>(Clock::now() - total_start).count();
    const fs::path out_path = data_dir / "mnist_model_zen5_trained.bin";
    if (auto res = nn.save_model(out_path.string()); !res) {
        std::println(stderr, "Error: {}", res.error());
        return 1;
    }
    std::println("Saved model to {} (total {:.2f} s)", out_path.string(), total_sec);
    return 0;
}

static void print_usage(const char* prog) {
    std::println("Usage: {} <mode> [options]\n", prog);
    std::println("Modes:");
    std::println("  verify                                Verify all Zen 5 AVX-512 kernels & backprop");
    std::println("  test [--cpp|--avx2|--avx512] [--mt]   Evaluate 10,000 MNIST test images");
    std::println("  bmp [file.bmp] [--cpp|--avx2|--avx512] Predict hand-drawn 28x28 BMP digit(s)");
    std::println("  bench                                 Full 3-way C++26 vs AVX2 vs Zen 5 AVX-512 bench");
    std::println("  train [epochs] [--cpp|--avx2|--avx512] Train MLP on 60,000 MNIST images");
}

int main(int argc, char** argv) {
    try {
        std::string mode = (argc > 1) ? argv[1] : "bench";
        ComputeBackend backend = asm_has_avx512() ? ComputeBackend::AVX512 : ComputeBackend::AVX2;
        bool multi_thread = false;
        std::string extra_arg;

        for (int i = 2; i < argc; ++i) {
            std::string arg = argv[i];
            if (arg == "--cpp") backend = ComputeBackend::CPP;
            else if (arg == "--avx2") backend = ComputeBackend::AVX2;
            else if (arg == "--avx512") backend = ComputeBackend::AVX512;
            else if (arg == "--mt") multi_thread = true;
            else if (extra_arg.empty()) extra_arg = arg;
        }

        if (mode == "verify") return run_verify();
        if (mode == "test") return run_test(backend, multi_thread);
        if (mode == "bmp") return run_bmp(extra_arg, backend);
        if (mode == "bench") return run_bench();
        if (mode == "train") {
            int epochs = extra_arg.empty() ? 5 : std::stoi(extra_arg);
            return run_train(epochs, backend);
        }
        print_usage(argv[0]);
        return (mode == "-h" || mode == "--help") ? 0 : 1;
    } catch (const std::exception& e) {
        std::println(stderr, "Error: {}", e.what());
        return 1;
    }
}
```
