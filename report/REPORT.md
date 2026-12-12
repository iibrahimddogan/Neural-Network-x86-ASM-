# COM3025 – Microprocessors Term Project Report

**Hybrid Neural Network Implementation in C++ and x86-64 Assembly (AVX2/FMA)**

- **University:** Karadeniz Technical University – Department of Computer Engineering
- **Course:** COM3025 – Microprocessors (2026 Fall)
- **Student Name:** İbrahim Doğan
- **Student Number:** 443576
- **Target ISA:** x86-64 (AVX2, FMA3, System V AMD64 ABI)
- **Test Machine:** Intel Core i5-10300H @ 2.50 GHz, Fedora Linux (`g++ -O2`)
- **GitHub Repository:** https://github.com/iibrahimddogan/Neural-Network-x86-ASM-

---

## 1. Project Description

In this project, a Multi-Layer Perceptron (`784 -> 128 [ReLU] -> 10 [Sigmoid]`) for MNIST handwritten digit classification is implemented as a hybrid **C++17 and x86-64 Assembly** program:

- **High-Level Layer (C++17):** `Neural_Network` and `Neural_Matrix` classes, MNIST IDX and 28×28 BMP image loaders, binary model serialization (`data/mnist_model.bin`), CLI (`verify`, `test`, `bmp`, `bench`, `train`), and runtime backend dispatch (`ComputeBackend::CPP` / `ComputeBackend::ASM`).
- **Low-Level Module (`src/kernels_x86_64.S`):** Hand-tuned x86-64 AVX2/FMA3 routines linked via `extern "C"` (`src/asm_kernels.h`):
  - `asm_matmul_f32`: 4-accumulator unrolled AVX2/FMA3 GEMV (`N == 1`, 32 floats/iter) + cache-friendly `i-k-j` GEMM (`N > 1`).
  - `asm_relu_f32` / `asm_relu_deriv_f32`: Branchless 8-wide SIMD ReLU (`vmaxps`) and ReLU derivative (`vcmpps` + `vandps`).
  - `asm_vec_add_f32` / `asm_vec_sub_f32` / `asm_vec_scale_f32`: 8-wide AVX2 vector arithmetic (`vaddps`, `vsubps`, `vbroadcastss` + `vmulps`).
  - `asm_bswap32`: Single-instruction hardware `bswap` for big-endian IDX headers.
  - `asm_rdtsc`: Serialized hardware CPU cycle counter (`lfence + rdtsc`).

---

## 2. Flow Chart

```mermaid
flowchart TD
    S([Start: main.cpp]) --> CLI["Parse CLI Mode & Load Data (C++)<br/>IDX & mnist_model.bin"]
    CLI -->|IDX Header| BSWAP["asm_bswap32 (bswap eax)"]
    CLI --> NN["Neural_Network::forward() / backpropagate()<br/>MLP 784 -> 128 (ReLU) -> 10 (Sigmoid)"]
    NN -->|Timing| RDTSC["asm_rdtsc (lfence + rdtsc)"]
    NN --> DEC{"Backend == ASM?"}
    DEC -->|No - C++| CPP["C++ Reference Loops"]
    DEC -->|Yes - ASM| ASM["x86-64 Assembly Module (kernels_x86_64.S)<br/>asm_matmul_f32 · asm_relu/deriv_f32 · asm_vec_add/sub/scale_f32"]
    CPP --> OUT["Print Results & Metrics (Max diff, Accuracy, Time, Cycles)"]
    ASM --> OUT
    OUT --> E([End])
```

---

## 3. Verification and Performance Results

Tested on **Intel Core i5-10300H @ 2.50 GHz** (`g++ -std=c++17 -O2 -Wall -Wextra`):

- **Unit Verification (`./build/nn_hybrid verify`):** 14 / 14 PASS (`max_diff` between `0.00e+00` and `6.10e-05`)
- **MNIST 10,000 Unseen Test Accuracy (`t10k`):** **95.16%** (`9516/10000`) on both backends, max output difference **`2.68e-06`**

| Benchmark Workload | Pure C++ (`-O2`) | x86-64 ASM | Speedup | C++ Cycles | ASM Cycles |
|---|---:|---:|---:|---:|---:|
| GEMV `128×784` (10,000 iters) | 917.47 ms | 102.50 ms | 8.95x | 2,289 M | 255 M |
| GEMM `128×1 × 1×784` (10,000 iters) | 951.56 ms | 302.54 ms | 3.15x | 2,375 M | 755 M |
| GEMM `128×128×128` (200 iters) | 366.03 ms | 35.84 ms | 10.21x | 913 M | 89 M |
| ReLU `100,352` floats (2,000 iters) | 62.63 ms | 16.83 ms | 3.72x | 156 M | 42 M |
| **MNIST Inference (10,000 images)** | **958.31 ms** | **115.77 ms** | **8.28x** | **2,391 M** | **288 M** |
| Train Fwd+Backprop (1,000 images) | 445.41 ms | 244.49 ms | 1.82x | 1,111 M | 610 M |

---

## 4. Compilation Scripts

### 4.1 `build.sh`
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

### 4.2 `Makefile`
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

### 4.3 `CMakeLists.txt`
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
