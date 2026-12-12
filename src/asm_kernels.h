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
