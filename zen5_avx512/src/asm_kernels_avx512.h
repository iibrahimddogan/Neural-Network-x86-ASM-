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
