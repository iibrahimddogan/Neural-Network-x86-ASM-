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
