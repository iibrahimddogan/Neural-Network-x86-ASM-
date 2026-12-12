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
