# Project Handoff & Agent Context (`Neural-Network-x86-ASM`)

> **Purpose of this file:** Complete technical context so another developer or AI coding agent on any machine can immediately understand both editions in this repository, user preferences, verified benchmarks, and how to regenerate the report.

---

## 1. Course & Assignment Requirements

- **University:** Karadeniz Technical University (KTÜ) – Department of Computer Engineering
- **Course:** COM3025 – Microprocessors (2026 Fall / Güz, %30 English)
- **Student:** İbrahim Doğan (`443576`)
- **GitHub Repo:** `https://github.com/iibrahimddogan/Neural-Network-x86-ASM-` (default branch: `main`)
- **Deliverables:** Short description, flow chart, source codes of both high-level and Assembly parts, and compilation scripts — covering **both** target machines in one unified report.

---

## 2. Dual-Target Repository Layout

Both editions live in the same repository and share `data/` (zero duplication of the ~55 MB MNIST files):

1. **Edition 1 — Portable x86-64 AVX2/FMA3 (Repo Root: `src/`, `build.sh`, `Makefile`, `CMakeLists.txt`)**
   - **Target:** Intel Core i5-10300H (Comet Lake, 4C/8T, AVX2 + FMA3) & GitHub Actions CI (`ubuntu-latest`).
   - **High-Level:** `C++17` (`g++ -std=c++17 -O2 -Wall -Wextra`).
   - **Assembly:** `src/kernels_x86_64.S` (8 routines, 256-bit `ymm`, Intel syntax, System V AMD64 ABI).
   - **Status:** Completely intact; passes `14/14` verify tests and GitHub CI.

2. **Edition 2 — AMD Ryzen 9 9950X3D / Zen 5 Fully Optimized (`zen5_avx512/`)**
   - **Target:** AMD Ryzen 9 9950X3D (Zen 5, 16C/32T, 128 MiB L3, Native 512-bit AVX-512F/DQ/BW/VL + FMA3 + BMI2).
   - **High-Level:** **ISO C++26** (`g++ 16.2.1 -std=c++26 -O3 -march=znver5 -mtune=znver5`), using `std::print`/`std::println`, `std::span`, `std::mdspan`, `std::expected`, `std::byteswap`, `std::jthread`, 64-byte aligned RAII `AlignedFloatBuffer`, and zero-allocation pre-allocated scratch buffers.
   - **Assembly:** `zen5_avx512/src/kernels_x86_64_avx512.S` (14 routines, native 512-bit `zmm`, BMI2 `bzhi` + opmask `k1`/`k2` fault-suppressed tails, 4-row GEMV, single-pass `K == 1` outer product, 4×32 ZMM register-blocked GEMM, fused backprop `asm_gemv_t_avx512_f32` + `asm_fused_sgd_outer_avx512_f32` + `asm_vec_axpy_avx512_f32`, fused `asm_add_bias_relu_batch_avx512_f32`, 8×8 SIMD block transpose, `asm_has_avx512` CPUID+XGETBV probe, `asm_bswap32_zen5`, `asm_rdtscp`).
   - **Links Edition 1 AVX2 module (`../src/kernels_x86_64.S`)** alongside AVX-512 so `nn_zen5 bench` performs a live 3-way comparison (`C++26 -O3 -march=znver5` vs. `256-bit AVX2` vs. `512-bit Zen 5 AVX-512`) on identical silicon.
   - **Status:** Passes `34/34` verify tests (including zero-size edge cases, `rows/cols < 8` transpose, Batch-32 GEMM, and end-to-end fused backprop) across `build.sh`, `Makefile`, and `CMakeLists.txt` with zero warnings.

---

## 3. User Style Preferences (Important!)

- **Communication language:** Turkish.
- **Report language:** English.
- **Report visual style:** Classic **Microsoft Word academic layout** (`Liberation Serif` / Times New Roman, black-and-white grid tables, Draw.io-style monochrome flowchart, Excel steel-blue bar chart, plain bordered `Liberation Mono` code listings, bottom-center page numbers). Do NOT use flashy web-dashboard/AI styling.

---

## 4. Verified Benchmark Summary

- **MNIST 10,000 Unseen Test Accuracy:** **95.16%** (`9516/10000`) identically across every CPU, backend, and thread mode (`max_diff <= 2.68e-06`).
- **Edition 1 (i5-10300H):** MNIST 10k Inference `958.31 ms` (C++ `-O2`) → `115.77 ms` (AVX2, **8.28x**); GEMM 128³ **10.21x**; Train 1k **1.82x**.
- **Edition 1 (9950X3D):** MNIST 10k Inference `346.24 ms` (C++ `-O2`) → `36.91 ms` (AVX2, **9.38x**); GEMV 128×784 **11.68x**.
- **Edition 2 (9950X3D, vs. `C++26 -O3 -march=znver5`):**
  - GEMM 128×128×128: `143.08 ms` → `3.81 ms` (**37.53x vs C++26**, **5.21x vs AVX2**)
  - Outer 128×1 × 1×784: `432.66 ms` → `23.19 ms` (**18.66x vs C++26**, **3.22x vs AVX2**)
  - Train Fwd+Backprop 1k (1T, fused): `84.31 ms` → `4.89 ms` (**17.24x vs C++26**, **3.68x vs AVX2**, **50x vs i5 AVX2**)
  - MNIST Batch-32 GEMM 10k (1T): `374.06 ms` → `10.10 ms` (**37.03x vs C++26**, **7.71x vs AVX2**)
  - MNIST Batch-32 GEMM 10k (32T): `32.76 ms` → **`0.93 ms`** (**35.20x vs 32T C++26**, **1,030.44x vs i5 Pure C++**, **10.75M images/sec**)

---

## 5. Regenerating the Report

```bash
python3 report/generate_report.py
google-chrome --headless=new --disable-gpu --no-pdf-header-footer \
  --print-to-pdf=report/COM3025_Term_Project_Report.pdf \
  "file://$(pwd)/report/report.html"
rm -f report/report.html
```
