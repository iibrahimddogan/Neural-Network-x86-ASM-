# Project Handoff & Agent Context (`Neural-Network-x86-ASM`)

> **Purpose of this file:** Complete technical context so another developer or AI coding agent on another machine can immediately understand everything built, all user preferences, verification results, and how to continue working without re-deriving anything.

---

## 1. Course & Assignment Requirements

- **University:** Karadeniz Technical University (KTÜ) – Department of Computer Engineering
- **Course:** COM3025 – Microprocessors (2026 Fall / Güz, %30 English)
- **Student:** İbrahim Doğan (`443576`)
- **GitHub Repo:** `https://github.com/iibrahimddogan/Neural-Network-x86-ASM-` (default branch: `main`)
- **Assignment Core Requirement:**
  - Build a **hybrid project** using a **high-level language** (portability, readability, maintainability) plus **hand-tuned Assembly** for small, isolated, performance-critical or hardware-specific modules.
  - Free choice of ISA (user explicitly chose **x86-64 only**).
  - **Report Deliverables (before end of Fall classes):**
    1. Short description
    2. Flow chart (explicitly required by the prompt)
    3. Source codes of both high-level and Assembly parts
    4. Scripts to compile the project

---

## 2. Project Origin & Key Decisions Already Made

1. **Base Project:** Derived from the user's own pure C++ MLP repository (`Neural-Network-cpp`, topology `784 -> 128 [ReLU] -> 10 [Sigmoid]`), combined with the official unseen 10,000-image MNIST test set (`t10k-images.idx3-ubyte`, `t10k-labels.idx1-ubyte`) from their `Neural-Network-CUDA` repository.
2. **ISA & Assembler Choice:**
   - **Target ISA:** `x86-64` with **AVX2 + FMA3** (Linux **System V AMD64 ABI**).
   - **Assembler:** GNU Assembler (`as`, invoked directly via `g++ -c src/kernels_x86_64.S`) using **Intel syntax** (`.intel_syntax noprefix`) — zero external assembler (`nasm`) dependency.
   - **Platform Note for Other PC:** `src/kernels_x86_64.S` uses the **Linux System V AMD64 ABI** (`rdi, rsi, rdx, rcx, r8, r9`, `xmm0..xmm7`, callee-saved `r12..r14`). If continuing on **Windows**, either build/run inside **WSL2 (Linux)** or port the register arguments/shadow space/callee-saved `xmm6..xmm15` to the **Windows x64 ABI**.
3. **Bug Fix Applied During Port:**
   - In the original `Neural-Network-cpp`, `Neural_Network::backpropagate()` had `error = weights_T.multiply(error);` instead of multiplying by `gradients` (after activation derivative). Fixed to `error = weights_T.multiply(gradients);` in `src/Neural_Network.cpp`.
4. **User Style Preferences (Important!):**
   - **Communication language:** Turkish.
   - **Report language:** English.
   - **Report visual style:** Must look like a **classic Microsoft Word academic report** (Times New Roman / `Liberation Serif`, plain black-and-white grid tables, Draw.io-style monochrome flowchart, Excel steel-blue bar chart, plain bordered `Courier New` / `Liberation Mono` code boxes, bottom-center page numbers). **Do NOT** use flashy AI/web-dashboard styling (no KPI cards, no gradients, no dark-mode code header bars, no neon colors).

---

## 3. Repository Structure

```text
Neural-Network-x86-ASM/
├── src/
│   ├── asm_kernels.h              # extern "C" C++ <-> Assembly interface
│   ├── kernels_x86_64.S           # Hand-tuned x86-64 AVX2/FMA3 + hardware ASM routines
│   ├── Neural_Network.h           # Neural_Matrix (CPP/ASM backend switch) & Neural_Network
│   ├── Neural_Network.cpp         # C++17 neural network & scalar C++ reference loops
│   └── main.cpp                   # CLI: verify, test, bmp, bench, train
├── data/
│   ├── mnist_model.bin            # Pre-trained {784, 128, 10} binary model (95.16% on t10k)
│   ├── t10k-images.idx3-ubyte     # 10,000 unseen MNIST test images
│   ├── t10k-labels.idx1-ubyte     # 10,000 unseen MNIST test labels
│   ├── train-images.idx3-ubyte    # 60,000 MNIST training images
│   ├── train-labels.idx1-ubyte    # 60,000 MNIST training labels
│   └── {1,2,3,5,6,7,8,9}test.bmp  # 28x28 hand-drawn test BMP digits
├── report/
│   ├── COM3025_Term_Project_Report.pdf  # 27-page A4 Word-style PDF report (ready to submit)
│   ├── REPORT.md                        # Markdown version of the report
│   └── generate_report.py               # Portable script to regenerate HTML/MD (and PDF via Chrome)
├── .github/workflows/ci.yml       # GitHub Actions CI: build.sh, verify, test, CMake check
├── build.sh                       # Direct g++ build script (executable)
├── Makefile                       # GNU Make targets: all, verify, test, bmp, bench, clean
├── CMakeLists.txt                 # CMake config (CXX + ASM, Release -O2)
├── README.md                      # GitHub documentation
├── HANDOFF.md                     # This handoff file
├── .gitignore                     # Ignores build/, *.o, data/mnist_model_trained.bin, IDE files
└── LICENSE                        # MIT License (2026 Ibrahim Doğan)
```

---

## 4. Assembly Kernels Implemented (`src/kernels_x86_64.S`)

All 256-bit AVX2 routines handle arbitrary unaligned pointers (`vmovups`), include scalar tail loops for non-multiples of 8, end with `vzeroupper`, and mark `.section .note.GNU-stack,"",@progbits`.

| Function | Signature (System V ABI) | Key Instructions & Strategy |
|---|---|---|
| `asm_matmul_f32` | `(const float* A, const float* B, float* C, int M, int K, int N)` | Dual fast path: **`N == 1` (GEMV)** uses 4 independent `ymm` accumulators (32 floats/iter) with `vfmadd231ps` + SIMD horizontal sum (`vextractf128`, `vmovshdup`, `vmovhlps`); **`N > 1` (GEMM)** zeroes `C` and uses cache-friendly `i-k-j` loop with `vbroadcastss` + `vfmadd231ps`. |
| `asm_relu_f32` | `(float* data, size_t n)` | Branchless 8-wide SIMD `vmaxps` against zeroed `ymm0`. |
| `asm_relu_deriv_f32` | `(float* grad, const float* pre_act, size_t n)` | Branchless 8-wide `vcmpps` (`imm8 = 14`, `GT_OQ`) + `vandps`. |
| `asm_vec_add_f32` | `(float* dst, const float* src, size_t n)` | 8-wide `vaddps` + scalar `vaddss` tail. |
| `asm_vec_sub_f32` | `(float* dst, const float* src, size_t n)` | 8-wide `vsubps` + scalar `vsubss` tail. |
| `asm_vec_scale_f32` | `(float* dst, float scalar, size_t n)` | `vbroadcastss` (`xmm0` -> `ymm1`) + `vmulps`; note `n` is in `rsi` since `scalar` uses `xmm0`. |
| `asm_bswap32` | `(uint32_t value)` | Hardware `bswap eax` for big-endian MNIST IDX headers. |
| `asm_rdtsc` | `(void)` | Serialized `lfence` + `rdtsc` returning 64-bit CPU cycles in `rax`. |

---

## 5. Build, Verification & Baseline Results

### Build & Run (Linux x86-64 with AVX2 + FMA3)
```bash
./build.sh                  # or: make  /  cmake -S . -B build && cmake --build build -j
./build/nn_hybrid verify    # Unit-test all 14 ASM kernel checks against C++
./build/nn_hybrid test      # 10,000 MNIST test accuracy + time + CPU cycles (ASM)
./build/nn_hybrid test --cpp
./build/nn_hybrid bmp       # Predict data/*test.bmp
./build/nn_hybrid bench     # Full Pure C++ (-O2) vs x86-64 ASM benchmark table
./build/nn_hybrid train 5   # Train 5 epochs on 60k MNIST -> data/mnist_model_trained.bin
```

### Verified Results (Intel Core i5-10300H @ 2.50 GHz, Fedora Linux, `g++ -std=c++17 -O2`)
- **Kernel Verification (`verify`):** 14/14 PASS (`max_diff` from `0.00e+00` to `6.10e-05`)
- **10,000 MNIST Test Set Accuracy:** Pure C++ **95.16%** (`9516/10000`) = x86-64 ASM **95.16%** (`9516/10000`), max output diff = **`2.68e-06`**
- **Build checks:** `./build.sh`, `Makefile`, and `CMakeLists.txt` all compile with zero warnings.

| Benchmark | Pure C++ (`-O2`) | x86-64 ASM | Speedup | C++ Cycles | ASM Cycles |
|---|---:|---:|---:|---:|---:|
| GEMV `128×784` (10k iters) | 917.47 ms | 102.50 ms | **8.95x** | 2,289 M | 255 M |
| GEMM `128×1 × 1×784` (10k iters) | 951.56 ms | 302.54 ms | **3.15x** | 2,375 M | 755 M |
| GEMM `128×128×128` (200 iters) | 366.03 ms | 35.84 ms | **10.21x** | 913 M | 89 M |
| ReLU `100,352` floats (2k iters) | 62.63 ms | 16.83 ms | **3.72x** | 156 M | 42 M |
| **MNIST Inference (10,000 img)** | **958.31 ms** | **115.77 ms** | **8.28x** | **2,391 M** | **288 M** |
| Train Fwd+Backprop (1k img) | 445.41 ms | 244.49 ms | **1.82x** | 1,111 M | 610 M |

---

## 6. Regenerating the Report After Any Changes

If code or benchmark numbers are updated on the new PC, regenerate the Word-style PDF and Markdown report with:

```bash
python3 report/generate_report.py
google-chrome --headless=new --disable-gpu --no-pdf-header-footer \
  --print-to-pdf=report/COM3025_Term_Project_Report.pdf \
  "file://$(pwd)/report/report.html"
rm -f report/report.html
```

*(Any Chromium/Edge binary with `--headless --print-to-pdf` works identically. Keep `Liberation Serif` / `Times New Roman` Word styling.)*

---

## 7. Potential Next Improvements (Optional)

- Re-run `./build/nn_hybrid bench` on the new PC's CPU if the user wants to compare across CPUs or update report numbers.
- Optimize `Neural_Network::backpropagate()` further (pre-allocate scratch `Neural_Matrix` buffers to avoid per-sample heap allocations and add an AVX2 `asm_transpose_f32` kernel so training speedup jumps well above 1.82x).
- Add a fast AVX2 polynomial/lookup `sigmoid` kernel if desired (currently output layer is only 10 neurons, so sigmoid is negligible in inference).
- If porting to Windows native (outside WSL2), add a Windows x64 ABI variant or macro wrapper in `kernels_x86_64.S`.
