# Neural-Network-x86-ASM

A dual-target hybrid **C++ & x86-64 Assembly** neural network framework written from scratch for MNIST handwritten digit classification (`784 -> 128 [ReLU] -> 10 [Sigmoid]`), containing **two complete editions** in one repository sharing the same pre-trained model and MNIST dataset:

1. **Edition 1 — Portable x86-64 AVX2/FMA3 (`src/`):** **C++17 + 256-bit AVX2/FMA3** Assembly targeting widely available x86-64 processors (benchmarked on **Intel Core i5-10300H** and **AMD Ryzen 9 9950X3D**).
2. **Edition 2 — AMD Zen 5 Fully Optimized (`zen5_avx512/`):** **ISO C++26 (`-O3 -march=znver5`) + Native 512-bit AVX-512/FMA3/BMI2** Assembly engineered specifically for **AMD Ryzen 9 9950X3D (Zen 5)** — featuring 64-byte aligned zero-allocation scratch buffers, `std::span` / `std::mdspan` / `std::expected` / `std::print` / `std::jthread`, opmask (`k1`/`k2`) branchless tails, 4-row GEMV, 4×32 ZMM register-blocked GEMM, fused backpropagation kernels, and 32-thread Batch-32 GEMM inference (**>10.7M images/sec**).

## Architecture Overview

```mermaid
flowchart TD
    A["Shared Dataset & Model (data/)<br/>mnist_model.bin · MNIST IDX · 28x28 BMPs"] --> B["Edition 1: Portable (src/)<br/>C++17 (-O2) + 256-bit AVX2/FMA3"]
    A --> C["Edition 2: Zen 5 (zen5_avx512/)<br/>C++26 (-O3 -march=znver5) + 512-bit AVX-512"]
    B --> D["src/kernels_x86_64.S<br/>8 AVX2/FMA3 + BSWAP/RDTSC routines"]
    C --> E["zen5_avx512/src/kernels_x86_64_avx512.S<br/>14 AVX-512/BMI2 + CPUID/RDTSCP routines<br/>4x32 GEMM · Fused Backprop · Batch-32 32T"]
```

## Benchmark Highlights

### Edition 1 — Portable C++17 (`-O2`) vs. x86-64 AVX2/FMA3 ASM

| Benchmark | i5-10300H C++ | i5-10300H AVX2 | i5 Speedup | 9950X3D C++ | 9950X3D AVX2 | 9950X3D Speedup |
|---|---:|---:|---:|---:|---:|---:|
| GEMV `128×784` (10k iters) | 917.47 ms | 102.50 ms | **8.95x** | 339.36 ms | 29.07 ms | **11.68x** |
| GEMM `128×1 × 1×784` (10k) | 951.56 ms | 302.54 ms | **3.15x** | 370.30 ms | 77.84 ms | **4.76x** |
| GEMM `128×128×128` (200) | 366.03 ms | 35.84 ms | **10.21x** | 136.15 ms | 19.00 ms | **7.17x** |
| ReLU `100,352` floats (2k) | 62.63 ms | 16.83 ms | **3.72x** | 36.77 ms | 6.17 ms | **5.96x** |
| **MNIST Inference (10,000 img)** | **958.31 ms** | **115.77 ms** | **8.28x** | **346.24 ms** | **36.91 ms** | **9.38x** |
| Train Fwd+Backprop (1k img) | 445.41 ms | 244.49 ms | **1.82x** | 200.39 ms | 121.83 ms | **1.64x** |

### Edition 2 — AMD Ryzen 9 9950X3D (Zen 5): C++26 (`-O3 -march=znver5`) vs. AVX2 vs. Zen 5 AVX-512

| Benchmark (Ryzen 9 9950X3D) | C++26 `-O3` | AVX2 ASM | Zen 5 AVX-512 | 512 / C++ | 512 / AVX2 | 512 Cycles |
|---|---:|---:|---:|---:|---:|---:|
| GEMV `128×784` (10k iters) | 335.25 ms | 23.13 ms | 22.49 ms | **14.91x** | 1.03x | 96 M |
| Outer `128×1 × 1×784` (10k) | 432.66 ms | 74.61 ms | 23.19 ms | **18.66x** | **3.22x** | 99 M |
| GEMM `128×128×128` (200) | 143.08 ms | 19.87 ms | **3.81 ms** | **37.53x** | **5.21x** | 16 M |
| ReLU `100,352` floats (2k) | 4.02 ms | 4.86 ms | **3.22 ms** | **1.25x** | **1.51x** | 13 M |
| Transpose `128×784` (2k)\* | 449.94 ms | 459.18 ms\* | **37.02 ms** | **12.16x** | **12.40x** | 159 M |
| MNIST Inference 10k (1T) | 339.73 ms | 25.89 ms | **24.75 ms** | **13.73x** | 1.05x | 106 M |
| Train Fwd+Backprop 1k (Fused, 1T) | 84.31 ms | 17.99 ms | **4.89 ms** | **17.24x** | **3.68x** | 21 M |
| **MNIST Batch-32 GEMM 10k (1T)** | **374.06 ms** | **77.84 ms** | **10.10 ms** | **37.03x** | **7.71x** | **43 M** |
| **MNIST Batch-32 GEMM 10k (32T)** | **32.76 ms** | **4.57 ms** | **0.93 ms** | **35.20x** | **4.91x** | **4 M** |

- **MNIST Test Accuracy (`t10k`, 10,000 unseen images):** **95.16%** (`9516/10000`) identically across all CPUs, backends, and thread counts
- **End-to-End Cumulative Speedup (i5-10300H Pure C++ `958.31 ms` → Ryzen 9 9950X3D AVX-512 Batch-32 32T `0.93 ms`):** **1,030.44x** (**10.75M images/sec**)
- *Note (\*):* Edition 1 (`AVX2`) has no standalone Assembly transpose kernel, so the AVX2 column runs the C++26 `mdspan` fallback on `Transpose`.

## Build & Run

### Edition 1 — Portable AVX2 (Any x86-64 CPU with AVX2 + FMA3)
```bash
./build.sh                 # or: make  /  cmake -S . -B build && cmake --build build -j
./build/nn_hybrid verify   # 14/14 kernel verification tests
./build/nn_hybrid test     # 10,000 MNIST test accuracy + cycles
./build/nn_hybrid bmp      # Predict hand-drawn 28x28 BMP digits
./build/nn_hybrid bench    # Pure C++17 (-O2) vs AVX2 benchmark
```

### Edition 2 — AMD Zen 5 Fully Optimized (AVX-512F/DQ/BW/VL + BMI2, GCC 16+ C++26)
```bash
cd zen5_avx512
./build.sh                 # or: make  /  cmake -S . -B build && cmake --build build -j
./build/nn_zen5 verify     # 34/34 kernel + batch + fused backprop verification tests
./build/nn_zen5 test       # 10,000 MNIST test (1-thread Zen 5 AVX-512)
./build/nn_zen5 test --mt  # 10,000 MNIST test (32-thread Batch-32 GEMM)
./build/nn_zen5 bmp        # Predict hand-drawn 28x28 BMP digits
./build/nn_zen5 bench      # 3-way C++26 (-O3 -march=znver5) vs AVX2 vs Zen 5 AVX-512
```

## Project Structure

```text
Neural-Network-x86-ASM/
├── src/                                  # Edition 1: Portable C++17 + 256-bit AVX2/FMA3
│   ├── asm_kernels.h
│   ├── kernels_x86_64.S
│   ├── Neural_Network.h
│   ├── Neural_Network.cpp
│   └── main.cpp
├── zen5_avx512/                          # Edition 2: AMD Zen 5 C++26 + 512-bit AVX-512
│   ├── src/
│   │   ├── asm_kernels_avx512.h
│   │   ├── kernels_x86_64_avx512.S
│   │   ├── Neural_Network.hpp
│   │   ├── Neural_Network.cpp
│   │   └── main.cpp
│   ├── build.sh
│   ├── Makefile
│   └── CMakeLists.txt
├── data/                                 # Shared MNIST IDX files, BMPs & mnist_model.bin
├── report/
│   ├── COM3025_Term_Project_Report.pdf   # Word-style academic report covering both editions
│   ├── REPORT.md
│   └── generate_report.py
├── build.sh / Makefile / CMakeLists.txt  # Edition 1 build scripts
├── HANDOFF.md
└── LICENSE
```

## License

MIT
