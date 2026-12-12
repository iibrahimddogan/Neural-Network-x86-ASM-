# Neural-Network-x86-ASM

A hybrid **C++17 + x86-64 Assembly (AVX2 + FMA3)** neural network framework written from scratch for MNIST handwritten digit classification.

High-level architecture, dataset I/O, model serialization, and CLI tooling are implemented in portable C++17, while performance-critical linear algebra and hardware-specific primitives are written in hand-tuned x86-64 Assembly (System V AMD64 ABI, Intel syntax).

## Network Architecture

```
Input(784) -> Linear(784 -> 128, ReLU) -> Linear(128 -> 10, Sigmoid)
```

## Hybrid Architecture

```mermaid
flowchart TD
    A["C++17 Application (main.cpp)<br/>CLI · MNIST IDX / BMP Loader · Benchmark"] --> B["Neural_Network (C++17)<br/>forward() · backpropagate() · save/load model"]
    B --> C["Neural_Matrix (C++17)<br/>Memory & Backend Dispatch (CPP / ASM)"]
    C -->|"ComputeBackend::CPP"| D["Scalar C++ Reference Loops<br/>(Baseline for verification & speedup)"]
    C -->|"ComputeBackend::ASM (extern C)"| E["x86-64 Assembly Module (kernels_x86_64.S)<br/>AVX2 + FMA3 · System V AMD64 ABI"]
    E --> F["asm_matmul_f32<br/>4-acc Unrolled GEMV / i-k-j GEMM"]
    E --> G["asm_relu_f32 & asm_relu_deriv_f32<br/>Branchless 8-wide SIMD"]
    E --> H["asm_vec_add / sub / scale_f32<br/>8-wide SIMD Vector Ops"]
    A --> I["Hardware Primitives<br/>asm_bswap32 (BSWAP) · asm_rdtsc (RDTSC)"]
```

## Assembly Kernels (`src/kernels_x86_64.S`)

| Function | Key Instructions | Purpose |
|---|---|---|
| `asm_matmul_f32` | `vfmadd231ps`, `vbroadcastss`, `vextractf128` | 4-accumulator unrolled GEMV (`N == 1`, 32 floats/iter) and cache-friendly `i-k-j` GEMM (`N > 1`) |
| `asm_relu_f32` | `vxorps`, `vmaxps` | Branchless 8-wide SIMD ReLU |
| `asm_relu_deriv_f32` | `vcmpps`, `vandps` | Branchless 8-wide SIMD ReLU derivative |
| `asm_vec_add_f32` | `vaddps` | In-place vector addition (bias add) |
| `asm_vec_sub_f32` | `vsubps` | In-place vector subtraction (SGD update) |
| `asm_vec_scale_f32` | `vbroadcastss`, `vmulps` | In-place scalar multiply (learning rate) |
| `asm_bswap32` | `bswap` | Big-endian to little-endian IDX header conversion |
| `asm_rdtsc` | `lfence`, `rdtsc` | Serialized hardware CPU cycle counter |

## Benchmark Results

Measured on **Intel Core i5-10300H @ 2.50 GHz (Linux x86-64)** comparing `g++ -O2` scalar C++ against hand-tuned x86-64 AVX2/FMA Assembly:

| Benchmark | Pure C++ (`-O2`) | x86-64 ASM | Speedup | C++ Cycles | ASM Cycles |
|---|---:|---:|---:|---:|---:|
| GEMV `128×784` (10k iters) | 917.47 ms | 102.50 ms | **8.95x** | 2289M | 255M |
| GEMM `128×1 × 1×784` (10k iters) | 951.56 ms | 302.54 ms | **3.15x** | 2375M | 755M |
| GEMM `128×128×128` (200 iters) | 366.03 ms | 35.84 ms | **10.21x** | 913M | 89M |
| ReLU `100,352` floats (2k iters) | 62.63 ms | 16.83 ms | **3.72x** | 156M | 42M |
| **MNIST Inference (10,000 images)** | **958.31 ms** | **115.77 ms** | **8.28x** | **2391M** | **288M** |
| Train Fwd+Backprop (1,000 images) | 445.41 ms | 244.49 ms | **1.82x** | 1111M | 610M |

- **MNIST Test Accuracy (`t10k`, 10,000 unseen images):** **95.16%** (`9516/10000`) on both backends
- **Max Absolute Output Difference (C++ vs ASM):** `2.68e-06`

## Requirements

- Linux on **x86-64** CPU with **AVX2** and **FMA3** support
- `g++` (C++17) and GNU `as` (included in binutils)
- Optional: `make` or `cmake >= 3.16`

## Build

```bash
# Option 1: Build script
./build.sh

# Option 2: Make
make

# Option 3: CMake
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

## Run

From the repository root:

```bash
./build/nn_hybrid verify              # Verify all x86-64 ASM kernels against C++
./build/nn_hybrid test                # Evaluate 10,000 MNIST test images (ASM)
./build/nn_hybrid test --cpp          # Evaluate 10,000 MNIST test images (Pure C++)
./build/nn_hybrid bmp                 # Predict hand-drawn 28x28 BMP digits in data/
./build/nn_hybrid bmp data/5test.bmp  # Predict a specific BMP file
./build/nn_hybrid bench               # Run full C++ vs x86-64 ASM benchmark
./build/nn_hybrid train 5             # Train for 5 epochs on 60,000 MNIST images
```

## Project Structure

```
Neural-Network-x86-ASM/
├── src/
│   ├── asm_kernels.h         # extern "C" declarations for x86-64 Assembly routines
│   ├── kernels_x86_64.S      # Hand-tuned AVX2/FMA3 + hardware x86-64 Assembly kernels
│   ├── Neural_Network.h      # Neural_Matrix and Neural_Network declarations
│   ├── Neural_Network.cpp    # C++17 neural network & backend dispatch (CPP / ASM)
│   └── main.cpp              # CLI: verify, test, bmp, bench, train
├── data/
│   ├── mnist_model.bin       # Pre-trained {784, 128, 10} weights
│   ├── t10k-*.idx*-ubyte     # MNIST 10,000 test images & labels
│   ├── train-*.idx*-ubyte    # MNIST 60,000 training images & labels
│   └── *test.bmp             # Sample 28x28 hand-drawn digit BMPs
├── build.sh                  # Direct compile & link script
├── Makefile                  # Make build and test targets
├── CMakeLists.txt            # CMake build configuration (CXX + ASM)
└── LICENSE                   # MIT License
```

## License

MIT
