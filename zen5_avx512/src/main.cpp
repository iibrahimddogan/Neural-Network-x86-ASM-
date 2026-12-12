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
