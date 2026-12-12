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
