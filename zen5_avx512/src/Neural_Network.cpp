#include "Neural_Network.hpp"
#include "asm_kernels_avx512.h"
#include "../../src/asm_kernels.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <random>
#include <stdexcept>
#include <thread>

ComputeBackend Neural_Matrix::s_backend = ComputeBackend::AVX512;

Neural_Matrix::Neural_Matrix(int r, int c)
    : rows_(r), cols_(c), data_(static_cast<std::size_t>(r) * static_cast<std::size_t>(c)) {}

void Neural_Matrix::randomize(unsigned int seed) {
    std::mt19937 gen(seed == 0 ? std::random_device{}() : seed);
    std::uniform_real_distribution<float> dis(-1.0f, 1.0f);
    for (float& v : data_) {
        v = dis(gen);
    }
}

void Neural_Matrix::apply_relu() {
    if (s_backend == ComputeBackend::AVX512) {
        asm_relu_avx512_f32(data_.data(), data_.size());
        return;
    }
    if (s_backend == ComputeBackend::AVX2) {
        asm_relu_f32(data_.data(), data_.size());
        return;
    }
    for (float& v : data_) {
        v = std::max(0.0f, v);
    }
}

void Neural_Matrix::relu_derivative(const Neural_Matrix& pre_act) {
    if (data_.size() != pre_act.data_.size()) {
        throw std::runtime_error("ReLU derivative: matrix sizes do not match.");
    }
    if (s_backend == ComputeBackend::AVX512) {
        asm_relu_deriv_avx512_f32(data_.data(), pre_act.data_.data(), data_.size());
        return;
    }
    if (s_backend == ComputeBackend::AVX2) {
        asm_relu_deriv_f32(data_.data(), pre_act.data_.data(), data_.size());
        return;
    }
    for (std::size_t i = 0; i < data_.size(); ++i) {
        if (pre_act.data_[i] <= 0.0f) {
            data_[i] = 0.0f;
        }
    }
}

void Neural_Matrix::apply_sigmoid() {
    for (float& v : data_) {
        const float x = std::clamp(v, -40.0f, 40.0f);
        v = 1.0f / (1.0f + std::exp(-x));
    }
}

void Neural_Matrix::sigmoid_derivative(const Neural_Matrix& pre_act) {
    if (data_.size() != pre_act.data_.size()) {
        throw std::runtime_error("Sigmoid derivative: matrix sizes do not match.");
    }
    for (std::size_t i = 0; i < data_.size(); ++i) {
        const float x = std::clamp(pre_act.data_[i], -40.0f, 40.0f);
        const float sig = 1.0f / (1.0f + std::exp(-x));
        data_[i] *= sig * (1.0f - sig);
    }
}

void Neural_Matrix::multiply_scalar(float scalar) {
    if (s_backend == ComputeBackend::AVX512) {
        asm_vec_scale_avx512_f32(data_.data(), scalar, data_.size());
        return;
    }
    if (s_backend == ComputeBackend::AVX2) {
        asm_vec_scale_f32(data_.data(), scalar, data_.size());
        return;
    }
    for (float& v : data_) {
        v *= scalar;
    }
}

void Neural_Matrix::add(const Neural_Matrix& other) {
    if (rows_ != other.rows_ || cols_ != other.cols_) {
        throw std::runtime_error("Add: matrix dimensions mismatch.");
    }
    if (s_backend == ComputeBackend::AVX512) {
        asm_vec_add_avx512_f32(data_.data(), other.data_.data(), data_.size());
        return;
    }
    if (s_backend == ComputeBackend::AVX2) {
        asm_vec_add_f32(data_.data(), other.data_.data(), data_.size());
        return;
    }
    for (std::size_t i = 0; i < data_.size(); ++i) {
        data_[i] += other.data_[i];
    }
}

void Neural_Matrix::subtract(const Neural_Matrix& other) {
    if (rows_ != other.rows_ || cols_ != other.cols_) {
        throw std::runtime_error("Subtract: matrix dimensions mismatch.");
    }
    if (s_backend == ComputeBackend::AVX512) {
        asm_vec_sub_avx512_f32(data_.data(), other.data_.data(), data_.size());
        return;
    }
    if (s_backend == ComputeBackend::AVX2) {
        asm_vec_sub_f32(data_.data(), other.data_.data(), data_.size());
        return;
    }
    for (std::size_t i = 0; i < data_.size(); ++i) {
        data_[i] -= other.data_[i];
    }
}

void Neural_Matrix::axpy(const Neural_Matrix& other, float alpha) {
    if (rows_ != other.rows_ || cols_ != other.cols_) {
        throw std::runtime_error("AXPY: matrix dimensions mismatch.");
    }
    if (s_backend == ComputeBackend::AVX512) {
        asm_vec_axpy_avx512_f32(data_.data(), other.data_.data(), alpha, data_.size());
        return;
    }
    for (std::size_t i = 0; i < data_.size(); ++i) {
        data_[i] += alpha * other.data_[i];
    }
}

void Neural_Matrix::transpose_into(Neural_Matrix& out) const {
    if (out.rows_ != cols_ || out.cols_ != rows_) {
        throw std::runtime_error("Transpose: destination dimensions mismatch.");
    }
    if (s_backend == ComputeBackend::AVX512) {
        asm_transpose_avx512_f32(data_.data(), out.data_.data(), rows_, cols_);
        return;
    }
    auto src = cview();
    auto dst = out.view();
    for (int i = 0; i < rows_; ++i) {
        for (int j = 0; j < cols_; ++j) {
            dst[j, i] = src[i, j];
        }
    }
}

Neural_Matrix Neural_Matrix::transpose() const {
    Neural_Matrix out(cols_, rows_);
    transpose_into(out);
    return out;
}

void Neural_Matrix::multiply_into(const Neural_Matrix& other, Neural_Matrix& out) const {
    if (cols_ != other.rows_ || out.rows_ != rows_ || out.cols_ != other.cols_) {
        throw std::runtime_error("Multiply: incompatible matrix dimensions.");
    }

    if (s_backend == ComputeBackend::AVX512) {
        asm_matmul_avx512_f32(data_.data(), other.data_.data(), out.data_.data(),
                              rows_, cols_, other.cols_);
        return;
    }
    if (s_backend == ComputeBackend::AVX2) {
        asm_matmul_f32(data_.data(), other.data_.data(), out.data_.data(),
                       rows_, cols_, other.cols_);
        return;
    }

    // C++23/26 reference implementation using std::mdspan
    auto A = cview();
    auto B = other.cview();
    auto C = out.view();
    for (int i = 0; i < rows_; ++i) {
        for (int j = 0; j < other.cols_; ++j) {
            float sum = 0.0f;
            for (int k = 0; k < cols_; ++k) {
                sum += A[i, k] * B[k, j];
            }
            C[i, j] = sum;
        }
    }
}

Neural_Matrix Neural_Matrix::multiply(const Neural_Matrix& other) const {
    Neural_Matrix out(rows_, other.cols_);
    multiply_into(other, out);
    return out;
}

// ============================================================================
// Neural_Network
// ============================================================================

Neural_Network::Neural_Network(std::vector<int> topology)
    : topology_(std::move(topology)) {
    for (std::size_t i = 0; i + 1 < topology_.size(); ++i) {
        Neural_Matrix w(topology_[i + 1], topology_[i]);
        w.randomize();
        weights_.push_back(std::move(w));

        Neural_Matrix b(topology_[i + 1], 1);
        b.randomize();
        biases_.push_back(std::move(b));
    }
    allocate_scratch();
}

void Neural_Network::allocate_scratch() {
    layer_activations_.clear();
    layer_outputs_.clear();
    error_bufs_.clear();
    grad_bufs_.clear();
    bias_delta_bufs_.clear();
    prev_act_row_bufs_.clear();
    delta_bufs_.clear();
    weights_t_bufs_.clear();

    if (topology_.empty()) return;

    layer_activations_.reserve(topology_.size());
    error_bufs_.reserve(topology_.size());
    for (int neurons : topology_) {
        layer_activations_.emplace_back(neurons, 1);
        error_bufs_.emplace_back(neurons, 1);
    }

    const std::size_t num_layers = weights_.size();
    layer_outputs_.reserve(num_layers);
    grad_bufs_.reserve(num_layers);
    bias_delta_bufs_.reserve(num_layers);
    prev_act_row_bufs_.reserve(num_layers);
    delta_bufs_.reserve(num_layers);
    weights_t_bufs_.reserve(num_layers);

    for (std::size_t i = 0; i < num_layers; ++i) {
        const int out_dim = topology_[i + 1];
        const int in_dim = topology_[i];
        layer_outputs_.emplace_back(out_dim, 1);
        grad_bufs_.emplace_back(out_dim, 1);
        bias_delta_bufs_.emplace_back(out_dim, 1);
        prev_act_row_bufs_.emplace_back(1, in_dim);
        delta_bufs_.emplace_back(out_dim, in_dim);
        weights_t_bufs_.emplace_back(in_dim, out_dim);
    }
}

std::span<const float> Neural_Network::forward_view(std::span<const float> input) {
    if (topology_.size() < 2 || input.size() != layer_activations_[0].size()) {
        throw std::runtime_error("forward_view: input size does not match network input layer.");
    }
    std::copy(input.begin(), input.end(), layer_activations_[0].raw_ptr());

    const std::size_t num_layers = weights_.size();
    for (std::size_t i = 0; i < num_layers; ++i) {
        weights_[i].multiply_into(layer_activations_[i], layer_outputs_[i]);
        layer_outputs_[i].add(biases_[i]);

        std::copy_n(layer_outputs_[i].raw_ptr(),
                    layer_outputs_[i].size(),
                    layer_activations_[i + 1].raw_ptr());

        if (i + 1 < num_layers) {
            layer_activations_[i + 1].apply_relu();
        } else {
            layer_activations_[i + 1].apply_sigmoid();
        }
    }

    return layer_activations_.back().cspan();
}

std::vector<float> Neural_Network::forward(std::span<const float> input) {
    auto out = forward_view(input);
    return std::vector<float>(out.begin(), out.end());
}

void Neural_Network::predict_into(std::span<const float> input,
                                  AlignedFloatBuffer& buf_a,
                                  AlignedFloatBuffer& buf_b,
                                  std::span<float> out) const {
    const std::size_t num_layers = weights_.size();
    const ComputeBackend backend = Neural_Matrix::get_backend();

    const float* cur_in = input.data();
    float* cur_out = buf_a.data();

    for (std::size_t i = 0; i < num_layers; ++i) {
        const int M = weights_[i].get_rows();
        const int K = weights_[i].get_cols();
        const float* W = weights_[i].raw_ptr();
        const float* B = biases_[i].raw_ptr();

        if (backend == ComputeBackend::AVX512) {
            asm_matmul_avx512_f32(W, cur_in, cur_out, M, K, 1);
            asm_vec_add_avx512_f32(cur_out, B, static_cast<std::size_t>(M));
            if (i + 1 < num_layers) {
                asm_relu_avx512_f32(cur_out, static_cast<std::size_t>(M));
            } else {
                for (int r = 0; r < M; ++r) {
                    const float x = std::clamp(cur_out[r], -40.0f, 40.0f);
                    cur_out[r] = 1.0f / (1.0f + std::exp(-x));
                }
            }
        } else if (backend == ComputeBackend::AVX2) {
            asm_matmul_f32(W, cur_in, cur_out, M, K, 1);
            asm_vec_add_f32(cur_out, B, static_cast<std::size_t>(M));
            if (i + 1 < num_layers) {
                asm_relu_f32(cur_out, static_cast<std::size_t>(M));
            } else {
                for (int r = 0; r < M; ++r) {
                    const float x = std::clamp(cur_out[r], -40.0f, 40.0f);
                    cur_out[r] = 1.0f / (1.0f + std::exp(-x));
                }
            }
        } else {
            for (int r = 0; r < M; ++r) {
                float sum = B[r];
                const float* w_row = W + static_cast<std::size_t>(r) * K;
                for (int k = 0; k < K; ++k) {
                    sum += w_row[k] * cur_in[k];
                }
                if (i + 1 < num_layers) {
                    cur_out[r] = std::max(0.0f, sum);
                } else {
                    const float x = std::clamp(sum, -40.0f, 40.0f);
                    cur_out[r] = 1.0f / (1.0f + std::exp(-x));
                }
            }
        }

        cur_in = cur_out;
        cur_out = (cur_out == buf_a.data()) ? buf_b.data() : buf_a.data();
    }

    std::copy_n(cur_in, out.size(), out.data());
}

std::vector<int> Neural_Network::predict_batch_mt(
    const std::vector<std::vector<float>>& images,
    unsigned int num_threads) const {
    const std::size_t n = images.size();
    std::vector<int> preds(n, 0);
    if (n == 0) return preds;

    if (num_threads == 0) {
        num_threads = std::max(1u, std::thread::hardware_concurrency());
    }
    num_threads = static_cast<unsigned int>(std::min<std::size_t>(num_threads, n));

    int max_dim = 0;
    for (int d : topology_) max_dim = std::max(max_dim, d);
    const int out_dim = topology_.back();

    {
        std::vector<std::jthread> workers;
        workers.reserve(num_threads);
        const std::size_t chunk = (n + num_threads - 1) / num_threads;

        for (unsigned int t = 0; t < num_threads; ++t) {
            const std::size_t start = t * chunk;
            const std::size_t end = std::min(n, start + chunk);
            if (start >= end) break;

            workers.emplace_back([&, start, end, max_dim, out_dim]() {
                AlignedFloatBuffer buf_a(static_cast<std::size_t>(max_dim));
                AlignedFloatBuffer buf_b(static_cast<std::size_t>(max_dim));
                AlignedFloatBuffer out_buf(static_cast<std::size_t>(out_dim));

                for (std::size_t i = start; i < end; ++i) {
                    predict_into(images[i], buf_a, buf_b, out_buf.span());
                    int best = 0;
                    float best_val = out_buf[0];
                    for (int c = 1; c < out_dim; ++c) {
                        if (out_buf[c] > best_val) {
                            best_val = out_buf[c];
                            best = c;
                        }
                    }
                    preds[i] = best;
                }
            });
        }
    } // std::jthread automatically joins here

    return preds;
}

std::vector<int> Neural_Network::predict_batch_gemm(
    const std::vector<std::vector<float>>& images,
    int batch_size,
    unsigned int num_threads) const {
    const std::size_t n = images.size();
    std::vector<int> preds(n, 0);
    if (n == 0) return preds;

    if (batch_size <= 0) batch_size = 32;
    if (num_threads == 0) {
        num_threads = std::max(1u, std::thread::hardware_concurrency());
    }

    const int in_dim = topology_.front();
    const int out_dim = topology_.back();
    int max_dim = 0;
    for (int d : topology_) max_dim = std::max(max_dim, d);
    const std::size_t num_layers = weights_.size();
    const ComputeBackend backend = Neural_Matrix::get_backend();

    auto run_range = [&](std::size_t start, std::size_t end) {
        AlignedFloatBuffer pack_in(static_cast<std::size_t>(batch_size) * in_dim);
        AlignedFloatBuffer buf_a(static_cast<std::size_t>(max_dim) * batch_size);
        AlignedFloatBuffer buf_b(static_cast<std::size_t>(max_dim) * batch_size);

        for (std::size_t base = start; base < end; base += static_cast<std::size_t>(batch_size)) {
            const int B = static_cast<int>(std::min<std::size_t>(batch_size, end - base));

            // Pack B images into (in_dim x B) column-batched matrix
            if (backend == ComputeBackend::AVX512) {
                for (int b = 0; b < B; ++b) {
                    std::copy_n(images[base + b].data(), in_dim,
                                pack_in.data() + static_cast<std::size_t>(b) * in_dim);
                }
                asm_transpose_avx512_f32(pack_in.data(), buf_a.data(), B, in_dim);
            } else {
                float* dst = buf_a.data();
                for (int b = 0; b < B; ++b) {
                    const float* src = images[base + b].data();
                    for (int k = 0; k < in_dim; ++k) {
                        dst[static_cast<std::size_t>(k) * B + b] = src[k];
                    }
                }
            }

            float* cur_in = buf_a.data();
            float* cur_out = buf_b.data();

            for (std::size_t l = 0; l < num_layers; ++l) {
                const int M = weights_[l].get_rows();
                const int K = weights_[l].get_cols();
                const float* W = weights_[l].raw_ptr();
                const float* bias = biases_[l].raw_ptr();

                if (backend == ComputeBackend::AVX512) {
                    asm_matmul_avx512_f32(W, cur_in, cur_out, M, K, B);
                    if (l + 1 < num_layers) {
                        asm_add_bias_relu_batch_avx512_f32(cur_out, bias, M, B);
                    } else {
                        for (int r = 0; r < M; ++r) {
                            const float br = bias[r];
                            float* row = cur_out + static_cast<std::size_t>(r) * B;
                            for (int b = 0; b < B; ++b) {
                                const float x = std::clamp(row[b] + br, -40.0f, 40.0f);
                                row[b] = 1.0f / (1.0f + std::exp(-x));
                            }
                        }
                    }
                } else if (backend == ComputeBackend::AVX2) {
                    asm_matmul_f32(W, cur_in, cur_out, M, K, B);
                    if (l + 1 < num_layers) {
                        for (int r = 0; r < M; ++r) {
                            const float br = bias[r];
                            float* row = cur_out + static_cast<std::size_t>(r) * B;
                            for (int b = 0; b < B; ++b) {
                                row[b] = std::max(0.0f, row[b] + br);
                            }
                        }
                    } else {
                        for (int r = 0; r < M; ++r) {
                            const float br = bias[r];
                            float* row = cur_out + static_cast<std::size_t>(r) * B;
                            for (int b = 0; b < B; ++b) {
                                const float x = std::clamp(row[b] + br, -40.0f, 40.0f);
                                row[b] = 1.0f / (1.0f + std::exp(-x));
                            }
                        }
                    }
                } else {
                    for (int r = 0; r < M; ++r) {
                        const float* w_row = W + static_cast<std::size_t>(r) * K;
                        float* out_row = cur_out + static_cast<std::size_t>(r) * B;
                        const float br = bias[r];
                        for (int b = 0; b < B; ++b) {
                            float sum = br;
                            for (int k = 0; k < K; ++k) {
                                sum += w_row[k] * cur_in[static_cast<std::size_t>(k) * B + b];
                            }
                            if (l + 1 < num_layers) {
                                out_row[b] = std::max(0.0f, sum);
                            } else {
                                const float x = std::clamp(sum, -40.0f, 40.0f);
                                out_row[b] = 1.0f / (1.0f + std::exp(-x));
                            }
                        }
                    }
                }

                std::swap(cur_in, cur_out);
            }

            // Argmax per image column in cur_in (out_dim x B)
            for (int b = 0; b < B; ++b) {
                int best = 0;
                float best_val = cur_in[b];
                for (int c = 1; c < out_dim; ++c) {
                    const float val = cur_in[static_cast<std::size_t>(c) * B + b];
                    if (val > best_val) {
                        best_val = val;
                        best = c;
                    }
                }
                preds[base + b] = best;
            }
        }
    };

    if (num_threads <= 1) {
        run_range(0, n);
        return preds;
    }

    const std::size_t num_batches = (n + batch_size - 1) / batch_size;
    num_threads = static_cast<unsigned int>(std::min<std::size_t>(num_threads, num_batches));
    const std::size_t batches_per_thread = (num_batches + num_threads - 1) / num_threads;

    {
        std::vector<std::jthread> workers;
        workers.reserve(num_threads);
        for (unsigned int t = 0; t < num_threads; ++t) {
            const std::size_t start = t * batches_per_thread * batch_size;
            const std::size_t end = std::min(n, start + batches_per_thread * batch_size);
            if (start >= end) break;
            workers.emplace_back(run_range, start, end);
        }
    } // std::jthread strictly joins all workers BEFORE returning preds

    return preds;
}

float Neural_Network::calculate_mse(std::span<const float> predicted,
                                    std::span<const float> target) {
    if (predicted.size() != target.size() || predicted.empty()) {
        throw std::runtime_error("MSE calculation: invalid vector sizes.");
    }
    float diff_sq = 0.0f;
    for (std::size_t i = 0; i < predicted.size(); ++i) {
        const float d = predicted[i] - target[i];
        diff_sq += d * d;
    }
    return diff_sq / static_cast<float>(predicted.size());
}

void Neural_Network::backpropagate(std::span<const float> target, float learning_rate) {
    if (topology_.size() < 2 || target.size() != layer_activations_.back().size()) {
        throw std::runtime_error("backpropagate: target size does not match network output layer.");
    }
    const int num_layers = static_cast<int>(weights_.size());
    const ComputeBackend backend = Neural_Matrix::get_backend();

    auto& out_err = error_bufs_[num_layers];
    const auto& pred = layer_activations_[num_layers];
    for (std::size_t i = 0; i < target.size(); ++i) {
        out_err.raw_ptr()[i] = 2.0f * (pred.raw_ptr()[i] - target[i]);
    }

    for (int i = num_layers - 1; i >= 0; --i) {
        Neural_Matrix& grad = grad_bufs_[i];
        std::copy_n(error_bufs_[i + 1].raw_ptr(), grad.size(), grad.raw_ptr());

        if (i < num_layers - 1) {
            grad.relu_derivative(layer_outputs_[i]);
        } else {
            grad.sigmoid_derivative(layer_outputs_[i]);
        }

        if (backend == ComputeBackend::AVX512) {
            // 1. Propagate error using old weights BEFORE in-place weight update (zero transpose!)
            if (i > 0) {
                asm_gemv_t_avx512_f32(weights_[i].raw_ptr(),
                                      grad.raw_ptr(),
                                      error_bufs_[i].raw_ptr(),
                                      weights_[i].get_rows(),
                                      weights_[i].get_cols());
            }
            // 2. Fused bias update: biases[i] += (-lr) * grad
            asm_vec_axpy_avx512_f32(biases_[i].raw_ptr(), grad.raw_ptr(),
                                    -learning_rate, biases_[i].size());
            // 3. Fused single-pass SGD weight update: W += (-lr * grad) * prev_act^T
            asm_fused_sgd_outer_avx512_f32(weights_[i].raw_ptr(),
                                           grad.raw_ptr(),
                                           layer_activations_[i].raw_ptr(),
                                           -learning_rate,
                                           weights_[i].get_rows(),
                                           weights_[i].get_cols());
        } else {
            // Strictly zero-allocation non-fused path (identical algorithm for CPP & AVX2 baselines)
            if (i > 0) {
                weights_[i].transpose_into(weights_t_bufs_[i]);
                weights_t_bufs_[i].multiply_into(grad, error_bufs_[i]);
            }

            std::copy_n(layer_activations_[i].raw_ptr(),
                        layer_activations_[i].size(),
                        prev_act_row_bufs_[i].raw_ptr());
            grad.multiply_into(prev_act_row_bufs_[i], delta_bufs_[i]);
            delta_bufs_[i].multiply_scalar(learning_rate);
            weights_[i].subtract(delta_bufs_[i]);

            std::copy_n(grad.raw_ptr(), grad.size(), bias_delta_bufs_[i].raw_ptr());
            bias_delta_bufs_[i].multiply_scalar(learning_rate);
            biases_[i].subtract(bias_delta_bufs_[i]);
        }
    }
}

std::expected<void, std::string> Neural_Network::save_model(const std::string& filename) const {
    std::ofstream out(filename, std::ios::out | std::ios::binary);
    if (!out.is_open()) {
        return std::unexpected("Save model: could not open " + filename);
    }

    const std::size_t topology_size = topology_.size();
    out.write(reinterpret_cast<const char*>(&topology_size), sizeof(std::size_t));
    out.write(reinterpret_cast<const char*>(topology_.data()),
              static_cast<std::streamsize>(topology_size * sizeof(int)));

    for (std::size_t i = 0; i < weights_.size(); ++i) {
        out.write(reinterpret_cast<const char*>(weights_[i].raw_ptr()),
                  static_cast<std::streamsize>(weights_[i].size() * sizeof(float)));
        out.write(reinterpret_cast<const char*>(biases_[i].raw_ptr()),
                  static_cast<std::streamsize>(biases_[i].size() * sizeof(float)));
    }
    if (!out) {
        return std::unexpected("Save model: write failed for " + filename);
    }
    return {};
}

std::expected<void, std::string> Neural_Network::load_model(const std::string& filename) {
    std::ifstream in(filename, std::ios::in | std::ios::binary);
    if (!in.is_open()) {
        return std::unexpected("Load model: could not open " + filename);
    }

    std::size_t topology_size = 0;
    in.read(reinterpret_cast<char*>(&topology_size), sizeof(std::size_t));
    if (!in || topology_size < 2 || topology_size > 1024) {
        return std::unexpected("Load model: corrupted header in " + filename);
    }

    std::vector<int> new_topology(topology_size);
    in.read(reinterpret_cast<char*>(new_topology.data()),
            static_cast<std::streamsize>(topology_size * sizeof(int)));
    if (!in) {
        return std::unexpected("Load model: truncated topology in " + filename);
    }
    for (int dim : new_topology) {
        if (dim <= 0) {
            return std::unexpected("Load model: invalid non-positive layer dimension in " + filename);
        }
    }

    std::vector<Neural_Matrix> new_weights;
    std::vector<Neural_Matrix> new_biases;
    new_weights.reserve(topology_size - 1);
    new_biases.reserve(topology_size - 1);
    for (std::size_t i = 0; i + 1 < topology_size; ++i) {
        new_weights.emplace_back(new_topology[i + 1], new_topology[i]);
        new_biases.emplace_back(new_topology[i + 1], 1);
    }

    for (std::size_t i = 0; i < new_weights.size(); ++i) {
        in.read(reinterpret_cast<char*>(new_weights[i].raw_ptr()),
                static_cast<std::streamsize>(new_weights[i].size() * sizeof(float)));
        in.read(reinterpret_cast<char*>(new_biases[i].raw_ptr()),
                static_cast<std::streamsize>(new_biases[i].size() * sizeof(float)));
        if (!in) {
            return std::unexpected("Load model: truncated weights/biases in " + filename);
        }
    }

    topology_ = std::move(new_topology);
    weights_ = std::move(new_weights);
    biases_ = std::move(new_biases);
    allocate_scratch();
    return {};
}
