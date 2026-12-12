#pragma once

#include <algorithm>
#include <cstddef>
#include <expected>
#include <mdspan>
#include <memory>
#include <new>
#include <span>
#include <string>
#include <vector>

enum class ComputeBackend {
    CPP,
    AVX2,
    AVX512
};

/// @brief 64-byte aligned (cache-line & AVX-512 ZMM aligned) contiguous float buffer.
class AlignedFloatBuffer {
private:
    static constexpr std::size_t kAlign = 64;
    float* ptr_ = nullptr;
    std::size_t size_ = 0;

    static float* allocate_aligned(std::size_t count) {
        if (count == 0) return nullptr;
        std::size_t bytes = ((count * sizeof(float) + kAlign - 1) / kAlign) * kAlign;
        auto* p = static_cast<float*>(::operator new(bytes, std::align_val_t{kAlign}));
        std::fill_n(p, count, 0.0f);
        return p;
    }

    static void deallocate_aligned(float* p) noexcept {
        if (p != nullptr) {
            ::operator delete(p, std::align_val_t{kAlign});
        }
    }

public:
    AlignedFloatBuffer() noexcept = default;

    explicit AlignedFloatBuffer(std::size_t count)
        : ptr_(allocate_aligned(count)), size_(count) {}

    ~AlignedFloatBuffer() noexcept {
        deallocate_aligned(ptr_);
    }

    AlignedFloatBuffer(const AlignedFloatBuffer& other)
        : ptr_(allocate_aligned(other.size_)), size_(other.size_) {
        if (size_ > 0) {
            std::copy_n(other.ptr_, size_, ptr_);
        }
    }

    AlignedFloatBuffer& operator=(const AlignedFloatBuffer& other) {
        if (this == &other) return *this;
        if (size_ != other.size_) {
            float* next = allocate_aligned(other.size_);
            if (other.size_ > 0) {
                std::copy_n(other.ptr_, other.size_, next);
            }
            deallocate_aligned(ptr_);
            ptr_ = next;
            size_ = other.size_;
        } else if (size_ > 0) {
            std::copy_n(other.ptr_, size_, ptr_);
        }
        return *this;
    }

    AlignedFloatBuffer(AlignedFloatBuffer&& other) noexcept
        : ptr_(other.ptr_), size_(other.size_) {
        other.ptr_ = nullptr;
        other.size_ = 0;
    }

    AlignedFloatBuffer& operator=(AlignedFloatBuffer&& other) noexcept {
        if (this == &other) return *this;
        deallocate_aligned(ptr_);
        ptr_ = other.ptr_;
        size_ = other.size_;
        other.ptr_ = nullptr;
        other.size_ = 0;
        return *this;
    }

    void resize(std::size_t new_size) {
        if (new_size == size_) return;
        float* next = allocate_aligned(new_size);
        deallocate_aligned(ptr_);
        ptr_ = next;
        size_ = new_size;
    }

    [[nodiscard]] float* data() noexcept {
        return ptr_ ? std::assume_aligned<kAlign>(ptr_) : nullptr;
    }

    [[nodiscard]] const float* data() const noexcept {
        return ptr_ ? std::assume_aligned<kAlign>(ptr_) : nullptr;
    }

    [[nodiscard]] std::size_t size() const noexcept { return size_; }
    [[nodiscard]] bool empty() const noexcept { return size_ == 0; }

    [[nodiscard]] float& operator[](std::size_t idx) noexcept { return ptr_[idx]; }
    [[nodiscard]] const float& operator[](std::size_t idx) const noexcept { return ptr_[idx]; }

    [[nodiscard]] std::span<float> span() noexcept { return {data(), size_}; }
    [[nodiscard]] std::span<const float> cspan() const noexcept { return {data(), size_}; }

    [[nodiscard]] float* begin() noexcept { return ptr_; }
    [[nodiscard]] float* end() noexcept { return ptr_ + size_; }
    [[nodiscard]] const float* begin() const noexcept { return ptr_; }
    [[nodiscard]] const float* end() const noexcept { return ptr_ + size_; }
};

class Neural_Matrix {
private:
    int rows_ = 0;
    int cols_ = 0;
    AlignedFloatBuffer data_;
    static ComputeBackend s_backend;

    friend class Neural_Network;

public:
    Neural_Matrix() = default;
    Neural_Matrix(int r, int c);

    static void set_backend(ComputeBackend backend) noexcept { s_backend = backend; }
    [[nodiscard]] static ComputeBackend get_backend() noexcept { return s_backend; }

    [[nodiscard]] int get_rows() const noexcept { return rows_; }
    [[nodiscard]] int get_cols() const noexcept { return cols_; }
    [[nodiscard]] std::size_t size() const noexcept { return data_.size(); }

    [[nodiscard]] float* raw_ptr() noexcept { return data_.data(); }
    [[nodiscard]] const float* raw_ptr() const noexcept { return data_.data(); }
    [[nodiscard]] std::span<float> span() noexcept { return data_.span(); }
    [[nodiscard]] std::span<const float> cspan() const noexcept { return data_.cspan(); }

    /// @brief C++23/26 2D mdspan view for bounds-clear matrix indexing in C++ reference paths.
    [[nodiscard]] auto view() noexcept {
        return std::mdspan<float, std::dextents<int, 2>>(data_.data(), rows_, cols_);
    }
    [[nodiscard]] auto cview() const noexcept {
        return std::mdspan<const float, std::dextents<int, 2>>(data_.data(), rows_, cols_);
    }

    void randomize(unsigned int seed = 0);
    void apply_relu();
    void relu_derivative(const Neural_Matrix& pre_act);
    void apply_sigmoid();
    void sigmoid_derivative(const Neural_Matrix& pre_act);
    void multiply_scalar(float scalar);
    void add(const Neural_Matrix& other);
    void subtract(const Neural_Matrix& other);
    void axpy(const Neural_Matrix& other, float alpha);

    /// @brief Zero-allocation in-place destinations
    void multiply_into(const Neural_Matrix& other, Neural_Matrix& out) const;
    void transpose_into(Neural_Matrix& out) const;

    [[nodiscard]] Neural_Matrix transpose() const;
    [[nodiscard]] Neural_Matrix multiply(const Neural_Matrix& other) const;
};

class Neural_Network {
private:
    std::vector<int> topology_;
    std::vector<Neural_Matrix> weights_;
    std::vector<Neural_Matrix> biases_;

    // Pre-allocated 64-byte aligned scratch buffers (zero heap allocation in forward/backprop)
    std::vector<Neural_Matrix> layer_outputs_;
    std::vector<Neural_Matrix> layer_activations_;
    std::vector<Neural_Matrix> error_bufs_;
    std::vector<Neural_Matrix> grad_bufs_;
    std::vector<Neural_Matrix> bias_delta_bufs_;
    std::vector<Neural_Matrix> prev_act_row_bufs_;
    std::vector<Neural_Matrix> delta_bufs_;
    std::vector<Neural_Matrix> weights_t_bufs_;

    void allocate_scratch();

public:
    explicit Neural_Network(std::vector<int> topology);

    /// @brief Zero-allocation forward pass returning a span view of output activations.
    std::span<const float> forward_view(std::span<const float> input);

    /// @brief Convenience overload returning an owning copy.
    [[nodiscard]] std::vector<float> forward(std::span<const float> input);

    /// @brief Const, thread-safe single-image inference using caller-owned scratch buffers.
    void predict_into(std::span<const float> input,
                      AlignedFloatBuffer& buf_a,
                      AlignedFloatBuffer& buf_b,
                      std::span<float> out) const;

    /// @brief Multi-threaded batch inference across Ryzen 9 9950X3D hardware threads (std::jthread).
    [[nodiscard]] std::vector<int> predict_batch_mt(
        const std::vector<std::vector<float>>& images,
        unsigned int num_threads = 0) const;

    /// @brief High-arithmetic-intensity batched GEMM inference (breaks L2 memory wall).
    /// Converts N x 784 GEMVs into (128 x 784) * (784 x B) GEMM tiles (B=32 matches 4x32 ZMM kernel).
    [[nodiscard]] std::vector<int> predict_batch_gemm(
        const std::vector<std::vector<float>>& images,
        int batch_size = 32,
        unsigned int num_threads = 1) const;

    [[nodiscard]] static float calculate_mse(std::span<const float> predicted,
                                             std::span<const float> target);

    /// @brief Zero-allocation backpropagation; uses fused Zen 5 AVX-512 kernels when backend == AVX512.
    void backpropagate(std::span<const float> target, float learning_rate);

    [[nodiscard]] std::expected<void, std::string> save_model(const std::string& filename) const;
    [[nodiscard]] std::expected<void, std::string> load_model(const std::string& filename);

    [[nodiscard]] const std::vector<int>& get_topology() const noexcept { return topology_; }
    [[nodiscard]] const std::vector<Neural_Matrix>& get_weights() const noexcept { return weights_; }
    [[nodiscard]] const std::vector<Neural_Matrix>& get_biases() const noexcept { return biases_; }
};
