#pragma once

#include <iostream>
#include <vector>
#include <string>

enum class ComputeBackend {
    CPP,
    ASM
};

class Neural_Matrix {
private:
    int rows, cols;
    std::vector<float> data;
    static ComputeBackend s_backend;

    friend class Neural_Network;

public:
    Neural_Matrix(int r, int c);

    static void set_backend(ComputeBackend backend);
    static ComputeBackend get_backend();

    int get_rows() const { return rows; }
    int get_cols() const { return cols; }
    const std::vector<float>& raw_data() const { return data; }
    std::vector<float>& raw_data() { return data; }

    void randomize();
    void print() const;
    void apply_relu();
    void relu_derivative(const Neural_Matrix& matrix);
    void apply_sigmoid();
    void sigmoid_derivative(const Neural_Matrix& pre_activations);
    void multiply_scalar(float scalar);
    void subtract(const Neural_Matrix& other);
    void add(const Neural_Matrix& other);

    Neural_Matrix transpose() const;
    Neural_Matrix multiply(const Neural_Matrix& other) const;
};

class Neural_Network {
private:
    std::vector<int> topology;
    std::vector<Neural_Matrix> weights;
    std::vector<Neural_Matrix> biases;

    std::vector<Neural_Matrix> layer_outputs;
    std::vector<Neural_Matrix> layer_activations;

public:
    explicit Neural_Network(std::vector<int> topology);
    std::vector<float> forward(const std::vector<float>& input);

    float calculate_mse(const std::vector<float>& predicted, const std::vector<float>& target);
    void backpropagate(const std::vector<float>& target, float learning_rate);

    void save_model(const std::string& filename) const;
    void load_model(const std::string& filename);
    const std::vector<int>& get_topology() const { return topology; }
};
