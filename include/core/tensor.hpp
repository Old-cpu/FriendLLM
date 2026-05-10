#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include "../utils/utils.hpp"

constexpr int32_t TENSOR_MAX_SRC = 5;
constexpr int32_t TENSOR_MAX_DIMS = 4;
constexpr int32_t TENSOR_MAX_OP_PARAMS = 4;

struct Tensor {
    void* data = nullptr;
    size_t offset = 0;
    int layer_id = -1;

    enum DeviceType device;      // CPU ...
    enum DataType dtype;         // F32, I32 ...
    enum TensorType type;        // bias,input ...
    enum OperationType op_type;  // Add, Mul, Sub ...

    std::array<int64_t, TENSOR_MAX_DIMS>    dims      = {0, 0, 0, 0};                                       //各维度大小，默认为0
    std::array<int64_t, TENSOR_MAX_DIMS>    strides   = {0, 0, 0, 0};                                       //各维度字节步长
    std::array<Tensor*, TENSOR_MAX_SRC>     src       = {nullptr, nullptr, nullptr,nullptr, nullptr};   //源 Tensor（用于计算图）
    std::array<float, TENSOR_MAX_OP_PARAMS> op_params = {0, 0, 0, 0 };                                      // 操作参数

    std::string name;


    size_t num_elements() {
        size_t total = 1;
        for(int i = 0; i < TENSOR_MAX_DIMS && dims[i] != 0; ++i) {
            total *= std::abs(dims[i]); //将-1 视为1，表示未知长度
        }
        return total;
    }

    size_t bytes() {
        return num_elements() * data_type_size(dtype);
    }

    size_t bytes_at(int64_t resolve) {
        size_t total = 1;
        for(int i =0; i < TENSOR_MAX_DIMS && dims[i] != 0; ++i) {
            total *= (dims[i] < 0 ? resolve : dims[i]);
        }
        return  total * data_type_size(dtype);
    }

    bool is_computed() {
        return op_type != OperationType::OP_TYPE_NONE && type != TensorType::TENSOR_TYPE_WEIGHT && type != TensorType::TENSOR_TYPE_INPUT;
    }

};