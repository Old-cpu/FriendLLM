#pragma once
#include <cstddef>
#include <cstdint>
#include <string>

enum class DeviceType : uint8_t {
    CPU = 0,
};

enum class TensorType : uint8_t {
    TENSOR_TYPE_UNKNOWN = 0,

    TENSOR_TYPE_WEIGHT,
    TENSOR_TYPE_CACHE,
    TENSOR_TYPE_KV_CACHE,

    TENSOR_TYPE_INPUT,
    TENSOR_TYPE_ACTIVATION,
    TENSOR_TYPE_OUTPUT,

    TENSOR_TYPE_VIEW,
};

enum class DataType : uint8_t {
    F32,
    I32,
};

enum class OperationType : uint8_t {
    OP_TYPE_NONE,
    OP_TYPE_ADD,
    OP_TYPE_SUB,
    OP_TYPE_MUL,
    OP_TYPE_SILU,
    OP_TYPE_RESHAPE,
    OP_TYPE_LINEAR,
    OP_TYPE_RMS_NORM,
    OP_TYPE_PERMUTE,
    OP_TYPE_VIEW,
    OP_TYPE_EMBEDDING,
};

inline size_t data_type_size(DataType dtype) noexcept {
    switch (dtype) {
        case DataType::F32: return 4;
        case DataType::I32: return 4;
        default:            return 0;
    }
}

inline std::string data_type_to_string(DataType dtype) {
    switch (dtype) {
        case DataType::F32: return "F32";
        case DataType::I32: return "I32";
        default:            return "Unknown";
    }
}

inline std::string operation_type_to_string(OperationType op) {
    switch (op) {
        case OperationType::OP_TYPE_NONE:      return "None";
        case OperationType::OP_TYPE_ADD:       return "Add";
        case OperationType::OP_TYPE_SUB:       return "Sub";
        case OperationType::OP_TYPE_MUL:       return "Mul";
        case OperationType::OP_TYPE_SILU:      return "SiLU";
        case OperationType::OP_TYPE_RESHAPE:   return "Reshape";
        case OperationType::OP_TYPE_LINEAR:    return "Linear";
        case OperationType::OP_TYPE_RMS_NORM:  return "RMSNorm";
        case OperationType::OP_TYPE_PERMUTE:   return "Permute";
        case OperationType::OP_TYPE_VIEW:      return "View";
        case OperationType::OP_TYPE_EMBEDDING: return "Embedding";
        default:                               return "Unknown";
    }
}

inline std::string device_type_to_string(DeviceType dev) {
    switch (dev) {
        case DeviceType::CPU: return "CPU";
        default:               return "Unknown";
    }
}
