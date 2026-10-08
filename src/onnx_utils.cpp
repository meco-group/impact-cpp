#include "onnx_utils.hpp"

#include <iostream>
#include <algorithm>
#include <string>

Ort::Env &onnx_env()
{
    static Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "impact_cpp");
    return env;
}

void load_onnx_model(Ort::Session &session, const char *onnx_model_name)
{
    try
    {
        Ort::SessionOptions session_options;
        // Deterministic, jitter-free single-thread execution -- important
        // for a realtime control/sim loop, where ORT's default thread pool
        // would otherwise introduce unpredictable scheduling latency.
        session_options.SetIntraOpNumThreads(1);
        session_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        session = Ort::Session(onnx_env(), onnx_model_name, session_options);
    }
    catch (const Ort::Exception &e)
    {
        std::cerr << "ERROR: Could not load ONNX model \"" << onnx_model_name << "\": "
                  << e.what() << std::endl;
        std::exit(1);
    }
}

Ort::Value make_tensor(double *data, float *data_f, OnnxDtype dtype,
                       const std::vector<int64_t> &shape,
                       const Ort::MemoryInfo &mem_info)
{
    int64_t numel = 1;
    for (int64_t d : shape)
        numel *= d;

    if (dtype == OnnxDtype::Float64)
        return Ort::Value::CreateTensor<double>(mem_info, data, static_cast<size_t>(numel),
                                                shape.data(), shape.size());

    return Ort::Value::CreateTensor<float>(mem_info, data_f, static_cast<size_t>(numel),
                                           shape.data(), shape.size());
}

bool read_onnx_metadata_double(const Ort::Session &session, const char *key, double &out)
{
    Ort::AllocatorWithDefaultOptions allocator;
    Ort::ModelMetadata metadata = session.GetModelMetadata();

    Ort::AllocatedStringPtr value = metadata.LookupCustomMetadataMapAllocated(key, allocator);
    if (!value)
        return false;

    try
    {
        out = std::stod(value.get());
    }
    catch (const std::exception &)
    {
        return false;
    }
    return true;
}

bool copy_tensor_to(const Ort::Value &t, std::vector<double> &dst, size_t n)
{
    Ort::TensorTypeAndShapeInfo info = t.GetTensorTypeAndShapeInfo();
    if (static_cast<size_t>(info.GetElementCount()) != n)
        return false;

    ONNXTensorElementDataType elem_type = info.GetElementType();
    if (elem_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE)
    {
        const double *p = t.GetTensorData<double>();
        std::copy(p, p + n, dst.begin());
        return true;
    }
    if (elem_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)
    {
        const float *p = t.GetTensorData<float>();
        for (size_t i = 0; i < n; ++i)
            dst[i] = static_cast<double>(p[i]);
        return true;
    }
    return false;
}
