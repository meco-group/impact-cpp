#pragma once

#include <vector>

#include <onnxruntime_cxx_api.h>

/**
 * @brief Free functions shared by every class that steps an ONNX Runtime
 * model each cycle (OnnxSimulatorBase and its simulator subclasses, and
 * OnnxNnController) but that don't otherwise share a base class -- the
 * ONNX Runtime equivalent of torch_utils.hpp/.cpp.
 */

/// Which element type the model's tensors were exported with. Mirrors
/// torch::Dtype's kFloat32/kFloat64 distinction used throughout the Torch
/// classes.
enum class OnnxDtype
{
    Float32,
    Float64
};

/// Process-wide Ort::Env -- ONNX Runtime recommends exactly one per
/// process, shared by every session.
Ort::Env &onnx_env();

/// Loads an ONNX Runtime CPU session from `onnx_model_name` into `session`.
/// A missing/corrupt model file isn't recoverable for a realtime
/// control/sim loop, so failure is reported and the process exits rather
/// than throwing (mirrors load_torch_model()).
void load_onnx_model(Ort::Session &session, const char *onnx_model_name);

/// Wraps `n` elements starting at `data` (dtype == Float64) or `data_f`
/// (dtype == Float32) as a non-owning ONNX Runtime tensor of the given
/// shape -- the ONNX Runtime equivalent of torch::from_blob. The
/// referenced buffer must stay alive and is read directly by
/// Ort::Session::Run(), so it must already hold the values for this cycle.
Ort::Value make_tensor(double *data, float *data_f, OnnxDtype dtype,
                       const std::vector<int64_t> &shape,
                       const Ort::MemoryInfo &mem_info);

/// Reads the custom metadata string key `key` (e.g. "sampling_time",
/// written by the exporting Python script via onnx.helper on the model's
/// metadata_props) and parses it as a double into `out`. Returns false if
/// the key is absent or unparsable.
bool read_onnx_metadata_double(const Ort::Session &session, const char *key, double &out);

/// Copies a tensor's `n` elements into `dst` as doubles, converting from
/// float32 or float64. Returns false on element-count or dtype mismatch.
bool copy_tensor_to(const Ort::Value &t, std::vector<double> &dst, size_t n);
