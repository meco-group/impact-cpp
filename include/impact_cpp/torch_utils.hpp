#pragma once

#include <vector>

#include <torch/script.h>

/**
 * @brief Free functions shared by every class that steps a TorchScript
 * model each cycle (TorchSimulatorBase and its simulator subclasses, and
 * TorchNnController) but that don't otherwise share a base class -- the
 * former owns SharedVector I/O for a plant simulation, the latter for a
 * controller, and those two concerns are deliberately kept separate.
 * Loading a model and copying a tensor out to a std::vector<double>,
 * however, are identical either way.
 */

/// Loads a TorchScript model from `torch_model_name` into `module`. A
/// missing/corrupt model file isn't recoverable for a realtime control/sim
/// loop, so failure is reported and the process exits rather than throwing.
void load_torch_model(torch::jit::script::Module &module, const char *torch_model_name);

/// Copies a tensor's `n` elements into `dst` as doubles, converting from
/// float32 or float64. Returns false on size or dtype mismatch.
bool copy_tensor_to(const torch::Tensor &t, std::vector<double> &dst, size_t n);
