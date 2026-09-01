#pragma once

#include "torch_nn_simulator_base.hpp"

/**
 * @brief Simulator for a plain, stateless feedforward TorchScript model:
 * `y = forward(u)`.
 *
 * This is the minimal case TorchNnSimulatorBase already implements by
 * default -- this subclass only exists to expose public constructors
 * (TorchNnSimulatorBase's are protected) and call init(). It intentionally
 * overrides nothing: TorchNnSimulatorBase::simulate_dynamics() already syncs
 * u_ into u_tensor_ and calls the scripted module's `forward(u) -> y`.
 *
 * If a model needs state or extra inputs, don't bend this class to fit --
 * subclass TorchNnSimulatorBase directly and override simulate_dynamics() (and
 * allocate_tensors()/sync_input_tensors()/reset_state() as needed), the
 * way TorchNLLFRSimulator does.
 */
class TorchFeedforwardSimulator : public TorchNnSimulatorBase
{
public:
    /// Single-SharedVector-per-signal convenience overload.
    TorchFeedforwardSimulator(const char *torch_model_name,
                              SharedVector &measurement_sv,
                              SharedVector &control_sv,
                              size_t nu, size_t ny,
                              double sampling_time_ns = CYCLE_NS_SIM,
                              torch::Dtype dtype = torch::kFloat64);

    /// Measurement/control I/O split across multiple SharedVectors,
    /// concatenated/split in the order given. The sizes of measurement_svs
    /// must sum to ny and the sizes of control_svs must sum to nu.
    TorchFeedforwardSimulator(const char *torch_model_name,
                              const std::vector<SharedVector *> &measurement_svs,
                              const std::vector<SharedVector *> &control_svs,
                              size_t nu, size_t ny,
                              double sampling_time_ns = CYCLE_NS_SIM,
                              torch::Dtype dtype = torch::kFloat64);
};