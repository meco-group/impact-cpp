#pragma once

#include "torch_simulator_base.hpp"

/**
 * @brief Simulator for a plain, stateless feedforward TorchScript model:
 * `y = forward(u)`.
 *
 * The minimal concrete case of TorchSimulatorBase: no state, no inputs beyond `u`,
 * and the model is called via PyTorch's implicit default entry point
 * (`forward()`) rather than a custom-named exported method, since for a
 * stateless model there's no ambiguity about what "the" model call means
 * (see TorchSimulatorBase's class comment for why that distinction matters for
 * stateful models).
 *
 * If a model needs state or extra inputs, don't bend this class to fit --
 * subclass TorchSimulatorBase directly and implement simulate_dynamics() calling an
 * explicitly-named exported method (and override
 * allocate_tensors()/sync_input_tensors()/reset_state() as needed), the
 * way TorchNLLFRSimulator does.
 */
class TorchFeedforwardSimulator : public TorchSimulatorBase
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

protected:
    /// Syncs u_ into u_tensor_ and calls the scripted module's default
    /// `forward(u) -> y` method.
    void simulate_dynamics() override;
};