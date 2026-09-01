#include "torch_feedforward_simulator.hpp"

// ---------------------------------------------------------------------
// Single-SharedVector convenience overload: just wrap the single
// SharedVector in a 1-element vector and delegate to the "real"
// multi-SharedVector constructor below.
// ---------------------------------------------------------------------

TorchFeedforwardSimulator::TorchFeedforwardSimulator(const char *torch_model_name,
                                                     SharedVector &measurement_sv,
                                                     SharedVector &control_sv,
                                                     size_t nu, size_t ny,
                                                     double sampling_time_ns,
                                                     torch::Dtype dtype)
    : TorchFeedforwardSimulator(torch_model_name,
                                std::vector<SharedVector *>{&measurement_sv},
                                std::vector<SharedVector *>{&control_sv},
                                nu, ny, sampling_time_ns, dtype)
{
}

// ---------------------------------------------------------------------
// Multi-SharedVector constructor: measurement/control I/O is spread
// across several SharedVectors, concatenated (control) or split
// (measurement) in the order given.
// ---------------------------------------------------------------------

TorchFeedforwardSimulator::TorchFeedforwardSimulator(const char *torch_model_name,
                                                     const std::vector<SharedVector *> &measurement_svs,
                                                     const std::vector<SharedVector *> &control_svs,
                                                     size_t nu, size_t ny,
                                                     double sampling_time_ns,
                                                     torch::Dtype dtype)
    : TorchNnSimulatorBase(measurement_svs, control_svs, nu, ny, sampling_time_ns, dtype)
{
    // Nothing extra to set up -- TorchNnSimulatorBase::allocate_tensors(),
    // ::sync_input_tensors(), and ::simulate_dynamics() are already
    // exactly what a plain feedforward model needs.
    init(torch_model_name, sampling_time_ns);
}