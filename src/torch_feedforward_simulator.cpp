#include "torch_feedforward_simulator.hpp"

#include <iostream>

#include "torch_utils.hpp"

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
    : TorchSimulatorBase(measurement_svs, control_svs, nu, ny, sampling_time_ns, dtype)
{
    // Nothing extra to set up -- TorchSimulatorBase::allocate_tensors() and
    // ::sync_input_tensors() are already exactly what a plain feedforward
    // model needs; only simulate_dynamics() below is specific to this
    // subclass (TorchSimulatorBase has no default calling convention).
    init(torch_model_name, sampling_time_ns);
}

void TorchFeedforwardSimulator::simulate_dynamics()
{
    torch::NoGradGuard no_grad;

    sync_input_tensors();

    const torch::Tensor y_tensor = nnmodel_.forward({u_tensor_}).toTensor();

    if (!copy_tensor_to(y_tensor, y_, ny_))
    {
        std::cerr << "SIM - TorchFeedforwardSimulator: unexpected forward() output "
                     "size/dtype (expected size "
                  << ny_ << ")." << std::endl;
    }
}