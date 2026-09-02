#pragma once

#include "torch_simulator_base.hpp"

/**
 * @brief Base for TorchSimulatorBase-derived simulators that carry their own state
 * tensor between cycles -- e.g. an NL-LFR's `x` (see TorchNLLFRSimulator),
 * or a RNN's hidden state -- as opposed to TorchFeedforwardSimulator,
 * which is stateless.
 *
 * Adds a size-`nx_` state tensor `x_tensor_`: zero-allocated in
 * allocate_tensors(), reset to zero in reset_state(), and exposed publicly
 * via set_x0()/x(). What still varies per model -- the scripted method
 * name/signature that consumes/produces the state (e.g. NL-LFR's
 * `step(x, u[, d]) -> (y, x_next)`) -- is deliberately NOT handled here:
 * simulate_dynamics() is re-declared pure virtual (TorchSimulatorBase's feedforward
 * default doesn't touch x_tensor_ at all), forcing every concrete
 * subclass to implement its own.
 */
class TorchStateSpaceSimulatorBase : public TorchSimulatorBase
{
public:
    void set_x0(std::vector<double> &x0);
    std::vector<double> x();

protected:
    /// Single-SharedVector-per-signal convenience overload.
    TorchStateSpaceSimulatorBase(SharedVector &measurement_sv,
                                 SharedVector &control_sv,
                                 size_t nx, size_t nu, size_t ny,
                                 double sampling_time_ns,
                                 torch::Dtype dtype);

    /// Measurement/control I/O split across multiple SharedVectors,
    /// concatenated/split in the order given. The sizes of measurement_svs
    /// must sum to ny and the sizes of control_svs must sum to nu.
    TorchStateSpaceSimulatorBase(const std::vector<SharedVector *> &measurement_svs,
                                 const std::vector<SharedVector *> &control_svs,
                                 size_t nx, size_t nu, size_t ny,
                                 double sampling_time_ns,
                                 torch::Dtype dtype);

    size_t nx_;
    torch::Tensor x_tensor_;

    /// Allocates x_tensor_ (zero-initialized) on top of TorchSimulatorBase's u_tensor_.
    /// Derived classes override to also allocate their own tensors (e.g. a
    /// disturbance input), calling TorchStateSpaceSimulatorBase::allocate_tensors() first.
    void allocate_tensors() override;

    /// Zeroes x_tensor_. Derived classes override to also reset their own
    /// state, calling TorchStateSpaceSimulatorBase::reset_state() first.
    void reset_state() override;

    /// Still model-specific -- the scripted method name/signature that
    /// consumes/produces x_tensor_ differs per model -- so every concrete
    /// stateful subclass must implement its own.
    void simulate_dynamics() override = 0;
};
