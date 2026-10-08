#pragma once

#include "onnx_simulator_base.hpp"

/**
 * @brief Base for OnnxSimulatorBase-derived simulators that carry their own
 * state between cycles -- e.g. an NL-LFR's `x` (see OnnxNLLFRSimulator), or
 * an RNN's hidden state -- as opposed to OnnxFeedforwardSimulator, which is
 * stateless. The ONNX Runtime counterpart of TorchStateSpaceSimulatorBase.
 *
 * Adds a size-`nx_` state buffer `x_`: zeroed in allocate_tensors(), reset
 * to zero in reset_state(), and exposed publicly via set_x0()/x(). Unlike
 * TorchStateSpaceSimulatorBase's `x_tensor_` (a torch::Tensor handle taken
 * over directly from step()'s output to avoid a copy), `x_` is a plain
 * std::vector<double>: ONNX Runtime's session.Run() always returns
 * freshly-allocated output Ort::Values, so there is no handle to take over
 * -- copy_tensor_to() copies the new state out of the output Value and
 * into x_ once Run() has already completed, which is safe (the *input*
 * tensor Run() read from was a separate, already-consumed ORT-internal
 * buffer by that point) and cheap for the small state vectors these models
 * use.
 */
class OnnxStateSpaceSimulatorBase : public OnnxSimulatorBase
{
public:
    void set_x0(std::vector<double> &x0);
    std::vector<double> x();

protected:
    /// Single-SharedVector-per-signal convenience overload.
    OnnxStateSpaceSimulatorBase(SharedVector &measurement_sv,
                                SharedVector &control_sv,
                                size_t nx, size_t nu, size_t ny,
                                double sampling_time_ns,
                                OnnxDtype dtype);

    /// Measurement/control I/O split across multiple SharedVectors,
    /// concatenated/split in the order given. The sizes of measurement_svs
    /// must sum to ny and the sizes of control_svs must sum to nu.
    OnnxStateSpaceSimulatorBase(const std::vector<SharedVector *> &measurement_svs,
                                const std::vector<SharedVector *> &control_svs,
                                size_t nx, size_t nu, size_t ny,
                                double sampling_time_ns,
                                OnnxDtype dtype);

    size_t nx_;
    std::vector<double> x_;
    std::vector<float> x_buf_f_; // only used if dtype_ == OnnxDtype::Float32

    /// Sizes x_ (zero-initialized) on top of OnnxSimulatorBase's u_buf_f_.
    /// Derived classes override to also size their own buffers (e.g. a
    /// disturbance input), calling OnnxStateSpaceSimulatorBase::allocate_tensors() first.
    void allocate_tensors() override;

    /// Casts x_ into x_buf_f_ if dtype_ == OnnxDtype::Float32, on top of
    /// OnnxSimulatorBase's u_ -> u_buf_f_ cast.
    void sync_input_tensors() override;

    /// Zeroes x_ (and x_buf_f_). Derived classes override to also reset
    /// their own state, calling OnnxStateSpaceSimulatorBase::reset_state() first.
    void reset_state() override;

    /// Still model-specific -- the named inputs/outputs that consume/produce
    /// x_ differ per model -- so every concrete stateful subclass must
    /// implement its own.
    void simulate_dynamics() override = 0;
};
