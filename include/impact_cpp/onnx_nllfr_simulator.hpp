#pragma once

#include "onnx_statespace_simulator_base.hpp"

/**
 * @brief Simulator for an NL-LFR model converted from `freq_statespace` to
 * ONNX, built on top of OnnxStateSpaceSimulatorBase. The ONNX Runtime
 * counterpart of TorchNLLFRSimulator.
 *
 * OnnxStateSpaceSimulatorBase already handles the `x` state buffer
 * generically (allocation, reset, set_x0()/x()); this class adds what's
 * specific to NL-LFR: an optional exogenous disturbance input, and running
 * the graph
 *
 *     y, x_next = model(x, u)          // no disturbance
 *     y, x_next = model(x, u, d)       // with disturbance
 *
 * matching nllfr_torch_module.py's `step(x, u[, d]) -> (y, x_next)`
 * exported to ONNX with input names "x", "u" (and "d") and output names
 * "y", "x_next" -- see py/nn_example/nllfr_jax2onnx.py in
 * dual-motor-drivetrain and test/make_test_nllfr_model_onnx.py.
 *
 * The exporting Python script is expected to have stamped the model's
 * sampling time (in seconds) into a custom metadata key "sampling_time",
 * which validate_model() checks against sampling_time_ns -- ONNX graphs
 * have no equivalent of TorchScript's extra @torch.jit.export methods
 * (like NLLFRModule.sampling_time()), so metadata is the ONNX-native way
 * to carry that same piece of information.
 */
class OnnxNLLFRSimulator : public OnnxStateSpaceSimulatorBase
{
public:
    /// Model without a disturbance input: model(x, u) -> (y, x_next).
    /// Single-SharedVector-per-signal convenience overload.
    OnnxNLLFRSimulator(const char *onnx_model_name,
                       SharedVector &measurement_sv,
                       SharedVector &control_sv,
                       size_t nx, size_t nu, size_t ny,
                       double sampling_time_ns = CYCLE_NS_SIM,
                       OnnxDtype dtype = OnnxDtype::Float64);

    /// Model with a disturbance input: model(x, u, d) -> (y, x_next).
    /// Single-SharedVector-per-signal convenience overload.
    OnnxNLLFRSimulator(const char *onnx_model_name,
                       SharedVector &measurement_sv,
                       SharedVector &control_sv,
                       SharedVector &disturbance_sv,
                       size_t nx, size_t nu, size_t ny, size_t nd,
                       double sampling_time_ns = CYCLE_NS_SIM,
                       OnnxDtype dtype = OnnxDtype::Float64);

    /// Model without a disturbance input: model(x, u) -> (y, x_next).
    /// Measurement/control I/O is split across multiple SharedVectors,
    /// concatenated/split in the order given. The sizes of measurement_svs
    /// must sum to ny and the sizes of control_svs must sum to nu.
    OnnxNLLFRSimulator(const char *onnx_model_name,
                       const std::vector<SharedVector *> &measurement_svs,
                       const std::vector<SharedVector *> &control_svs,
                       size_t nx, size_t nu, size_t ny,
                       double sampling_time_ns = CYCLE_NS_SIM,
                       OnnxDtype dtype = OnnxDtype::Float64);

    /// Model with a disturbance input: model(x, u, d) -> (y, x_next).
    /// Measurement/control/disturbance I/O is split across multiple
    /// SharedVectors, concatenated/split in the order given. The sizes of
    /// measurement_svs, control_svs, disturbance_svs must sum to ny, nu, nd
    /// respectively.
    OnnxNLLFRSimulator(const char *onnx_model_name,
                       const std::vector<SharedVector *> &measurement_svs,
                       const std::vector<SharedVector *> &control_svs,
                       const std::vector<SharedVector *> &disturbance_svs,
                       size_t nx, size_t nu, size_t ny, size_t nd,
                       double sampling_time_ns = CYCLE_NS_SIM,
                       OnnxDtype dtype = OnnxDtype::Float64);

protected:
    void allocate_tensors() override;
    void sync_input_tensors() override;
    void validate_model() override;
    void simulate_dynamics() override;

private:
    std::vector<SharedVector *> disturbance_svs_;
    const bool has_disturbance_;

    size_t nd_;

    std::vector<double> d_;
    std::vector<float> d_buf_f_; // only used if dtype_ == OnnxDtype::Float32

    void read_disturbance();
};
