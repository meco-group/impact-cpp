#pragma once

#include "torch_nn_simulator_base.hpp"

/**
 * @brief Simulator for an NL-LFR model converted from `freq_statespace`,
 * built on top of TorchNnSimulatorBase.
 *
 * Adds what TorchNnSimulatorBase deliberately doesn't know about: a state
 * tensor carried between cycles, and an optional exogenous disturbance
 * input. Calls the scripted method
 *
 *     y_k, x_{k+1} = step(x_k, u_k)              // no disturbance
 *     y_k, x_{k+1} = step(x_k, u_k, d_k)          // with disturbance
 *
 * matching nllfr_module.py::NLLFR.step (and its @torch.jit.export) and the
 * usage in main.cpp: 1-D tensors, dtype matching the export dtype used in
 * convert_nllfr_to_libtorch.py (float64 by default -- pass torch::kFloat32
 * below if the model was exported with --dtype float32).
 *
 * The state lives purely as a `torch::Tensor` (`x_tensor_`) between
 * cycles -- `step()`'s output tensor is taken over directly as the new
 * state (a cheap reference-counted handle reassignment, not a data copy).
 * `std::vector<double>` only appears at the `set_x0()`/`x()` boundary,
 * where an actual conversion is unavoidable.
 */
class TorchNLLFRSimulator : public TorchNnSimulatorBase
{
public:
    /// Model without a disturbance input: step(x, u) -> (y, x_next).
    /// Single-SharedVector-per-signal convenience overload.
    TorchNLLFRSimulator(const char *torch_model_name,
                        SharedVector &measurement_sv,
                        SharedVector &control_sv,
                        size_t nx, size_t nu, size_t ny,
                        double sampling_time_ns = CYCLE_NS_SIM,
                        torch::Dtype dtype = torch::kFloat64);

    /// Model with a disturbance input: step(x, u, d) -> (y, x_next).
    /// Single-SharedVector-per-signal convenience overload.
    TorchNLLFRSimulator(const char *torch_model_name,
                        SharedVector &measurement_sv,
                        SharedVector &control_sv,
                        SharedVector &disturbance_sv,
                        size_t nx, size_t nu, size_t ny, size_t nd,
                        double sampling_time_ns = CYCLE_NS_SIM,
                        torch::Dtype dtype = torch::kFloat64);

    /// Model without a disturbance input: step(x, u) -> (y, x_next).
    /// Measurement/control I/O is split across multiple SharedVectors,
    /// concatenated/split in the order given. The sizes of measurement_svs
    /// must sum to ny and the sizes of control_svs must sum to nu.
    TorchNLLFRSimulator(const char *torch_model_name,
                        const std::vector<SharedVector *> &measurement_svs,
                        const std::vector<SharedVector *> &control_svs,
                        size_t nx, size_t nu, size_t ny,
                        double sampling_time_ns = CYCLE_NS_SIM,
                        torch::Dtype dtype = torch::kFloat64);

    /// Model with a disturbance input: step(x, u, d) -> (y, x_next).
    /// Measurement/control/disturbance I/O is split across multiple
    /// SharedVectors, concatenated/split in the order given. The sizes of
    /// measurement_svs, control_svs, disturbance_svs must sum to ny, nu, nd
    /// respectively.
    TorchNLLFRSimulator(const char *torch_model_name,
                        const std::vector<SharedVector *> &measurement_svs,
                        const std::vector<SharedVector *> &control_svs,
                        const std::vector<SharedVector *> &disturbance_svs,
                        size_t nx, size_t nu, size_t ny, size_t nd,
                        double sampling_time_ns = CYCLE_NS_SIM,
                        torch::Dtype dtype = torch::kFloat64);

    void set_x0(std::vector<double> &x0);
    std::vector<double> x();

protected:
    void allocate_tensors() override;
    void sync_input_tensors() override;
    void validate_model() override;
    void reset_state() override;
    void simulate_dynamics() override;

private:
    std::vector<SharedVector *> disturbance_svs_;
    const bool has_disturbance_;

    size_t nx_, nd_;

    std::vector<double> d_;
    torch::Tensor x_tensor_;
    torch::Tensor d_tensor_;
    std::vector<float> d_buf_f_; // only used if dtype_ == kFloat32

    void read_disturbance();
};