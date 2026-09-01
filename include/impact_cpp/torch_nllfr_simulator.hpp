#pragma once

#include <vector>
#include <string>

#include <torch/script.h>

#include "realtime_loop.hpp"
#include "shared_vector.hpp"

#define CYCLE_NS_SIM 10000000
#ifndef NSEC_PER_SEC
#define NSEC_PER_SEC 1000000000
#endif

/**
 * @brief Simulator that advances a plant model by stepping a TorchScript
 * network converted from a NL-LFR `freq_statespace` model, instead of
 * integrating a CasADi ODE with RK4 (see Simulator).
 *
 * The loaded model must expose a scripted method
 *
 *     y_k, x_{k+1} = step(x_k, u_k)              // no disturbance
 *     y_k, x_{k+1} = step(x_k, u_k, d_k)          // with disturbance
 *
 * matching nllfr_module.py::NLLFR.step (and its @torch.jit.export) and the
 * usage in main.cpp: 1-D tensors, dtype matching the export dtype used in
 * convert_nllfr_to_libtorch.py (float64 by default -- pass torch::kFloat32
 * below if the model was exported with --dtype float32).
 *
 * Like Simulator, all state is carried internally and advanced once per
 * realtime-loop cycle; measurements are written out and control input is
 * read in each cycle. The state lives purely as a `torch::Tensor`
 * (`x_tensor_`) between cycles -- `step()`'s output tensor is taken over
 * directly as the new state (a cheap reference-counted handle reassignment,
 * not a data copy), so no float64<->double vector shuttling happens on the
 * state path. `std::vector<double>` only appears at the `set_x0()`/`x()`
 * boundary, where an actual conversion is unavoidable.
 *
 * I/O can be wired either to a single SharedVector per signal (measurement,
 * control, disturbance) or to a *list* of SharedVectors whose entries are
 * concatenated (for control/disturbance) or split (for measurement) in the
 * order given. This mirrors how e.g. DualMotorDrivetrainIO exposes one
 * SharedVector per physical device: if the model takes nu=6 control inputs
 * driven by 3 separate two-axis controllers, pass a vector of 3
 * SharedVector* each of length 2 -- the model still sees a single
 * concatenated length-6 input tensor, while each controller keeps writing
 * to its own SharedVector.
 */
class TorchNLLFRSimulator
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
    std::vector<double> u();

    void run_sim_thread(bool rt_enable = false,
                        size_t stack_size = 0,
                        size_t prefault_bytes = 0);
    void stop();

private:
    std::vector<SharedVector *> control_svs_;
    std::vector<SharedVector *> measurement_svs_;
    std::vector<SharedVector *> disturbance_svs_;
    const bool has_disturbance_;

    size_t nx_, nu_, ny_, nd_;

    std::vector<double> y_;
    std::vector<double> u_;
    std::vector<double> d_;

    torch::Dtype dtype_;
    torch::jit::script::Module nnmodel_;

    torch::Tensor x_tensor_;
    torch::Tensor u_tensor_;
    torch::Tensor d_tensor_;

    std::vector<float> u_buf_f_, d_buf_f_; // only used if dtype_ == kFloat32

    void init(const char *torch_model_name, double sampling_time_ns);
    void check_io_sizes(const char *label,
                        const std::vector<SharedVector *> &svs,
                        size_t expected_total);
    void load_torch_model(const char *torch_model_name);
    void allocate_tensors();
    void read_control();
    void read_disturbance();
    void write_measurement();
    void simulate_dynamics(); // steps the network and updates x_, y_
    void sync_input_tensors();
    bool copy_tensor_to(const torch::Tensor &t, std::vector<double> &dst, size_t n);

    double dt_sec_;
    RealtimeLoop rt_loop_;
};