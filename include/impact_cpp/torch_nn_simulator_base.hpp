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
 * @brief Base class for simulators that advance a plant model by stepping a
 * TorchScript network once per realtime-loop cycle, instead of integrating
 * a CasADi ODE with RK4 (see Simulator).
 *
 * Handles everything that's the same for *any* TorchScript-stepped model:
 * loading the model, the realtime loop, control input `u` / measured
 * output `y` I/O against one or more SharedVectors (concatenated/split in
 * the order given -- see the constructor docs), and the float32/float64
 * tensor plumbing for `u`/`y`.
 *
 * What's specific to a given model -- the exact scripted method to call,
 * any arguments beyond `u`, and any internal state carried between cycles
 * (e.g. an NL-LFR's `x`) -- is deliberately NOT handled here; this class
 * only knows about `u` and `y`.
 *
 * `simulate_dynamics()` already has a default implementation covering the
 * simplest case: a stateless model whose scripted `forward(u) -> y` is
 * called directly, with no arguments beyond `u`. A subclass for a plain
 * feedforward net therefore doesn't need to implement anything beyond
 * constructors that delegate to TorchNnSimulatorBase's and call `init()`.
 * Derived classes that need more -- extra inputs, internal state carried
 * between cycles, a differently-named scripted method -- override
 * `simulate_dynamics()` (and typically `allocate_tensors()`,
 * `sync_input_tensors()`, `reset_state()`) instead. See
 * `TorchNLLFRSimulator` for a concrete example (adds a state tensor and an
 * optional disturbance input, calling a `step(x, u[, d]) -> (y, x_next)`
 * method).
 *
 * `TorchNnSimulatorBase`'s constructors are protected -- it only exists to be
 * subclassed -- but it is no longer abstract: `simulate_dynamics()` is a
 * regular (non-pure) virtual with the feedforward default described
 * above.
 *
 * I/O can be wired either to a single SharedVector per signal (measurement,
 * control) or to a *list* of SharedVectors whose entries are concatenated
 * (control) or split (measurement) in the order given. This mirrors how
 * e.g. DualMotorDrivetrainIO exposes one SharedVector per physical device:
 * if the model takes nu=6 control inputs driven by 3 separate two-axis
 * controllers, pass a vector of 3 SharedVector* each of length 2 -- the
 * model still sees a single concatenated length-6 input tensor, while each
 * controller keeps writing to its own SharedVector.
 */
class TorchNnSimulatorBase
{
public:
    virtual ~TorchNnSimulatorBase() = default;

    std::vector<double> u();

    void run_sim_thread(bool rt_enable = false,
                        size_t stack_size = 0,
                        size_t prefault_bytes = 0);
    void stop();

protected:
    /// Single-SharedVector-per-signal convenience overload.
    TorchNnSimulatorBase(SharedVector &measurement_sv,
                         SharedVector &control_sv,
                         size_t nu, size_t ny,
                         double sampling_time_ns,
                         torch::Dtype dtype);

    /// Measurement/control I/O split across multiple SharedVectors,
    /// concatenated/split in the order given. The sizes of measurement_svs
    /// must sum to ny and the sizes of control_svs must sum to nu.
    TorchNnSimulatorBase(const std::vector<SharedVector *> &measurement_svs,
                         const std::vector<SharedVector *> &control_svs,
                         size_t nu, size_t ny,
                         double sampling_time_ns,
                         torch::Dtype dtype);

    std::vector<SharedVector *> control_svs_;
    std::vector<SharedVector *> measurement_svs_;

    size_t nu_, ny_;

    std::vector<double> y_;
    std::vector<double> u_;

    torch::Dtype dtype_;
    torch::jit::script::Module nnmodel_;

    torch::Tensor u_tensor_;
    std::vector<float> u_buf_f_; // only used if dtype_ == kFloat32

    double dt_sec_;

    void check_io_sizes(const char *label,
                        const std::vector<SharedVector *> &svs,
                        size_t expected_total);
    void load_torch_model(const char *torch_model_name);
    bool copy_tensor_to(const torch::Tensor &t, std::vector<double> &dst, size_t n);

    /// Loads the model, runs derived-class validation, sizes `u_`/`y_`,
    /// allocates tensors, and does a warm-up `simulate_dynamics()` call
    /// (resetting any state afterwards). Must be called explicitly from
    /// the *derived* class's own constructor body, after its own members
    /// are set up -- NOT from TorchNnSimulatorBase's own constructor, since
    /// that would dispatch to base-class stubs instead of the derived
    /// overrides (the usual C++ "no virtual calls during construction"
    /// pitfall).
    void init(const char *torch_model_name, double sampling_time_ns);

    /// Allocates u_tensor_ (and its float32 shadow buffer, if needed).
    /// Derived classes override to also allocate their own tensors (e.g.
    /// state, disturbance) and size their own vectors, calling
    /// TorchNnSimulatorBase::allocate_tensors() first.
    virtual void allocate_tensors();

    /// Casts u_ into u_buf_f_ if dtype_ == kFloat32 (no-op for kFloat64,
    /// where u_tensor_ already aliases u_ directly -- see
    /// allocate_tensors()). Derived classes override to also sync their
    /// own float32 shadow buffers, calling
    /// TorchNnSimulatorBase::sync_input_tensors() first.
    virtual void sync_input_tensors();

    /// Runs any post-load validation specific to the derived model (e.g.
    /// checking the model's sampling time matches sampling_time_ns). No-op
    /// by default.
    virtual void validate_model() {}

    /// Resets any state the derived class carries between cycles back to
    /// its initial value; called once after the warm-up step() call in
    /// init(). No-op by default (this class has no state of its own).
    virtual void reset_state() {}

    /// Steps the model for one cycle and writes the result into y_.
    /// Default implementation: a plain, stateless feedforward step --
    /// syncs u_ into u_tensor_ and calls the scripted module's default
    /// `forward(u) -> y` method. Sufficient as-is for a plain
    /// feedforward-net subclass; overriding is only needed for a model
    /// that reads inputs beyond u_ (e.g. a disturbance), carries state
    /// between cycles, or calls a differently-named/shaped scripted
    /// method -- see TorchNLLFRSimulator::simulate_dynamics() for an
    /// example that does all three. An override must call
    /// sync_input_tensors() itself; only the derived class knows what
    /// else besides u_ needs syncing.
    virtual void simulate_dynamics();

private:
    void read_control();
    void write_measurement();

    RealtimeLoop rt_loop_;
};