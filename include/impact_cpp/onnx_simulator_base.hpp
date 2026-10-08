#pragma once

#include <vector>
#include <string>

#include "realtime_loop.hpp"
#include "shared_vector.hpp"
#include "onnx_utils.hpp"

#define CYCLE_NS_SIM 10000000
#ifndef NSEC_PER_SEC
#define NSEC_PER_SEC 1000000000
#endif

/**
 * @brief Base class for simulators that advance a plant model by stepping an
 * ONNX Runtime session once per realtime-loop cycle -- the ONNX Runtime
 * counterpart of TorchSimulatorBase, with the same responsibilities and
 * division of labor between base and derived classes (see that class's
 * comment for the full rationale, which applies here unchanged).
 *
 * Where TorchSimulatorBase's derived classes distinguish "stateless
 * forward()" from "named exported step()" calling conventions, ONNX Runtime
 * has no such distinction -- every model is just a graph with named inputs
 * and outputs (session.Run()). The convention used throughout this port is
 * that every exported .onnx model has an input named "u" and an output
 * named "y"; stateful models add further named inputs/outputs (e.g. "x",
 * "x_next", "d") -- see OnnxNLLFRSimulator.
 */
class OnnxSimulatorBase
{
public:
    virtual ~OnnxSimulatorBase() = default;

    std::vector<double> u();

    void run_sim_thread(bool rt_enable = false,
                        size_t stack_size = 0,
                        size_t prefault_bytes = 0);
    void stop();

protected:
    /// Single-SharedVector-per-signal convenience overload.
    OnnxSimulatorBase(SharedVector &measurement_sv,
                      SharedVector &control_sv,
                      size_t nu, size_t ny,
                      double sampling_time_ns,
                      OnnxDtype dtype);

    /// Measurement/control I/O split across multiple SharedVectors,
    /// concatenated/split in the order given. The sizes of measurement_svs
    /// must sum to ny and the sizes of control_svs must sum to nu.
    OnnxSimulatorBase(const std::vector<SharedVector *> &measurement_svs,
                      const std::vector<SharedVector *> &control_svs,
                      size_t nu, size_t ny,
                      double sampling_time_ns,
                      OnnxDtype dtype);

    std::vector<SharedVector *> control_svs_;
    std::vector<SharedVector *> measurement_svs_;

    size_t nu_, ny_;

    std::vector<double> y_;
    std::vector<double> u_;

    OnnxDtype dtype_;
    Ort::Session nnmodel_{nullptr};
    Ort::MemoryInfo mem_info_{nullptr};

    std::vector<float> u_buf_f_; // only used if dtype_ == OnnxDtype::Float32

    double dt_sec_;

    void check_io_sizes(const char *label,
                        const std::vector<SharedVector *> &svs,
                        size_t expected_total);

    /// Loads the model, runs derived-class validation, sizes `u_`/`y_`,
    /// allocates buffers, and does a warm-up `simulate_dynamics()` call
    /// (resetting any state afterwards). Must be called explicitly from
    /// the *derived* class's own constructor body -- see the identical
    /// note on TorchSimulatorBase::init().
    void init(const char *onnx_model_name, double sampling_time_ns);

    /// Sizes u_buf_f_ if dtype_ == OnnxDtype::Float32. Derived classes
    /// override to also size their own buffers (e.g. state, disturbance),
    /// calling OnnxSimulatorBase::allocate_tensors() first.
    virtual void allocate_tensors();

    /// Casts u_ into u_buf_f_ if dtype_ == OnnxDtype::Float32 (no-op for
    /// Float64, where make_tensor() reads u_ directly). Derived classes
    /// override to also sync their own float32 shadow buffers, calling
    /// OnnxSimulatorBase::sync_input_tensors() first.
    virtual void sync_input_tensors();

    /// Runs any post-load validation specific to the derived model (e.g.
    /// checking the model's sampling time matches sampling_time_ns). No-op
    /// by default.
    virtual void validate_model() {}

    /// Resets any state the derived class carries between cycles back to
    /// its initial value; called once after the warm-up step() call in
    /// init(). No-op by default (this class has no state of its own).
    virtual void reset_state() {}

    /// Steps the model for one cycle and writes the result into y_. Pure
    /// virtual -- every concrete subclass must implement this, build its
    /// own named input/output tensors, call session.Run(), and copy the
    /// result out via copy_tensor_to(). See OnnxFeedforwardSimulator for
    /// the minimal stateless case and OnnxNLLFRSimulator::simulate_dynamics()
    /// for one that also reads a disturbance and carries state.
    virtual void simulate_dynamics() = 0;

private:
    void read_control();
    void write_measurement();

    RealtimeLoop rt_loop_;
};
