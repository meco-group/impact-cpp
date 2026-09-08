#pragma once

#include "onnx_simulator_base.hpp"

/**
 * @brief Simulator for a plain, stateless ONNX model: output `y` = model("u").
 * The ONNX Runtime counterpart of TorchFeedforwardSimulator.
 *
 * The minimal concrete case of OnnxSimulatorBase: no state, no inputs
 * beyond `u`. The model is expected to have exactly one input, named "u",
 * and one output, named "y" (the convention used by
 * test/make_test_feedforward_model_onnx.py).
 *
 * If a model needs state or extra inputs, don't bend this class to fit --
 * subclass OnnxSimulatorBase directly and implement simulate_dynamics()
 * with whatever named inputs/outputs it needs (and override
 * allocate_tensors()/sync_input_tensors()/reset_state() as needed), the
 * way OnnxNLLFRSimulator does.
 */
class OnnxFeedforwardSimulator : public OnnxSimulatorBase
{
public:
    /// Single-SharedVector-per-signal convenience overload.
    OnnxFeedforwardSimulator(const char *onnx_model_name,
                             SharedVector &measurement_sv,
                             SharedVector &control_sv,
                             size_t nu, size_t ny,
                             double sampling_time_ns = CYCLE_NS_SIM,
                             OnnxDtype dtype = OnnxDtype::Float64);

    /// Measurement/control I/O split across multiple SharedVectors,
    /// concatenated/split in the order given. The sizes of measurement_svs
    /// must sum to ny and the sizes of control_svs must sum to nu.
    OnnxFeedforwardSimulator(const char *onnx_model_name,
                             const std::vector<SharedVector *> &measurement_svs,
                             const std::vector<SharedVector *> &control_svs,
                             size_t nu, size_t ny,
                             double sampling_time_ns = CYCLE_NS_SIM,
                             OnnxDtype dtype = OnnxDtype::Float64);

protected:
    /// Syncs u_ into the "u" input tensor and runs the session's default
    /// "u" -> "y" graph.
    void simulate_dynamics() override;
};
