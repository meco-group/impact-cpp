#pragma once

#include <vector>
#include <string>
#include "statefeedback_controller.hpp"
#include "estimator_base.hpp"
#include "realtime_loop.hpp"
#include "shared_vector.hpp"
#include "ctrl_logger.hpp"
#include <torch/script.h>

class TorchNnController : public StateFeedbackController
{
public:
    TorchNnController(
        const char *torch_model_name,
        SharedVector &measurement_sv,
        SharedVector &control_sv,
        EstimatorBase &state_estimator,
        size_t nx,
        size_t nu,
        double sampling_time_ns,
        bool enable_logging = false,
        const std::string &log_prefix = "");

    ~TorchNnController() = default;

private:
    CtrlLogger logger_;

    torch::jit::script::Module nnmodel_;

    // Overrides
    bool compute_control() override;
    void apply_zero_control() override;
    void log(int i) override;

    void load_torch_model(const char *torch_model_name);
};