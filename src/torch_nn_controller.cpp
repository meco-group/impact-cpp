#include "torch_nn_controller.hpp"

#include <iostream>
#include <vector>
#include <string>

#include "statefeedback_controller.hpp"
#include "estimator_base.hpp"
#include "realtime_loop.hpp"
#include "utils.hpp"
#include "logging_utils.hpp"

using namespace std;

TorchNnController::TorchNnController(
    const char *torch_model_name,
    SharedVector &measurement_sv,
    SharedVector &control_sv,
    EstimatorBase &state_estimator,
    size_t nx,
    size_t nu,
    double sampling_time_ns,
    bool enable_logging,
    const std::string &log_prefix)
    : StateFeedbackController(measurement_sv, control_sv, state_estimator, nx, nu, sampling_time_ns)
{
    nnmodel_ = load_torch_model(torch_model_name);

    allocate_opt_vars();

    logger_.enable(enable_logging);
    std::string final_prefix = log_prefix.empty() ? std::string(impact_lib_name) : log_prefix;
    logger_.init(final_prefix, nx_, ny_, nu_, nx_opt_, nu_opt_, this->dt());
    ctrl_logger_ = &logger_;
}

void TorchNnController::load_torch_model(const char *torch_model_name)
{
    // Implementation for loading Torch model
}

bool TorchNnController::compute_control()
{
    // Implementation for computing control
    return true;
}

void TorchNnController::apply_zero_control()
{

    this->apply_control();
}

void TorchNnController::log(int i)
{
    if (logger_.enabled())
    {
        logger_.append_row(i, ctrl_enabled_, x_, y_, u_);
    }
}
