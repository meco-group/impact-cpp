#include "lti_statefeedback.hpp"

#include <iostream>
#include <vector>
#include <string>
#include <limits>
#include <casadi/casadi.hpp>

#include "statefeedback_controller.hpp"
#include "estimator_base.hpp"
#include "realtime_loop.hpp"
#include "utils.hpp"
#include "logging_utils.hpp"

using namespace std;

LTIStateFeedback::LTIStateFeedback(
    std::vector<double> K,
    SharedVector &measurement_sv,
    SharedVector &control_sv,
    SharedVector &state_ref_sv,
    EstimatorBase &state_estimator,
    size_t nx,
    size_t nu,
    double sampling_time_ns,
    bool enable_logging,
    const std::string &log_prefix,
    std::map<std::string, std::string> metadata,
    LoggingMode logging_mode,
    double log_max_duration_s)
    : StateFeedbackController(measurement_sv, control_sv, state_estimator, nx, nu, sampling_time_ns),
      K_(std::move(K)), state_ref_sv_(state_ref_sv)
{
    vector<double> xhat = state_estimator.xhat();

    xref_.assign(nx_, 0.0);
    yref_nan_.assign(ny_, std::numeric_limits<double>::quiet_NaN());

    logger_.enable(enable_logging);
    std::string final_prefix = log_prefix.empty() ? std::string("LTI") : log_prefix;

    if (metadata.empty())
        metadata = {{"K", vector_to_string(K_)}};

    logger_.init(final_prefix, nx_, ny_, nu_, this->dt(), metadata, 0, "" /*log_directory*/, logging_mode, log_max_duration_s);
    ctrl_logger_ = &logger_;
}

bool LTIStateFeedback::compute_control()
{
    state_ref_sv_.read_into(xref_);
    for (int i = 0; i < nu_; ++i)
    {
        double sum = 0.0;
        for (int j = 0; j < nx_; ++j)
            sum -= K_[i * nx_ + j] * (x_[j] - xref_[j]);
        u_[i] = sum;
    }

    return true;
}

void LTIStateFeedback::log(int i)
{
    state_ref_sv_.read_into(xref_);
    if (logger_.enabled())
    {
        logger_.append_row(i, ctrl_enabled_, x_, y_, u_, xref_, yref_nan_);
    }
}
