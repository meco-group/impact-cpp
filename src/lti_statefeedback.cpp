#include "lti_statefeedback.hpp"

#include <iostream>
#include <vector>
#include <string>
#include <casadi/casadi.hpp>

#include "controller.hpp"
#include "estimator_base.hpp"
#include "realtime_loop.hpp"
#include "utils.hpp"
#include "logging_utils.hpp"

using namespace std;

LTIStateFeedback::LTIStateFeedback(
    std::vector<double> K,
    SharedVector &measurement_sv,
    SharedVector &control_sv,
    EstimatorBase &state_estimator,
    size_t nx,
    double sampling_time_ns,
    bool enable_logging)
    : Controller(measurement_sv, control_sv, state_estimator, nx, sampling_time_ns),
      K_(std::move(K))
{
    logger_.enable(enable_logging);
    logger_.init("LTI", nx_, ny_, nu_, this->dt(), K_);
}

void LTIStateFeedback::compute_control()
{
    for (int i = 0; i < nu_; ++i)
    {
        double sum = 0.0;
        for (int j = 0; j < nx_; ++j)
            sum -= K_[i * nx_ + j] * x_[j];
        u_[i] = sum;
    }
}

void LTIStateFeedback::log(int i)
{
    if (logger_.enabled())
        logger_.append_row(i, x_, y_, u_);
}
