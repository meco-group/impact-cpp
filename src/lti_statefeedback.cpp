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
    SharedVector &state_ref_sv,
    EstimatorBase &state_estimator,
    size_t nx,
    double sampling_time_ns,
    bool enable_logging)
    : Controller(measurement_sv, control_sv, state_estimator, nx, sampling_time_ns),
      K_(std::move(K)), state_ref_sv_(state_ref_sv)
{
    vector<double> xhat = state_estimator.xhat();
    cout << "LTI SF: " << xhat[0] << " " << xhat[1] << " " << xhat[2] << " " << xhat[3] << endl;

    logger_.enable(enable_logging);
    logger_.init("LTI", nx_, ny_, nu_, this->dt(), K_);
}

void LTIStateFeedback::compute_control()
{
    std::vector<double> xref = state_ref_sv_.read();
    for (int i = 0; i < nu_; ++i)
    {
        double sum = 0.0;
        for (int j = 0; j < nx_; ++j)
            sum -= K_[i * nx_ + j] * (x_[j] - xref[j]);
        u_[i] = sum;
    }
}

void LTIStateFeedback::log(int i)
{
    std::vector<double> xref = state_ref_sv_.read();
    if (logger_.enabled())
        logger_.append_row(i, x_, y_, u_, xref);
}
