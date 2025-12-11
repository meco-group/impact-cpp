#include "lti_statefeedback.hpp"

#include <iostream>
#include <vector>
#include <string>
#include <casadi/casadi.hpp>

#include "controller.hpp"
#include "realtime_loop.hpp"
#include "utils.hpp"
#include "logging_utils.hpp"

using namespace std;

LTIStateFeedback::LTIStateFeedback(
    std::vector<double> K,
    SharedVector &state_sv,
    SharedVector &control_sv,
    double sampling_time_ns,
    bool enable_logging)
    : Controller(state_sv, control_sv, sampling_time_ns),
      K_(K),
      enable_logging_(enable_logging)
{
    nx_ = state_sv_.size();
    nu_ = control_sv_.size();

    x_.assign(nx_, 0.0);
    u_.assign(nu_, 0.0);

    logger_.enable(enable_logging);
    logger_.init("LTI", nx_, nu_, this->dt());
}

void LTIStateFeedback::read_state()
{
    state_sv_.read_into(x_);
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

void LTIStateFeedback::apply_control()
{
    control_sv_.write(u_);
}

void LTIStateFeedback::log(int i)
{
    if (enable_logging_)
        logger_.append_row(i, x_, u_);
}
