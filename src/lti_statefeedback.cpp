#include "lti_statefeedback.hpp"

#include <iostream>
#include <vector>
#include <string>
#include <casadi/casadi.hpp>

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
    : K_(K),
      state_sv_(state_sv),
      control_sv_(control_sv),
      rt_loop_(sampling_time_ns),
      enable_logging_(enable_logging)
{
    nx_ = state_sv_.size();
    nu_ = control_sv_.size();

    x_.assign(nx_, 0.0);
    u_.assign(nu_, 0.0);

    cout << "nx: " << nx_ << ", nu: " << nu_ << endl;
    logger_.enable(enable_logging);
    logger_.init("LTI", nx_, nu_, this->dt());
}

LTIStateFeedback::~LTIStateFeedback() {}

const std::vector<double> LTIStateFeedback::x() const { return x_; }
const std::vector<double> LTIStateFeedback::u() const { return u_; }
const double LTIStateFeedback::dt() const { return rt_loop_.cycle_sec(); };

void LTIStateFeedback::run_ctrl_thread(bool rt_enable)
{
    cout << "CTRL - Start control thread." << endl;

    bool rt_loop_running = rt_loop_.start(
        [this](int i, double dt)
        {
            cout << x_.size() << endl;
            read_state();
            control_law();
            apply_control();
            logger_.append_row(i, x_, u_);
        },
        80, rt_enable);
    if (!rt_loop_running)
    {
        cerr << "CTRL - Failed to start realtime loop! Do you need root privileges?" << endl;
    }
}

void LTIStateFeedback::read_state()
{

    cout << state_sv_.size() << endl;
    cout << x_.size() << endl;
    state_sv_.read_into(x_);
}

void LTIStateFeedback::control_law()
{
    // u = - K * x
    for (int i = 0; i < nu_; ++i)
    {
        double sum = 0.0;
        for (int j = 0; j < nx_; ++j)
        {
            sum -= K_[i * nx_ + j] * x_[j];
        }
        u_[i] = sum;
    }
}

void LTIStateFeedback::apply_control()
{
    control_sv_.write(u_);
}

void LTIStateFeedback::stop()
{
    cout << "CTRL - User called stop: shutting down." << endl;
    rt_loop_.stop();
}