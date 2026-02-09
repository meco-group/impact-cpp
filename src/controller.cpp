#include "controller.hpp"

#include <iostream>
#include <limits>
#include <vector>

Controller::Controller(SharedVector &measurement_sv,
                       SharedVector &control_sv,
                       EstimatorBase &state_estimator,
                       size_t nx,
                       double sampling_time_ns)
    : ctrl_enabled_(true),
      measurement_sv_(measurement_sv),
      control_sv_(control_sv),
      rt_loop_(sampling_time_ns),
      state_estimator_(state_estimator),
      nx_(nx),
      ny_(measurement_sv.size()),
      nu_(control_sv.size()),
      x_(nx_, 0.0),
      y_(ny_, 0.0),
      u_(nu_, 0.0)
{
    double inf = std::numeric_limits<double>::infinity();
    x_lb_.assign(nx_, -inf);
    x_ub_.assign(nx_, inf);
}

void Controller::set_state_bounds(std::vector<double> x_lb, std::vector<double> x_ub)
{
    x_lb_ = std::move(x_lb);
    x_ub_ = std::move(x_ub);
}

void Controller::check_state_bounds()
{
    const std::vector<double> &xhat = state_estimator_.xhat();
    bool violation = false;

    for (size_t i = 0; i < xhat.size(); ++i)
    {
        if (xhat[i] < x_lb_[i] || xhat[i] > x_ub_[i])
        {
            violation = true;

            std::cerr << "SAFETY TRIP: State [" << i << "] value " << xhat[i]
                      << " exceeded bounds [" << x_lb_[i] << ", " << x_ub_[i] << "]" << std::endl;
            break;
        }
    }
    if (violation)
    {
        this->disable();
        apply_emergency_control();
    }
    else
    {
        this->enable();
    }
}

void Controller::run_ctrl_thread(bool rt_enable)
{
    std::cout << "CTRL - Start control thread." << std::endl;
    bool ok = rt_loop_.start(
        [this](int i, double dt)
        {
            read_measurement();
            update_state_estimate();
            check_state_bounds();
            if (ctrl_enabled_)
            {
                compute_control();
                apply_control();
            }
            log(i);
        },
        80,
        rt_enable);

    if (!ok)
        std::cerr << "CTRL - Failed to start realtime loop!" << std::endl;
}

void Controller::read_measurement()
{
    measurement_sv_.read_into(y_);
}

void Controller::update_state_estimate()
{
    state_estimator_.update(u_, y_);
    x_ = state_estimator_.xhat();
}

void Controller::apply_control()
{
    control_sv_.write(u_);
}

/*
By default, in case of emergency: apply zeros. User should implement
different recovery behavior if required.
*/
void Controller::apply_emergency_control()
{
    for (size_t i = 0; i < u_.size(); ++i)
    {
        u_[i] = 0;
    }
    this->apply_control();
}

void Controller::stop()
{
    std::cout << "CTRL - User called stop: shutting down." << std::endl;
    rt_loop_.stop();
}

void Controller::log(int) {}
