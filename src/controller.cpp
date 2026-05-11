#include "controller.hpp"

#include <iostream>
#include <limits>
#include <vector>

Controller::Controller(SharedVector &measurement_sv,
                       SharedVector &control_sv,
                       double sampling_time_ns)
    : ctrl_enabled_(true),
      measurement_sv_(measurement_sv),
      control_sv_(control_sv),
      rt_loop_(sampling_time_ns),
      ny_(measurement_sv.size()),
      nu_(control_sv.size()),
      y_(ny_, 0.0),
      u_(nu_, 0.0),
      u_ff_(nu_, 0.0)
{
}

void Controller::run_ctrl_thread(bool rt_enable)
{
    std::cout << "CTRL - Start control thread." << std::endl;
    bool ok = rt_loop_.start(
        [this](int i, double dt)
        {
            read_measurement();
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

void Controller::set_feedforward(SharedVector &u_ff_sv)
{
    u_ff_sv_ptr_ = &u_ff_sv;
    u_ff_.assign(nu_, 0.0);
}

void Controller::read_measurement()
{
    measurement_sv_.read_into(y_);
}

void Controller::apply_control()
{
    if (u_ff_sv_ptr_)
    {
        u_ff_sv_ptr_->read_into(u_ff_);
        std::vector<double> u_total(nu_);
        for (size_t i = 0; i < nu_; i++)
            u_total[i] = u_[i] + u_ff_[i];
        control_sv_.write(u_total);
    }
    else
    {
        control_sv_.write(u_);
    }
}

/*
By default, in case of emergency: apply zeros. User should implement
different recovery behavior if required.
*/
void Controller::apply_emergency_control()
{
    apply_zero_control();
}

void Controller::apply_zero_control()
{
    std::fill(u_.begin(), u_.end(), 0.0);
    this->apply_control();
}

void Controller::stop()
{
    std::cout << "CTRL - User called stop: shutting down." << std::endl;
    rt_loop_.stop();
}

void Controller::log(int) {}
