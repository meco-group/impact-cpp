#include "controller.hpp"

#include <iostream>
#include <limits>
#include <vector>
#include <functional>

Controller::Controller(SharedVector &measurement_sv,
                       SharedVector &control_sv,
                       size_t nu,
                       double sampling_time_ns)
    : ctrl_enabled_(true),
      manual_mapping_enabled_(false),
      measurement_sv_(measurement_sv),
      control_sv_(control_sv),
      rt_loop_(sampling_time_ns),
      ny_(measurement_sv.size()),
      nu_(nu),
      nu_cmd_(control_sv.size()),
      y_(ny_, 0.0),
      u_(nu_, 0.0),
      u_cmd_(nu_cmd_, 0.0),
      u_ff_(nu_, 0.0)
{
}

void Controller::set_control_mapping(std::vector<std::function<double()>> control_mapping)
{
    assert(nu_cmd_ == control_mapping.size() && "control mapping size does not match the provided Control shared vector size.");

    control_mapping_ = std::move(control_mapping);
    manual_mapping_enabled_ = true;
}

void Controller::set_control_mapping(std::vector<std::function<double()>> control_mapping)
{
    assert(nu_cmd_ == control_mapping.size() && "control mapping size does not match the provided Control shared vector size.");

    control_mapping_ = std::move(control_mapping);
    manual_mapping_enabled_ = true;
}

void Controller::run_ctrl_thread(bool rt_enable)
{
    std::cout << "CTRL - Start control thread." << std::endl;
    if (!pre_thread_checks())
    {
        std::cerr << "CTRL - Realtime loop start check failed." << std::endl;
        return;
    }
    bool ok = rt_loop_.start(
        [this](int i, double dt)
        {
            read_measurement();
            if (ctrl_enabled_)
            {
                compute_control();
                map_control();
                apply_control();
            }
            log(i);
        },
        80,
        rt_enable);

    if (!ok)
        std::cerr << "CTRL - Failed to start realtime loop!" << std::endl;
}

bool Controller::pre_thread_checks()
{
    if (!manual_mapping_enabled_ && (nu_ != nu_cmd_))
    {
        std::cerr << "CTRL - Number of control inputs (nu) does not match the size of the control shared vector (nu_cmd). Either provide a suitable control mapping or ensure nu matches the control shared vector size." << std::endl;
        return false;
    }

    // ... add additional checks if required.

    return true;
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

void Controller::map_control()
{
    if (manual_mapping_enabled_)
    {
        for (size_t i = 0; i < nu_cmd_; ++i)
        {
            u_cmd_[i] = control_mapping_[i]();
        }
    }
    else
    {
        std::copy(u_.begin(), u_.end(), u_cmd_.begin());
    }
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
    std::fill(u_cmd_.begin(), u_cmd_.end(), 0.0);
    this->apply_control();
}

void Controller::stop()
{
    std::cout << "CTRL - User called stop: shutting down." << std::endl;
    rt_loop_.stop();
}

void Controller::log(int) {}
