#include "controller.hpp"
#include "ctrl_logger.hpp"

#include <algorithm>
#include <cassert>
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
      rt_loop_(sampling_time_ns, "Control loop"),
      ny_(measurement_sv.size()),
      nu_(nu),
      nu_cmd_(control_sv.size()),
      y_(ny_, 0.0),
      u_(nu_, 0.0),
      u_cmd_(nu_cmd_, 0.0),
      u_min_(nu_, -std::numeric_limits<double>::infinity()),
      u_max_(nu_, std::numeric_limits<double>::infinity()),
      u_ff_(nu_, 0.0)
{
}

void Controller::set_control_mapping(std::vector<std::function<double()>> control_mapping)
{
    assert(nu_cmd_ == control_mapping.size() && "control mapping size does not match the provided Control shared vector size.");

    control_mapping_ = std::move(control_mapping);
    manual_mapping_enabled_ = true;
}

/*
Saturation limits. Given as a pair of numbers they apply to every control
input; given as vectors they are per input, which is what a plant with
differently sized actuators needs. Either way the limits are stored and the
clamping happens in the control cycle, so a limit can be set before the
thread starts or changed while it runs.
*/
void Controller::set_saturation_limits(double lower, double upper)
{
    set_saturation_limits(std::vector<double>(nu_, lower), std::vector<double>(nu_, upper));
}

void Controller::set_saturation_limits(std::vector<double> lower, std::vector<double> upper)
{
    assert(lower.size() == nu_ && upper.size() == nu_ &&
           "saturation limits must hold one entry per control input (nu).");
    for (size_t i = 0; i < nu_; ++i)
    {
        assert(lower[i] <= upper[i] && "saturation lower limit is above the upper limit.");
    }
    u_min_ = std::move(lower);
    u_max_ = std::move(upper);
}

/*
Part of the control cycle, after the control law and the feedforward and
before the mapping. With the default infinite limits this changes nothing,
which is why it can sit in the cycle unconditionally.

NaN passes through: std::clamp cannot order it, and a controller producing
NaN has a problem saturation would only hide.
*/
void Controller::saturate_control()
{
    for (size_t i = 0; i < nu_; ++i)
    {
        u_[i] = std::clamp(u_[i], u_min_[i], u_max_[i]);
    }
}

/*
The control cycle, in three phases. Calling them back to back reproduces
exactly the sequence this class has always run; a SyncLoop instead calls each
phase across all of its participants before moving on to the next, which is
what makes the measurements, the computations and the writes line up.
*/
void Controller::ctrl_sense(int)
{
    if (ctrl_logger_)
        ctrl_logger_->log_cycle_start();
    read_measurement();
}

void Controller::ctrl_compute(int)
{
    if (ctrl_enabled_)
    {
        u_.assign(nu_, 0.0);
        // The base class has always ignored this return value; subclasses
        // that care (StateFeedbackController) act on it in ctrl_actuate().
        compute_ok_ = compute_control();
        apply_feedforward();
        saturate_control();
        map_control();
    }
}

void Controller::ctrl_actuate(int i)
{
    if (ctrl_enabled_)
        apply_control();
    if (ctrl_logger_)
        ctrl_logger_->log_compute_end();
    log(i);
}

void Controller::run_ctrl_thread(bool rt_enable, size_t stack_size, size_t prefault_bytes)
{
    std::cout << "CTRL - Start control thread." << std::endl;
    if (loop_attached_)
    {
        std::cerr << "CTRL - This controller is driven by a SyncLoop; it must not also run "
                     "its own thread. Ignoring run_ctrl_thread()."
                  << std::endl;
        return;
    }
    if (!pre_thread_checks())
    {
        std::cerr << "CTRL - Realtime loop start check failed." << std::endl;
        return;
    }
    bool ok = rt_loop_.start(
        [this](int i, double dt)
        {
            ctrl_sense(i);
            ctrl_compute(i);
            ctrl_actuate(i);
        },
        80,
        rt_enable,
        RealtimeLoop::pick_rt_cpu(),
        stack_size,
        prefault_bytes);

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

void Controller::apply_feedforward()
{
    if (u_ff_sv_ptr_)
    {
        u_ff_sv_ptr_->read_into(u_ff_);
        for (size_t i = 0; i < nu_; ++i)
        {
            u_[i] += u_ff_[i];
        }
    }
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
    control_sv_.write(u_cmd_);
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
