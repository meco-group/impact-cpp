#include "statefeedback_controller.hpp"
#include "ctrl_logger.hpp"

#include <iostream>
#include <limits>
#include <vector>

#include "controller.hpp"

StateFeedbackController::StateFeedbackController(SharedVector &measurement_sv,
                                                 SharedVector &control_sv,
                                                 EstimatorBase &state_estimator,
                                                 size_t nx,
                                                 size_t nu,
                                                 double sampling_time_ns)
    : Controller(measurement_sv, control_sv, nu, sampling_time_ns),
      state_estimator_(state_estimator),
      nx_(nx),
      x_(nx_, 0.0),
      allow_self_enable_(false),
      emergency_control_on_disable_(false)
{
    double inf = std::numeric_limits<double>::infinity();
    x_lb_.assign(nx_, -inf);
    x_ub_.assign(nx_, inf);
    x_dz_lb_.assign(nx_, inf);
    x_dz_ub_.assign(nx_, inf);
    deadzone_condition_mode_ = ConditionMode::ALL;
}

void StateFeedbackController::allow_self_enable(bool allow)
{
    allow_self_enable_ = allow;
}

void StateFeedbackController::emergency_control_on_disable(bool zeros_on_disable)
{
    emergency_control_on_disable_ = zeros_on_disable;
}

void StateFeedbackController::set_state_bounds(std::vector<double> x_lb, std::vector<double> x_ub)
{
    x_lb_ = std::move(x_lb);
    x_ub_ = std::move(x_ub);
}

bool StateFeedbackController::check_state_bounds()
{
    const std::vector<double> &xhat = state_estimator_.xhat();
    bool violation = false;

    for (size_t i = 0; i < xhat.size(); ++i)
    {
        if (xhat[i] < x_lb_[i] || xhat[i] > x_ub_[i])
        {
            violation = true;
            break;
        }
    }
    if (violation)
    {
        // std::cout << "Violated state bounds, disabling." << std::endl;
        this->disable();
        u_.assign(nu_, 0.0);
        if (emergency_control_on_disable_)
            apply_emergency_control();
    }
    return violation;
}

void StateFeedbackController::set_deadzone(std::vector<double> x_dz_lb, std::vector<double> x_dz_ub, ConditionMode deadzone_condition_mode)
{
    const std::vector<double> &xhat = state_estimator_.xhat();
    assert(xhat.size() == x_dz_lb.size() && "xhat size and deadzone lower bound size are incompatible.");
    assert(xhat.size() == x_dz_ub.size() && "xhat size and deadzone upper bound size are incompatible.");

    x_dz_lb_ = std::move(x_dz_lb);
    x_dz_ub_ = std::move(x_dz_ub);
    deadzone_condition_mode_ = deadzone_condition_mode;
}

bool StateFeedbackController::check_deadzone()
{
    const std::vector<double> &xhat = state_estimator_.xhat();

    bool is_inside_deadzone = false;

    if (deadzone_condition_mode_ == ConditionMode::ALL)
    {
        is_inside_deadzone = true;
        for (size_t i = 0; i < x_dz_lb_.size(); ++i)
        {
            if (xhat[i] < x_dz_lb_[i] || xhat[i] > x_dz_ub_[i])
            {
                is_inside_deadzone = false;
                break;
            }
        }
    }
    else // ConditionMode::ANY
    {
        is_inside_deadzone = false;
        for (size_t i = 0; i < x_dz_lb_.size(); ++i)
        {
            if (xhat[i] >= x_dz_lb_[i] && xhat[i] <= x_dz_ub_[i])
            {
                is_inside_deadzone = true;
                break;
            }
        }
    }

    if (is_inside_deadzone)
    {
        // std::cout << "Entered deadzone, disabling." << std::endl;
        this->disable();
        u_.assign(nu_, 0.0);
        if (emergency_control_on_disable_)
            apply_emergency_control();
    }
    return is_inside_deadzone;
}

void StateFeedbackController::check_states()
{
    if (check_state_bounds())
        return;
    if (check_deadzone())
        return;
    if (allow_self_enable_)
        this->enable();
}

void StateFeedbackController::run_ctrl_thread(bool rt_enable, size_t stack_size, size_t prefault_bytes)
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
            if (ctrl_logger_)
                ctrl_logger_->log_cycle_start();
            read_measurement();
            update_state_estimate();
            check_states();
            if (ctrl_enabled_)
            {
                u_.assign(nu_, 0.0);
                if (compute_control())
                {
                    apply_feedforward();
                    map_control();
                    apply_control();
                }
                else
                {
                    std::cerr << "CTRL - Control computation failed at iteration " << i << std::endl;
                    apply_emergency_control();
                }
            }
            if (ctrl_logger_)
                ctrl_logger_->log_compute_end();
            log(i);
        },
        80,
        rt_enable,
        RealtimeLoop::pick_rt_cpu(),
        stack_size,
        prefault_bytes);

    if (!ok)
        std::cerr << "CTRL - Failed to start realtime loop!" << std::endl;
}

void StateFeedbackController::update_state_estimate()
{
    state_estimator_.update(u_, y_);
    x_ = state_estimator_.xhat();
}
