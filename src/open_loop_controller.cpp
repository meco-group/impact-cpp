#include "open_loop_controller.hpp"

OpenLoopController::OpenLoopController(
    const std::vector<double> &u_sequence,
    SharedVector &state_sv,
    SharedVector &control_sv,
    double sampling_time_ns,
    bool enable_logging)
    : Controller(state_sv, control_sv, sampling_time_ns),
      seq_(u_sequence, control_sv.size()),
      enable_logging_(enable_logging)
{
    int nx = state_sv.size();
    int nu = control_sv.size();

    x_.assign(nx, 0.0);
    u_.assign(nu, 0.0);

    logger_.enable(enable_logging_);
    logger_.init("open_loop", nx, nu, this->dt());
}

void OpenLoopController::read_state()
{
    state_sv_.read_into(x_);
}

void OpenLoopController::compute_control()
{
    u_ = seq_.next(); // returns zeros when finished
}

void OpenLoopController::apply_control()
{
    control_sv_.write(u_);
}

void OpenLoopController::log(int i)
{
    if (enable_logging_)
        logger_.append_row(i, x_, u_);
}
