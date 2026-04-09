#include "open_loop_controller.hpp"

#include "estimator_base.hpp"
#include "shared_vector.hpp"
#include "controller.hpp"

OpenLoopController::OpenLoopController(
    const std::vector<double> &u_sequence,
    SharedVector &measurement_sv,
    SharedVector &control_sv,
    EstimatorBase &state_estimator,
    size_t nx,
    double sampling_time_ns,
    bool enable_logging)
    : StateFeedbackController(measurement_sv, control_sv, state_estimator, nx, sampling_time_ns),
      ol_seq_(u_sequence, control_sv.size())
{
    size_t nu = control_sv.size();
    size_t ny = measurement_sv.size();

    x_.assign(nx, 0.0);
    y_.assign(ny, 0.0);
    u_.assign(nu, 0.0);

    logger_.enable(enable_logging);
    logger_.init("open_loop", nx, ny, nu, this->dt());
}

void OpenLoopController::compute_control()
{
    u_ = ol_seq_.next();
}

void OpenLoopController::log(int i)
{
    if (logger_.enabled())
    {
        logger_.append_row_state(i, 1, x_, y_, u_);
    }
}
