#include "open_loop_controller.hpp"

#include <limits>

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

bool OpenLoopController::compute_control()
{
    u_ = ol_seq_.next();
    return true;
}

void OpenLoopController::log(int i)
{
    if (logger_.enabled())
    {
        std::vector<double> xref_nan(nx_, std::numeric_limits<double>::quiet_NaN());
        std::vector<double> yref_nan(ny_, std::numeric_limits<double>::quiet_NaN());
        logger_.append_row(i, 1, x_, y_, u_, xref_nan, yref_nan);
    }
}
