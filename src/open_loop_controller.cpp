#include "open_loop_controller.hpp"

#include <limits>
#include <string>

#include "estimator_base.hpp"
#include "shared_vector.hpp"
#include "controller.hpp"

OpenLoopController::OpenLoopController(
    const std::vector<double> &u_sequence,
    SharedVector &measurement_sv,
    SharedVector &control_sv,
    EstimatorBase &state_estimator,
    size_t nx,
    size_t nu,
    double sampling_time_ns,
    bool enable_logging,
    const std::string &log_prefix,
    const std::string &log_directory)
    : StateFeedbackController(measurement_sv, control_sv, state_estimator, nx, nu, sampling_time_ns),
      ol_seq_(u_sequence, control_sv.size())
{
    size_t ny = measurement_sv.size();

    x_.assign(nx, 0.0);
    y_.assign(ny, 0.0);
    u_.assign(nu, 0.0);

    logger_.enable(enable_logging);
    std::string final_prefix = log_prefix.empty() ? std::string("open_loop") : log_prefix;

    logger_.init(final_prefix, nx, ny, nu, this->dt(), {}, 0, log_directory);
}

bool OpenLoopController::compute_control()
{
    // repeat periodically
    if (ol_seq_.done())
    {
        ol_seq_.reset();
    }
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
