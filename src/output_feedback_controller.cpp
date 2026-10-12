#include "output_feedback_controller.hpp"

#include <algorithm>
#include <iostream>
#include <vector>
#include <string>
#include <limits>
#include <map>
#include <Eigen/Dense>

#include "shared_vector.hpp"
#include "logging_utils.hpp"

OutputFeedbackController::OutputFeedbackController(
    StateSpaceMatrices ssmatrices,
    SharedVector &measurement_sv,
    SharedVector &control_sv,
    SharedVector &output_ref_sv,
    size_t nu,
    double sampling_time_ns,
    bool enable_logging,
    const std::string &log_prefix,
    const std::map<std::string, double> &extra_metadata,
    LoggingMode logging_mode,
    double log_max_duration_s,
    const std::string &log_directory)
    : Controller(measurement_sv, control_sv, nu, sampling_time_ns),
      output_ref_sv_(output_ref_sv),
      Ad_(std::move(ssmatrices.Ad)),
      Bd_(std::move(ssmatrices.Bd)),
      Cd_(std::move(ssmatrices.Cd)),
      Dd_(std::move(ssmatrices.Dd)),
      nx_(static_cast<int>(Ad_.rows())),
      ny_ctrl_(static_cast<size_t>(Dd_.cols())),
      x_(nx_, 0.0),
      x_eigen_(Eigen::VectorXd::Zero(nx_)),
      y_eigen_(Eigen::VectorXd::Zero(ny_ctrl_)),
      u_eigen_(Eigen::VectorXd::Zero(nu_)),
      yref_eigen_(Eigen::VectorXd::Zero(ny_ctrl_)),
      yref_work_(ny_ctrl_, 0.0),
      xref_nan_(nx_, std::numeric_limits<double>::quiet_NaN())
{
    // Configure Logger
    logger_.enable(enable_logging);
    std::string final_prefix = log_prefix.empty() ? "OutputFeedback" : log_prefix;

    // Build metadata map
    std::map<std::string, std::string> metadata = {
        {"A", matrix_to_string(Ad_)},
        {"B", matrix_to_string(Bd_)},
        {"C", matrix_to_string(Cd_)},
        {"D", matrix_to_string(Dd_)}};

    for (const auto &[key, val] : extra_metadata)
    {
        metadata[key] = std::to_string(val);
    }

    logger_.init(final_prefix, nx_, ny_, nu_, this->dt(), metadata, nu_, log_directory, logging_mode,
                 log_max_duration_s);
    ctrl_logger_ = &logger_;
}

bool OutputFeedbackController::compute_control()
{
    // Consumed here rather than in request_reset() so that the control thread
    // is the only writer of the state -- see request_reset().
    if (reset_requested_.exchange(false, std::memory_order_acq_rel))
    {
        x_eigen_.setZero();
        std::fill(x_.begin(), x_.end(), 0.0);
    }

    // Only the leading ny_ctrl_ channels of y_ (the full measurement vector, which may
    // carry extra logging-only channels) feed the control law.
    y_eigen_ = Eigen::Map<Eigen::VectorXd>(y_.data(), ny_ctrl_);
    output_ref_sv_.read_into(yref_work_);
    yref_eigen_ = Eigen::Map<Eigen::VectorXd>(yref_work_.data(), ny_ctrl_);
    u_eigen_ = Cd_ * x_eigen_ + Dd_ * (yref_eigen_ - y_eigen_);
    x_eigen_ = Ad_ * x_eigen_ + Bd_ * (yref_eigen_ - y_eigen_);

    Eigen::VectorXd::Map(u_.data(), nu_) = u_eigen_;
    Eigen::VectorXd::Map(x_.data(), nx_) = x_eigen_;

    return true;
}

void OutputFeedbackController::log(int i)
{
    output_ref_sv_.read_into(yref_work_);

    if (logger_.enabled())
    {
        logger_.append_row(i, ctrl_enabled_, x_, y_, u_, u_ff_, xref_nan_, yref_work_);
    }
}
