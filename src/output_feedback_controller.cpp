#include "output_feedback_controller.hpp"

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
    const std::string &log_directory)
    : Controller(measurement_sv, control_sv, nu, sampling_time_ns),
      output_ref_sv_(output_ref_sv),
      Ad_(std::move(ssmatrices.Ad)),
      Bd_(std::move(ssmatrices.Bd)),
      Cd_(std::move(ssmatrices.Cd)),
      Dd_(std::move(ssmatrices.Dd)),
      nx_(static_cast<int>(Ad_.rows())),
      x_(nx_, 0.0),
      x_eigen_(Eigen::VectorXd::Zero(nx_)),
      y_eigen_(Eigen::VectorXd::Zero(ny_)),
      u_eigen_(Eigen::VectorXd::Zero(nu_)),
      yref_eigen_(Eigen::VectorXd::Zero(ny_))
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

    logger_.init(final_prefix, nx_, ny_, nu_, this->dt(), metadata, nu_, log_directory);
}

bool OutputFeedbackController::compute_control()
{
    y_eigen_ = Eigen::Map<Eigen::VectorXd>(y_.data(), ny_);
    yref_eigen_ = Eigen::Map<Eigen::VectorXd>(output_ref_sv_.read().data(), ny_);
    u_eigen_ = Cd_ * x_eigen_ + Dd_ * (yref_eigen_ - y_eigen_);
    x_eigen_ = Ad_ * x_eigen_ + Bd_ * (yref_eigen_ - y_eigen_);

    Eigen::VectorXd::Map(u_.data(), nu_) = u_eigen_;
    Eigen::VectorXd::Map(x_.data(), nx_) = x_eigen_;

    return true;
}

void OutputFeedbackController::log(int i)
{
    std::vector<double> yref = output_ref_sv_.read();

    if (logger_.enabled())
    {
        std::vector<double> xref_nan(nx_, std::numeric_limits<double>::quiet_NaN());

        logger_.append_row(i, ctrl_enabled_, x_, y_, u_, u_ff_, xref_nan, yref);
    }
}
