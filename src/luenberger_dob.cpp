#include "luenberger_dob.hpp"

#include <limits>
#include <map>
#include "logging_utils.hpp"

LuenbergerDOB::LuenbergerDOB(
    SharedVector &measurement_sv,
    SharedVector &u_fb_sv,
    SharedVector &u_sv,
    size_t nu,
    const Eigen::MatrixXd &A_aug,
    const Eigen::MatrixXd &B_aug,
    const Eigen::MatrixXd &C_aug,
    const Eigen::MatrixXd &L,
    const Eigen::MatrixXd &C_d,
    double sampling_time_ns,
    bool enable_logging,
    const std::string &log_prefix)
    : DisturbanceObserverBase(measurement_sv, u_fb_sv, u_sv, nu, sampling_time_ns),
      A_aug_(A_aug), B_aug_(B_aug), C_aug_(C_aug), L_(L), C_d_(C_d),
      x_hat_(Eigen::VectorXd::Zero(A_aug.rows())),
      x_log_(A_aug.rows(), 0.0)
{
    logger_.enable(enable_logging);
    std::string prefix = log_prefix.empty() ? "LuenbergerDOB" : log_prefix;

    std::map<std::string, std::string> metadata = {
        {"A_aug", matrix_to_string(A_aug_)},
        {"B_aug", matrix_to_string(B_aug_)},
        {"C_aug", matrix_to_string(C_aug_)},
        {"L", matrix_to_string(L_)},
        {"C_d", matrix_to_string(C_d_)}};

    logger_.init(prefix, x_log_.size(), ny_, nu_, this->dt(), metadata);
}

bool LuenbergerDOB::compute_control()
{
    Eigen::VectorXd u_fb_e = Eigen::Map<Eigen::VectorXd>(u_fb_.data(), u_fb_.size());
    Eigen::VectorXd y_e = Eigen::Map<Eigen::VectorXd>(y_.data(), ny_);

    // Innovation
    Eigen::VectorXd innovation = y_e - C_aug_ * x_hat_;

    // Extract disturbance estimate from current state before propagating
    Eigen::VectorXd d_hat = C_d_ * x_hat_;

    // Total control: cancel estimated disturbance
    Eigen::VectorXd u_total = u_fb_e - d_hat;
    Eigen::VectorXd::Map(u_.data(), nu_) = u_total;

    // Propagate observer to next step
    x_hat_ = A_aug_ * x_hat_ + B_aug_ * u_total + L_ * innovation;

    // Store state for logging
    Eigen::VectorXd::Map(x_log_.data(), x_hat_.size()) = x_hat_;

    return true;
}

void LuenbergerDOB::log(int i)
{
    if (!logger_.enabled())
        return;

    size_t nx_log = x_log_.size();
    std::vector<double> xref_nan(nx_log, std::numeric_limits<double>::quiet_NaN());
    std::vector<double> yref_nan(ny_, std::numeric_limits<double>::quiet_NaN());

    logger_.append_row(i, ctrl_enabled_, x_log_, y_, u_, xref_nan, yref_nan);
}
