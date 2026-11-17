#include "q_filter_dob.hpp"

#include <limits>
#include <map>
#include "logging_utils.hpp"

QFilterDOB::QFilterDOB(
    SharedVector &measurement_sv,
    SharedVector &u_fb_sv,
    SharedVector &u_sv,
    size_t nu,
    StateSpaceMatrices Fu_ss,
    StateSpaceMatrices Fy_ss,
    double sampling_time_ns,
    bool enable_logging,
    const std::string &log_prefix,
    LoggingMode logging_mode,
    double log_max_duration_s)
    : DisturbanceObserverBase(measurement_sv, u_fb_sv, u_sv, nu, sampling_time_ns),
      Au_(std::move(Fu_ss.Ad)), Bu_(std::move(Fu_ss.Bd)),
      Cu_(std::move(Fu_ss.Cd)), Du_(std::move(Fu_ss.Dd)),
      Ay_(std::move(Fy_ss.Ad)), By_(std::move(Fy_ss.Bd)),
      Cy_(std::move(Fy_ss.Cd)), Dy_(std::move(Fy_ss.Dd)),
      xu_e_(Eigen::VectorXd::Zero(Au_.cols())),
      xy_e_(Eigen::VectorXd::Zero(Ay_.cols())),
      xu_(Au_.cols(), 0.0),
      xy_(Ay_.cols(), 0.0),
      Fu_out_(Cu_.rows()),
      Fy_out_(Cy_.rows()),
      u_total_(nu)
{
    logger_.enable(enable_logging);
    std::string prefix = log_prefix.empty() ? "QFilterDOB" : log_prefix;

    std::map<std::string, std::string> metadata = {
        {"Au", matrix_to_string(Au_)}, {"Bu", matrix_to_string(Bu_)}, {"Cu", matrix_to_string(Cu_)}, {"Du", matrix_to_string(Du_)}, {"Ay", matrix_to_string(Ay_)}, {"By", matrix_to_string(By_)}, {"Cy", matrix_to_string(Cy_)}, {"Dy", matrix_to_string(Dy_)}};

    size_t nx_log = xu_.size() + xy_.size();
    x_log_work_.resize(nx_log);
    xref_nan_.assign(nx_log, std::numeric_limits<double>::quiet_NaN());
    yref_nan_.assign(ny_, std::numeric_limits<double>::quiet_NaN());

    logger_.init(prefix, nx_log, ny_, nu_, this->dt(), metadata, 0, "" /*log_directory*/, logging_mode, log_max_duration_s);
    ctrl_logger_ = &logger_;
}

bool QFilterDOB::compute_control()
{
    auto u_fb_e = Eigen::Map<const Eigen::VectorXd>(u_fb_.data(), u_fb_.size());
    auto y_e = Eigen::Map<const Eigen::VectorXd>(y_.data(), ny_);

    // Input filter
    Fu_out_.noalias() = Cu_ * xu_e_ + Du_ * u_fb_e;
    xu_e_ = Au_ * xu_e_ + Bu_ * u_fb_e;

    // Output filter
    Fy_out_.noalias() = Cy_ * xy_e_ + Dy_ * y_e;
    xy_e_ = Ay_ * xy_e_ + By_ * y_e;

    // DOB output = Fu * u_fb + Fy * y
    u_total_.noalias() = Fu_out_ + Fy_out_;
    Eigen::VectorXd::Map(u_.data(), nu_) = u_total_;

    // Store the internal filter state
    Eigen::VectorXd::Map(xu_.data(), xu_e_.size()) = xu_e_;
    Eigen::VectorXd::Map(xy_.data(), xy_e_.size()) = xy_e_;

    return true;
}

void QFilterDOB::log(int i)
{
    if (!logger_.enabled())
        return;

    std::copy(xu_.begin(), xu_.end(), x_log_work_.begin());
    std::copy(xy_.begin(), xy_.end(), x_log_work_.begin() + xu_.size());

    logger_.append_row(i, ctrl_enabled_, x_log_work_, y_, u_, xref_nan_, yref_nan_);
}
