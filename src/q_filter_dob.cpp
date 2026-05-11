#include "q_filter_dob.hpp"

#include <limits>
#include <map>
#include "logging_utils.hpp"

QFilterDOB::QFilterDOB(
    SharedVector &measurement_sv,
    SharedVector &u_applied_sv,
    SharedVector &u_ff_sv,
    StateSpaceMatrices q_ss,
    StateSpaceMatrices l_ss,
    double sampling_time_ns,
    bool enable_logging,
    const std::string &log_prefix)
    : DisturbanceObserverBase(measurement_sv, u_applied_sv, u_ff_sv, sampling_time_ns),
      Aq_(std::move(q_ss.Ad)), Bq_(std::move(q_ss.Bd)),
      Cq_(std::move(q_ss.Cd)), Dq_(std::move(q_ss.Dd)),
      Al_(std::move(l_ss.Ad)), Bl_(std::move(l_ss.Bd)),
      Cl_(std::move(l_ss.Cd)), Dl_(std::move(l_ss.Dd)),
      xq_(Eigen::VectorXd::Zero(Aq_.rows())),
      xl_(Eigen::VectorXd::Zero(Al_.rows())),
      xq_std_(Aq_.rows(), 0.0),
      xl_std_(Al_.rows(), 0.0)
{
    logger_.enable(enable_logging);
    std::string prefix = log_prefix.empty() ? "QFilterDOB" : log_prefix;

    std::map<std::string, std::string> metadata = {
        {"Aq", matrix_to_string(Aq_)}, {"Bq", matrix_to_string(Bq_)}, {"Cq", matrix_to_string(Cq_)}, {"Dq", matrix_to_string(Dq_)}, {"Al", matrix_to_string(Al_)}, {"Bl", matrix_to_string(Bl_)}, {"Cl", matrix_to_string(Cl_)}, {"Dl", matrix_to_string(Dl_)}};

    size_t nx_log = xq_.size() + xl_.size();
    logger_.init(prefix, nx_log, ny_, nu_, this->dt(), metadata);
}

bool QFilterDOB::compute_control()
{
    Eigen::VectorXd u_e = Eigen::Map<Eigen::VectorXd>(u_applied_.data(), u_applied_.size());
    Eigen::VectorXd y_e = Eigen::Map<Eigen::VectorXd>(y_.data(), ny_);

    // Q(z) * u_applied
    Eigen::VectorXd q_out = Cq_ * xq_ + Dq_ * u_e;
    xq_ = Aq_ * xq_ + Bq_ * u_e;

    // L(z) * y  where L(z) = Q(z) * P_n^{-1}(z)
    Eigen::VectorXd l_out = Cl_ * xl_ + Dl_ * y_e;
    xl_ = Al_ * xl_ + Bl_ * y_e;

    Eigen::VectorXd::Map(u_.data(), nu_) = q_out - l_out;

    Eigen::VectorXd::Map(xq_std_.data(), xq_.size()) = xq_;
    Eigen::VectorXd::Map(xl_std_.data(), xl_.size()) = xl_;

    return true;
}

void QFilterDOB::log(int i)
{
    if (!logger_.enabled())
        return;

    std::vector<double> x_log;
    x_log.insert(x_log.end(), xq_std_.begin(), xq_std_.end());
    x_log.insert(x_log.end(), xl_std_.begin(), xl_std_.end());

    size_t nx_log = x_log.size();
    std::vector<double> xref_nan(nx_log, std::numeric_limits<double>::quiet_NaN());
    std::vector<double> yref_nan(ny_, std::numeric_limits<double>::quiet_NaN());

    logger_.append_row(i, ctrl_enabled_, x_log, y_, u_, xref_nan, yref_nan);
}
