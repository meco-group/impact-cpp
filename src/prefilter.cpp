#include "prefilter.hpp"

#include <algorithm>
#include <cassert>
#include <limits>
#include <map>

#include "logging_utils.hpp"

Prefilter::Prefilter(
    StateSpaceMatrices F_ss,
    SharedVector &measurement_sv,
    SharedVector &output_ref_sv,
    SharedVector &measurement_filtered_sv,
    SharedVector &output_ref_filtered_sv,
    double sampling_time_ns,
    bool enable_logging,
    const std::string &log_prefix,
    const std::map<std::string, double> &extra_metadata,
    LoggingMode logging_mode,
    double log_max_duration_s)
    : Controller(measurement_sv, measurement_filtered_sv,
                 static_cast<size_t>(F_ss.Dd.rows()), sampling_time_ns),
      Ad_(std::move(F_ss.Ad)),
      Bd_(std::move(F_ss.Bd)),
      Cd_(std::move(F_ss.Cd)),
      Dd_(std::move(F_ss.Dd)),
      nx_(static_cast<size_t>(Ad_.rows())),
      nf_in_(static_cast<size_t>(Dd_.cols())),
      nf_(static_cast<size_t>(Dd_.rows())),
      output_ref_sv_(output_ref_sv),
      output_ref_filtered_sv_(output_ref_filtered_sv),
      xy_e_(Eigen::VectorXd::Zero(nx_)),
      xr_e_(Eigen::VectorXd::Zero(nx_)),
      x_next_e_(Eigen::VectorXd::Zero(nx_)),
      y_e_(Eigen::VectorXd::Zero(nf_in_)),
      r_e_(Eigen::VectorXd::Zero(nf_in_)),
      yf_e_(Eigen::VectorXd::Zero(nf_)),
      rf_e_(Eigen::VectorXd::Zero(nf_)),
      yref_(output_ref_sv.size(), 0.0),
      yref_filtered_(nf_, 0.0)
{
    assert(ny_ >= nf_in_ && "Prefilter: measurement vector is smaller than the filter input dimension.");
    assert(output_ref_sv.size() >= nf_in_ && "Prefilter: reference vector is smaller than the filter input dimension.");
    assert(output_ref_filtered_sv.size() == nf_ && "Prefilter: filtered reference vector size does not match the filter output dimension.");

    // Logging workspace
    x_log_work_.assign(2 * nx_, 0.0);
    y_log_work_.assign(2 * nf_in_, 0.0);
    u_log_work_.assign(2 * nf_, 0.0);
    xref_nan_.assign(2 * nx_, std::numeric_limits<double>::quiet_NaN());
    yref_nan_.assign(2 * nf_in_, std::numeric_limits<double>::quiet_NaN());

    logger_.enable(enable_logging);
    std::string final_prefix = log_prefix.empty() ? "Prefilter" : log_prefix;

    std::map<std::string, std::string> metadata = {
        {"A", matrix_to_string(Ad_)},
        {"B", matrix_to_string(Bd_)},
        {"C", matrix_to_string(Cd_)},
        {"D", matrix_to_string(Dd_)}};

    for (const auto &[key, val] : extra_metadata)
    {
        metadata[key] = std::to_string(val);
    }

    logger_.init(final_prefix, x_log_work_.size(), y_log_work_.size(), u_log_work_.size(),
                 this->dt(), metadata, 0, "" /*log_directory*/, logging_mode, log_max_duration_s);
    ctrl_logger_ = &logger_;

    prime_outputs();
}

// The downstream controller runs on its own loop and may well sample before
// this filter's first cycle has produced anything. Publishing the k=0 output
// here -- with the filter state still zero, that is pure feedthrough, exactly
// what the first compute_control() would emit -- keeps it from starting on a
// stale zero, which an integrating controller would carry forever.
// Deliberately avoids the virtual read_measurement()/apply_control(): virtual
// dispatch during construction would not reach an override anyway.
void Prefilter::prime_outputs()
{
    measurement_sv_.read_into(y_);
    output_ref_sv_.read_into(yref_);

    Eigen::VectorXd::Map(u_.data(), nu_).noalias() =
        Dd_ * Eigen::Map<const Eigen::VectorXd>(y_.data(), nf_in_);
    Eigen::VectorXd::Map(yref_filtered_.data(), nf_).noalias() =
        Dd_ * Eigen::Map<const Eigen::VectorXd>(yref_.data(), nf_in_);

    std::copy(u_.begin(), u_.end(), u_cmd_.begin());
    control_sv_.write(u_cmd_);
    output_ref_filtered_sv_.write(yref_filtered_);
}

void Prefilter::read_measurement()
{
    measurement_sv_.read_into(y_);
    output_ref_sv_.read_into(yref_);
}

bool Prefilter::compute_control()
{
    // Only the leading nf_in_ channels of the measurement/reference vectors
    // feed the filter; any further channels belong to other consumers.
    y_e_ = Eigen::Map<const Eigen::VectorXd>(y_.data(), nf_in_);
    r_e_ = Eigen::Map<const Eigen::VectorXd>(yref_.data(), nf_in_);

    // Measurement copy of F
    yf_e_.noalias() = Cd_ * xy_e_ + Dd_ * y_e_;
    x_next_e_.noalias() = Ad_ * xy_e_ + Bd_ * y_e_;
    xy_e_.swap(x_next_e_);

    // Reference copy of F
    rf_e_.noalias() = Cd_ * xr_e_ + Dd_ * r_e_;
    x_next_e_.noalias() = Ad_ * xr_e_ + Bd_ * r_e_;
    xr_e_.swap(x_next_e_);

    Eigen::VectorXd::Map(u_.data(), nu_) = yf_e_;
    Eigen::VectorXd::Map(yref_filtered_.data(), nf_) = rf_e_;

    return true;
}

void Prefilter::apply_control()
{
    Controller::apply_control(); // filtered measurement
    output_ref_filtered_sv_.write(yref_filtered_);
}

void Prefilter::apply_zero_control()
{
    // Zero the filtered reference too, otherwise the downstream controller
    // would keep acting on a stale reference while the measurement reads zero.
    std::fill(yref_filtered_.begin(), yref_filtered_.end(), 0.0);
    Controller::apply_zero_control(); // zeroes u_/u_cmd_ and calls apply_control()
}

void Prefilter::log(int i)
{
    if (!logger_.enabled())
        return;

    Eigen::VectorXd::Map(x_log_work_.data(), nx_) = xy_e_;
    Eigen::VectorXd::Map(x_log_work_.data() + nx_, nx_) = xr_e_;

    std::copy(y_.begin(), y_.begin() + nf_in_, y_log_work_.begin());
    std::copy(yref_.begin(), yref_.begin() + nf_in_, y_log_work_.begin() + nf_in_);

    std::copy(u_.begin(), u_.begin() + nf_, u_log_work_.begin());
    std::copy(yref_filtered_.begin(), yref_filtered_.end(), u_log_work_.begin() + nf_);

    logger_.append_row(i, ctrl_enabled_, x_log_work_, y_log_work_, u_log_work_, xref_nan_, yref_nan_);
}
