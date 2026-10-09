#include "repetitive_output_feedback_controller.hpp"

#include <iostream>
#include <vector>
#include <string>
#include <sstream>
#include <limits>
#include <map>
#include <stdexcept>
#include <Eigen/Dense>

#include "shared_vector.hpp"
#include "logging_utils.hpp"

RepetitiveOutputFeedbackController::RepetitiveOutputFeedbackController(
    StateSpaceMatrices ssmatrices,
    std::vector<double> q_taps,
    StateSpaceMatrices l_ssmatrices,
    size_t l_preview,
    size_t period_samples,
    SharedVector &measurement_sv,
    SharedVector &control_sv,
    SharedVector &output_ref_sv,
    size_t nu,
    double sampling_time_ns,
    double rc_gain,
    bool enable_logging,
    const std::string &log_prefix,
    const std::map<std::string, double> &extra_metadata,
    LoggingMode logging_mode,
    double log_max_duration_s)
    : Controller(measurement_sv, control_sv, nu, sampling_time_ns),
      output_ref_sv_(output_ref_sv),
      Ad_(std::move(ssmatrices.Ad)),
      Bd_(std::move(ssmatrices.Bd)),
      Cd_(std::move(ssmatrices.Cd)),
      Dd_(std::move(ssmatrices.Dd)),
      nx_(static_cast<size_t>(Ad_.rows())),
      x_(nx_, 0.0),
      x_eigen_(Eigen::VectorXd::Zero(nx_)),
      y_eigen_(Eigen::VectorXd::Zero(ny_)),
      u_eigen_(Eigen::VectorXd::Zero(nu_)),
      yref_eigen_(Eigen::VectorXd::Zero(ny_)),
      e_eigen_(Eigen::VectorXd::Zero(ny_)),
      q_taps_(std::move(q_taps)),
      nq_(0),
      Af_(std::move(l_ssmatrices.Ad)),
      Bf_(std::move(l_ssmatrices.Bd)),
      Cf_(std::move(l_ssmatrices.Cd)),
      Df_(std::move(l_ssmatrices.Dd)),
      nxL_(static_cast<size_t>(Af_.rows())),
      xL_(nxL_, 0.0),
      xL_eigen_(Eigen::VectorXd::Zero(nxL_)),
      urc_eigen_(Eigen::VectorXd::Zero(nu_)),
      l_preview_(l_preview),
      period_samples_(period_samples),
      buf_len_(0),
      head_(0),
      vfb_eigen_(Eigen::VectorXd::Zero(ny_)),
      vout_eigen_(Eigen::VectorXd::Zero(ny_)),
      rc_gain_(rc_gain),
      yref_work_(ny_, 0.0),
      xref_nan_(nx_ + nxL_, std::numeric_limits<double>::quiet_NaN()),
      x_log_work_(nx_ + nxL_, 0.0)
{
    // --- validation ---------------------------------------------------------
    if (period_samples_ == 0)
        throw std::invalid_argument("RC: period_samples must be >= 1");
    if (q_taps_.empty() || q_taps_.size() % 2 == 0)
        throw std::invalid_argument("RC: q_taps must have odd length 2*nq+1 (zero-phase FIR)");
    nq_ = (q_taps_.size() - 1) / 2;
    for (size_t j = 0; j < nq_; ++j)
        if (std::abs(q_taps_[j] - q_taps_[q_taps_.size() - 1 - j]) > 1e-9)
            throw std::invalid_argument("RC: q_taps must be symmetric (linear-phase FIR)");
    if (nq_ + l_preview_ >= period_samples_)
        throw std::invalid_argument("RC: need nq + l_preview < period_samples (look-ahead must fit in the period delay)");
    if (static_cast<size_t>(Bf_.cols()) != ny_ || static_cast<size_t>(Cf_.rows()) != nu_ ||
        static_cast<size_t>(Df_.rows()) != nu_ || static_cast<size_t>(Df_.cols()) != ny_)
        throw std::invalid_argument("RC: L filter must map ny inputs to nu outputs");

    // --- RC memory: max lookback is N + nq (feedback branch, j = -nq) -------
    buf_len_ = period_samples_ + nq_;
    a_buffer_.assign(buf_len_, Eigen::VectorXd::Zero(ny_));

    // --- logger -------------------------------------------------------------
    logger_.enable(enable_logging);
    std::string final_prefix = log_prefix.empty() ? "RepetitiveOutputFeedback" : log_prefix;

    std::map<std::string, std::string> metadata = {
        {"A", matrix_to_string(Ad_)},
        {"B", matrix_to_string(Bd_)},
        {"C", matrix_to_string(Cd_)},
        {"D", matrix_to_string(Dd_)},
        {"q_taps", vector_to_string(q_taps_)},
        {"Af", matrix_to_string(Af_)},
        {"Bf", matrix_to_string(Bf_)},
        {"Cf", matrix_to_string(Cf_)},
        {"Df", matrix_to_string(Df_)},
        {"l_preview", std::to_string(l_preview_)},
        {"period_samples", std::to_string(period_samples_)},
        {"rc_gain", std::to_string(rc_gain_)}};

    for (const auto &[key, val] : extra_metadata)
        metadata[key] = std::to_string(val);

    logger_.init(final_prefix, nx_ + nxL_, ny_, nu_, this->dt(), metadata, nu_, "" /*log_directory*/, logging_mode, log_max_duration_s);
    ctrl_logger_ = &logger_;
}

void RepetitiveOutputFeedbackController::reset_rc()
{
    for (auto &a : a_buffer_)
        a.setZero();
    xL_eigen_.setZero();
    std::fill(xL_.begin(), xL_.end(), 0.0);
}

bool RepetitiveOutputFeedbackController::compute_control()
{
    y_eigen_ = Eigen::Map<Eigen::VectorXd>(y_.data(), ny_);
    output_ref_sv_.read_into(yref_work_);
    yref_eigen_ = Eigen::Map<Eigen::VectorXd>(yref_work_.data(), ny_);
    e_eigen_ = yref_eigen_ - y_eigen_;

    // --- nominal controller K0 ---------------------------------------------
    u_eigen_ = Cd_ * x_eigen_ + Dd_ * e_eigen_;
    x_eigen_ = Ad_ * x_eigen_ + Bd_ * e_eigen_;

    /**
    // --- RC: read both Q branches from the buffer (all strictly past data) --
    // a[k - age] lives in slot (head_ + buf_len_ - age) % buf_len_.
    vfb_eigen_.setZero();
    vout_eigen_.setZero();
    
    for (size_t t = 0; t < q_taps_.size(); ++t)
    {
        // t = j + nq_, j = -nq..nq
        const double c = q_taps_[t];
        const size_t age_fb = period_samples_ + nq_ - t;               // N - j
        const size_t age_out = period_samples_ - l_preview_ + nq_ - t; // N - pL - j
        vfb_eigen_.noalias() += c * a_buffer_[(head_ + buf_len_ - age_fb) % buf_len_];
        vout_eigen_.noalias() += c * a_buffer_[(head_ + buf_len_ - age_out) % buf_len_];
    }

    // --- internal-model loop: accumulate error, write ONE sample ------------
    a_buffer_[head_] = e_eigen_ + vfb_eigen_;
    head_ = (head_ + 1) % buf_len_;

    // --- causal part of L on the preview-advanced branch ---------------------
    urc_eigen_ = Cf_ * xL_eigen_ + Df_ * vout_eigen_;
    xL_eigen_ = Af_ * xL_eigen_ + Bf_ * vout_eigen_;

    // TODO(debug): remove once RC activity is confirmed
    {
        static size_t dbg_ctr = 0;
        if (++dbg_ctr % 200 == 0)
            std::cerr << "[RC dbg] k=" << dbg_ctr
                      << " e=" << e_eigen_.transpose()
                      << " vout=" << vout_eigen_.transpose()
                      << " urc=" << urc_eigen_.transpose()
                      << " rc_gain*urc=" << (rc_gain_ * urc_eigen_).transpose()
                      << std::endl;
    }

    // --- combine -------------------------------------------------------------
    u_eigen_ += rc_gain_ * urc_eigen_;
    

    Eigen::VectorXd::Map(u_.data(), nu_) = u_eigen_;
    Eigen::VectorXd::Map(x_.data(), nx_) = x_eigen_;
    Eigen::VectorXd::Map(xL_.data(), nxL_) = xL_eigen_;
    **/ 

    return true;
}

void RepetitiveOutputFeedbackController::log(int i)
{
    output_ref_sv_.read_into(yref_work_);

    if (logger_.enabled())
    {
        std::copy(x_.begin(), x_.end(), x_log_work_.begin());
        std::copy(xL_.begin(), xL_.end(), x_log_work_.begin() + x_.size());
        logger_.append_row(i, ctrl_enabled_, x_log_work_, y_, u_, u_ff_, xref_nan_, yref_work_);
    }
}
