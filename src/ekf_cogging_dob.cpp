#include "ekf_cogging_dob.hpp"

#include <limits>
#include <map>
#include "logging_utils.hpp"

EKFCoggingDOB::EKFCoggingDOB(
    SharedVector &measurement_sv,
    SharedVector &u_fb_sv,
    SharedVector &u_sv,
    size_t nu,
    const Eigen::MatrixXd &Ap,
    const Eigen::MatrixXd &Bp,
    const Eigen::MatrixXd &Cp,
    const Eigen::MatrixXd &Dp,
    double k_cogging,
    const Eigen::MatrixXd &Q,
    const Eigen::MatrixXd &R,
    const Eigen::MatrixXd &P0,
    double sampling_time_ns,
    bool enable_logging,
    const std::string &log_prefix,
    LoggingMode logging_mode,
    double log_max_duration_s)
    : DisturbanceObserverBase(measurement_sv, u_fb_sv, u_sv, nu, sampling_time_ns),
      Ap_(Ap), Bp_(Bp), Cp_(Cp), Dp_(Dp),
      k_cogging_(k_cogging),
      n_p_(Ap.rows()),
      n_x_(Ap.rows() + 3),
      x_(Eigen::VectorXd::Zero(Ap.rows() + 3)),
      P_(P0),
      Q_(Q),
      R_(R),
      x_p_ws_(Ap.rows()),
      x_p_new_ws_(Ap.rows()),
      x_pred_(Ap.rows() + 3),
      J_(Eigen::MatrixXd::Zero(Ap.rows() + 3, Ap.rows() + 3)),
      P_pred_(Ap.rows() + 3, Ap.rows() + 3),
      K_(Ap.rows() + 3),
      I_(Eigen::MatrixXd::Identity(Ap.rows() + 3, Ap.rows() + 3)),
      x_log_(Ap.rows() + 3, 0.0)
{
    // H = [Cp | Dp | 0 | 0]: output = Cp*x_p + Dp*z1
    H_ = Eigen::MatrixXd::Zero(1, n_x_);
    H_.block(0, 0, 1, n_p_) = Cp_;
    H_(0, n_p_) = Dp_(0, 0);

    // Precompute Jacobian factors for the omega row
    kCpAp_ = k_cogging_ * (Cp_ * Ap_);       // shape (1, n_p)
    kCpBp_ = k_cogging_ * (Cp_ * Bp_)(0, 0); // scalar

    xref_nan_.assign(n_x_, std::numeric_limits<double>::quiet_NaN());
    yref_nan_.assign(ny_, std::numeric_limits<double>::quiet_NaN());

    logger_.enable(enable_logging);
    std::string prefix = log_prefix.empty() ? "EKFCoggingDOB" : log_prefix;

    std::map<std::string, std::string> metadata = {
        {"Ap", matrix_to_string(Ap_)},
        {"Bp", matrix_to_string(Bp_)},
        {"Cp", matrix_to_string(Cp_)},
        {"Dp", matrix_to_string(Dp_)},
        {"k_cogging", std::to_string(k_cogging_)},
    };

    logger_.init(prefix, x_log_.size(), ny_, nu_, this->dt(), metadata, 0, logging_mode, log_max_duration_s);
}

void EKFCoggingDOB::propagate(const Eigen::VectorXd &x, double u)
{
    x_p_ws_ = x.head(n_p_);
    double z1 = x(n_p_);
    double z2 = x(n_p_ + 1);
    double omega = x(n_p_ + 2);

    x_p_new_ws_.noalias() = Ap_ * x_p_ws_;
    x_p_new_ws_ += Bp_ * (u + z1);
    double z1_new = z1 + dt() * z2;
    double z2_new = z2 - dt() * omega * omega * z1;
    double omega_new = k_cogging_ * (Cp_ * x_p_new_ws_)(0, 0);

    x_pred_.head(n_p_) = x_p_new_ws_;
    x_pred_(n_p_) = z1_new;
    x_pred_(n_p_ + 1) = z2_new;
    x_pred_(n_p_ + 2) = omega_new;
}

void EKFCoggingDOB::jacobian(const Eigen::VectorXd &x)
{
    double z1 = x(n_p_);
    double omega = x(n_p_ + 2);

    J_.setZero();

    // x_p rows: d(x_p_new)/d(x_p) = Ap,  d(x_p_new)/d(z1) = Bp
    J_.topLeftCorner(n_p_, n_p_) = Ap_;
    J_.block(0, n_p_, n_p_, 1) = Bp_;

    // z1 row: z1_new = z1 + dt*z2
    J_(n_p_, n_p_) = 1.0;
    J_(n_p_, n_p_ + 1) = dt();

    // z2 row: z2_new = z2 - dt*omega^2*z1
    J_(n_p_ + 1, n_p_) = -dt() * omega * omega;
    J_(n_p_ + 1, n_p_ + 1) = 1.0;
    J_(n_p_ + 1, n_p_ + 2) = -2.0 * dt() * omega * z1;

    // omega row: omega_new = k_cogging * Cp * x_p_new = k_cogging * Cp * (Ap*x_p + Bp*(u+z1))
    J_.block(n_p_ + 2, 0, 1, n_p_) = kCpAp_; // d/d(x_p)
    J_(n_p_ + 2, n_p_) = kCpBp_;             // d/d(z1)
    // omega has no self-feedback
}

bool EKFCoggingDOB::compute_control()
{
    double u_fb = u_fb_[0];
    double y_m = y_[0];

    // Extract disturbance estimate (z1) and cancel it
    double d_hat = x_(n_p_);
    double u_total = u_fb - d_hat;
    u_[0] = u_total;

    // EKF predict
    propagate(x_, u_total); // result in x_pred_
    jacobian(x_);           // result in J_
    P_pred_.noalias() = J_ * P_ * J_.transpose();
    P_pred_ += Q_;

    // EKF update
    double y_pred = (H_ * x_pred_)(0);
    double innov = y_m - y_pred;
    double S = (H_ * P_pred_ * H_.transpose() + R_)(0, 0);
    K_.noalias() = P_pred_ * H_.transpose() / S;

    x_ = x_pred_ + K_ * innov;
    P_.noalias() = (I_ - K_ * H_) * P_pred_;

    // Frequency estimate must be non-negative
    if (x_(n_p_ + 2) < 0.0)
        x_(n_p_ + 2) = 0.0;

    Eigen::VectorXd::Map(x_log_.data(), n_x_) = x_;

    return true;
}

void EKFCoggingDOB::log(int i)
{
    if (!logger_.enabled())
        return;

    logger_.append_row(i, ctrl_enabled_, x_log_, y_, u_, xref_nan_, yref_nan_);
}
