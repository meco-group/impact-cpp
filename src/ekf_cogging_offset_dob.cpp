#include "ekf_cogging_offset_dob.hpp"

#include <limits>
#include <map>
#include "logging_utils.hpp"

EKFCoggingConstDOB::EKFCoggingConstDOB(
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
    const std::string &log_prefix)
    : DisturbanceObserverBase(measurement_sv, u_fb_sv, u_sv, nu, sampling_time_ns),
      Ap_(Ap), Bp_(Bp), Cp_(Cp), Dp_(Dp),
      k_cogging_(k_cogging),
      n_p_(Ap.rows()),
      n_x_(Ap.rows() + 4),
      x_(Eigen::VectorXd::Zero(Ap.rows() + 4)),
      P_(P0),
      Q_(Q),
      R_(R),
      x_log_(Ap.rows() + 4, 0.0)
{
    // H = [Cp | Dp | 0 | 0 | 0]: output = Cp*x_p + Dp*z1
    H_ = Eigen::MatrixXd::Zero(1, n_x_);
    H_.block(0, 0, 1, n_p_) = Cp_;
    H_(0, n_p_) = Dp_(0, 0);

    kCpAp_ = k_cogging_ * (Cp_ * Ap_);       // shape (1, n_p)
    kCpBp_ = k_cogging_ * (Cp_ * Bp_)(0, 0); // scalar (same coupling for z1 and d_c)

    logger_.enable(enable_logging);
    std::string prefix = log_prefix.empty() ? "EKFCoggingConstDOB" : log_prefix;

    std::map<std::string, std::string> metadata = {
        {"Ap", matrix_to_string(Ap_)},
        {"Bp", matrix_to_string(Bp_)},
        {"Cp", matrix_to_string(Cp_)},
        {"Dp", matrix_to_string(Dp_)},
        {"k_cogging", std::to_string(k_cogging_)},
    };

    logger_.init(prefix, x_log_.size(), ny_, nu_, this->dt(), metadata);
}

Eigen::VectorXd EKFCoggingConstDOB::propagate(const Eigen::VectorXd &x, double u) const
{
    Eigen::VectorXd x_p = x.head(n_p_);
    double z1 = x(n_p_);
    double z2 = x(n_p_ + 1);
    double omega = x(n_p_ + 2);
    double d_c = x(n_p_ + 3);

    // u = u_fb - z1 - d_c  =>  u + z1 + d_c = u_fb
    Eigen::VectorXd x_p_new = Ap_ * x_p + Bp_ * (u + z1 + d_c);
    double z1_new = z1 + dt() * z2;
    double z2_new = z2 - dt() * omega * omega * z1;
    double omega_new = k_cogging_ * (Cp_ * x_p_new)(0, 0);
    double d_c_new = d_c; // random walk

    Eigen::VectorXd x_new(n_x_);
    x_new.head(n_p_) = x_p_new;
    x_new(n_p_) = z1_new;
    x_new(n_p_ + 1) = z2_new;
    x_new(n_p_ + 2) = omega_new;
    x_new(n_p_ + 3) = d_c_new;
    return x_new;
}

Eigen::MatrixXd EKFCoggingConstDOB::jacobian(const Eigen::VectorXd &x) const
{
    double z1 = x(n_p_);
    double omega = x(n_p_ + 2);

    Eigen::MatrixXd F = Eigen::MatrixXd::Zero(n_x_, n_x_);

    // x_p rows
    F.topLeftCorner(n_p_, n_p_) = Ap_;
    F.block(0, n_p_, n_p_, 1) = Bp_;     // d(x_p_new)/d(z1)
    F.block(0, n_p_ + 3, n_p_, 1) = Bp_; // d(x_p_new)/d(d_c) — same coupling as z1

    // z1 row
    F(n_p_, n_p_) = 1.0;
    F(n_p_, n_p_ + 1) = dt();

    // z2 row
    F(n_p_ + 1, n_p_) = -dt() * omega * omega;
    F(n_p_ + 1, n_p_ + 1) = 1.0;
    F(n_p_ + 1, n_p_ + 2) = -2.0 * dt() * omega * z1;

    // omega row: omega_new = k_cogging * Cp * (Ap*x_p + Bp*(u+z1+d_c))
    F.block(n_p_ + 2, 0, 1, n_p_) = kCpAp_; // d/d(x_p)
    F(n_p_ + 2, n_p_) = kCpBp_;             // d/d(z1)
    F(n_p_ + 2, n_p_ + 3) = kCpBp_;         // d/d(d_c) — same coupling as z1

    // d_c row: random walk
    F(n_p_ + 3, n_p_ + 3) = 1.0;

    return F;
}

bool EKFCoggingConstDOB::compute_control()
{
    double u_fb = u_fb_[0];
    double y_m = y_[0];

    // Cancel both sinusoidal and constant disturbance estimates
    double z1 = x_(n_p_);
    double d_c = x_(n_p_ + 3);
    double u_total = u_fb - z1 - d_c;
    u_[0] = u_total;

    // EKF predict
    Eigen::VectorXd x_pred = propagate(x_, u_total);
    Eigen::MatrixXd F = jacobian(x_);
    Eigen::MatrixXd P_pred = F * P_ * F.transpose() + Q_;

    // EKF update
    double y_pred = (H_ * x_pred)(0);
    double innov = y_m - y_pred;
    double S = (H_ * P_pred * H_.transpose() + R_)(0, 0);
    Eigen::VectorXd K = P_pred * H_.transpose() / S;

    x_ = x_pred + K * innov;
    P_ = (Eigen::MatrixXd::Identity(n_x_, n_x_) - K * H_) * P_pred;

    if (x_(n_p_ + 2) < 0.0)
        x_(n_p_ + 2) = 0.0;

    Eigen::VectorXd::Map(x_log_.data(), n_x_) = x_;

    return true;
}

void EKFCoggingConstDOB::log(int i)
{
    if (!logger_.enabled())
        return;

    std::vector<double> xref_nan(n_x_, std::numeric_limits<double>::quiet_NaN());
    std::vector<double> yref_nan(ny_, std::numeric_limits<double>::quiet_NaN());

    logger_.append_row(i, ctrl_enabled_, x_log_, y_, u_, xref_nan, yref_nan);
}
