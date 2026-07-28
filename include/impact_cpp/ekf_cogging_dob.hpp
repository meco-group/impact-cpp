#ifndef EKF_COGGING_DOB_HPP
#define EKF_COGGING_DOB_HPP

#include <Eigen/Dense>
#include <string>

#include "disturbance_observer_base.hpp"
#include "ctrl_logger.hpp"

// EKF-based DOB for speed-dependent (cogging) disturbances.
//
// Augmented state: x = [x_p (n_p), z1, z2, omega]
//
// Plant:
//   x_p[k+1] = Ap*x_p[k] + Bp*(u_total[k] + z1[k])
//   y[k]     = Cp*x_p[k] + Dp*z1[k]
//
// Disturbance model (harmonic oscillator with speed-tied frequency):
//   z1[k+1]    = z1[k] + dt*z2[k]
//   z2[k+1]    = z2[k] - dt*omega[k]^2 * z1[k]
//   omega[k+1] = k_cogging * Cp * x_p[k+1]   (pinned to estimated speed, not free)
//
// DOB output:
//   u_total[k] = u_fb[k] - z1[k]
//
// nd is always 1 (z1 is the single disturbance estimate).

class EKFCoggingDOB : public DisturbanceObserverBase
{
public:
    EKFCoggingDOB(SharedVector &measurement_sv,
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
                  bool enable_logging = false,
                  const std::string &log_prefix = "",
                  LoggingMode logging_mode = LoggingMode::LineByLine,
                  double log_max_duration_s = 120.0);

    virtual ~EKFCoggingDOB() = default;

protected:
    bool compute_control() override;
    void log(int i) override;

private:
    Eigen::MatrixXd Ap_, Bp_, Cp_, Dp_;
    double k_cogging_;
    size_t n_p_;
    size_t n_x_;

    Eigen::VectorXd x_; // augmented state [x_p; z1; z2; omega]
    Eigen::MatrixXd P_; // EKF covariance
    Eigen::MatrixXd Q_; // process noise
    Eigen::MatrixXd R_; // measurement noise
    Eigen::MatrixXd H_; // output Jacobian (constant)

    // Precomputed: k_cogging * Cp * Ap (1 x n_p), k_cogging * (Cp * Bp)(0,0)
    Eigen::MatrixXd kCpAp_;
    double kCpBp_;

    void propagate(const Eigen::VectorXd &x, double u); // writes result to x_pred_
    void jacobian(const Eigen::VectorXd &x);            // writes result to J_

    // Pre-allocated workspace (avoid per-iteration heap allocations)
    Eigen::VectorXd x_p_ws_, x_p_new_ws_; // propagate intermediates
    Eigen::VectorXd x_pred_;              // propagate output
    Eigen::MatrixXd J_;                   // jacobian output
    Eigen::MatrixXd P_pred_;              // predicted covariance
    Eigen::VectorXd K_;                   // Kalman gain
    Eigen::MatrixXd I_;                   // identity

    std::vector<double> x_log_;
    std::vector<double> xref_nan_, yref_nan_;
    CtrlLogger logger_;
};

#endif // EKF_COGGING_DOB_HPP
