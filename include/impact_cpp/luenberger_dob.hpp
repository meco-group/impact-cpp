#ifndef LUENBERGER_DOB_HPP
#define LUENBERGER_DOB_HPP

#include <Eigen/Dense>
#include <string>

#include "disturbance_observer_base.hpp"
#include "ctrl_logger.hpp"

// Estimator-based DOB using a Luenberger observer over the augmented plant.
//
// The disturbance can be modeled as a constant (random-walk) additive input disturbance:
//
//   x[k+1] = A*x[k] + B*(u_fb[k] + d[k])
//   d[k+1] = d[k]
//
// Augmented system passed by the caller (A_aug, B_aug, C_aug):
//   A_aug = [ A,   B*I_d ]       B_aug = [ B ]       C_aug = [ C,  0 ]
//           [ 0,     I   ]               [ 0 ]
//
// Observer (L is the gain for the full augmented state):
//   x̂[k+1] = A_aug*x̂[k] + B_aug*u_fb[k] + L*(y[k] - C_aug*x̂[k])
//
// DOB output (total control sent to plant):
//   u_total[k] = u_fb[k] - d̂[k]
//
// nd is the number of disturbance states (last nd rows of x̂_aug are d̂).
//
// Alternatively, the disturbance can be modeled with any dynamics, e.g. a harmonic oscillator.

class LuenbergerDOB : public DisturbanceObserverBase
{
public:
    LuenbergerDOB(SharedVector &measurement_sv,
                  SharedVector &u_fb_sv,
                  SharedVector &u_sv,
                  size_t nu,
                  const Eigen::MatrixXd &A_aug,
                  const Eigen::MatrixXd &B_aug,
                  const Eigen::MatrixXd &C_aug,
                  const Eigen::MatrixXd &L,
                  const Eigen::MatrixXd &C_d,
                  double sampling_time_ns,
                  bool enable_logging = false,
                  const std::string &log_prefix = "",
                  LoggingMode logging_mode = LoggingMode::LineByLine,
                  double log_max_duration_s = 120.0);

    virtual ~LuenbergerDOB() = default;

protected:
    bool compute_control() override;
    void log(int i) override;

private:
    Eigen::MatrixXd A_aug_, B_aug_, C_aug_, L_, C_d_;
    Eigen::VectorXd x_hat_;

    // Pre-allocated workspace (avoid per-iteration heap allocations)
    Eigen::VectorXd innovation_, d_hat_, u_total_, x_hat_next_;

    std::vector<double> x_log_;
    std::vector<double> xref_nan_, yref_nan_;

    CtrlLogger logger_;
};

#endif // LUENBERGER_DOB_HPP
