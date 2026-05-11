#ifndef Q_FILTER_DOB_HPP
#define Q_FILTER_DOB_HPP

#include <Eigen/Dense>
#include <string>

#include "disturbance_observer_base.hpp"
#include "output_feedback_controller.hpp" // StateSpaceMatrices
#include "ctrl_logger.hpp"

// Q-filter Disturbance Observer (Ohnishi, 1987).
//
// Estimates and compensates for input disturbances using:
//
//   u_ff[k] = Q(z) * u_applied[k] - L(z) * y[k]
//
// where L(z) = Q(z) * P_n_inv(z) and Q(z) is a stable low-pass filter that
// makes the DOB proper. u_ff is written to the inherited control_sv_ and read
// by the feedback controller, which adds it to u_fb before applying u_total.
//
// q_ss: state-space of Q(z)              (SISO, maps u_applied -> Q*u)
// l_ss: state-space of L(z)=Q(z)*P_n^-1 (SISO, maps y       -> L*y)
//
// Derivation of l_ss for a first-order nominal plant P_n(s) = Kn/(tau_n*s+1)
// and first-order Q(s) = 1/(tau_q*s+1), with ZOH at sampling time dt:
//
//   Continuous L(s): A = -1/tau_q, B = 1
//                    C = (tau_q-tau_n)/(Kn*tau_q^2),  D = tau_n/(Kn*tau_q)
//   Discrete:
//     Ad = exp(-dt/tau_q)
//     Bd = tau_q * (1 - Ad)
//     Cd = (tau_q - tau_n) / (Kn * tau_q^2)
//     Dd = tau_n / (Kn * tau_q)
class QFilterDOB : public DisturbanceObserverBase
{
public:
    QFilterDOB(SharedVector &measurement_sv,
               SharedVector &u_applied_sv,
               SharedVector &u_ff_sv,
               StateSpaceMatrices q_ss,
               StateSpaceMatrices l_ss,
               double sampling_time_ns,
               bool enable_logging = false,
               const std::string &log_prefix = "");

    virtual ~QFilterDOB() = default;

protected:
    bool compute_control() override;
    void log(int i) override;

private:
    Eigen::MatrixXd Aq_, Bq_, Cq_, Dq_;
    Eigen::VectorXd xq_;

    Eigen::MatrixXd Al_, Bl_, Cl_, Dl_;
    Eigen::VectorXd xl_;

    std::vector<double> xq_std_, xl_std_;

    CtrlLogger logger_;
};

#endif // Q_FILTER_DOB_HPP
