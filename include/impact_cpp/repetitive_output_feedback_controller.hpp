#ifndef REPETITIVE_OUTPUT_FEEDBACK_CONTROLLER_HPP
#define REPETITIVE_OUTPUT_FEEDBACK_CONTROLLER_HPP

#include <Eigen/Dense>
#include <vector>

#include "controller.hpp"
#include "shared_vector.hpp"
#include "ctrl_logger.hpp"
#include "output_feedback_controller.hpp" // StateSpaceMatrices

/**
 * WARNING: This controller is still under development and has not been fully tested yet.
 *
 * @brief Output-feedback controller K0 with an add-on repetitive controller K_RC
 *        in parallel (Pipeleers/Demeulenaere/Swevers, Fig. 5.2, first order mu = 1).
 *
 * Both controllers are driven by the tracking error e[k] = yref[k] - y[k]:
 *
 *   Main loop (unchanged):
 *     x[k+1] = Ad x[k] + Bd e[k]
 *     u0[k]  = Cd x[k] + Dd e[k]
 *
 *   RC loop, K_RC = L * Q z^-N / (1 - Q z^-N), implemented on a circular buffer:
 *     a[k]    = e[k] + sum_{j=-nq..nq} q[j] * a[k-(N-j)]        // Q z^-N (feedback)
 *     v[k]    =        sum_{j=-nq..nq} q[j] * a[k-(N-pL-j)]     // Q z^-(N-pL) (to L)
 *     xL[k+1] = Af xL[k] + Bf v[k]                              // causal part of L
 *     uRC[k]  = Cf xL[k] + Df v[k]
 *     u[k]    = u0[k] + rc_gain * uRC[k]
 *
 * Q is applied ZERO-PHASE: its linear-phase group delay nq, and the preview pL
 * of the (acausal) learning filter L, are absorbed into the N-sample period
 * delay. All buffer reads are >= N - nq - pL samples in the past, so the loop
 * is causal iff nq + pL < N (checked in the constructor).
 */
class RepetitiveOutputFeedbackController : public Controller
{
public:
    /**
     * @param ssmatrices     Nominal controller K0, discrete-time state space.
     * @param q_taps         Q filter: FIR taps of ODD length 2*nq+1, symmetric
     *                       (linear phase), unity DC gain. Export from MATLAB
     *                       as-is, e.g. q_taps = fir1(2*nq, wc*2*Ts).
     * @param l_ssmatrices   CAUSAL part of the learning filter L, discrete-time
     *                       state space, e.g. ss() of the tf returned by zpetc().
     *                       Dimensions: ny inputs, nu outputs.
     * @param l_preview      Preview (advance) of L in samples (nPrev from zpetc).
     * @param period_samples N: disturbance/reference period in samples,
     *                       round(fs * T_period). Must satisfy nq + l_preview < N.
     * @param rc_gain        Scalar gain on the RC contribution. 0 disables RC
     *                       (pure K0); ramp 0 -> 1 for safe engagement.
     */
    RepetitiveOutputFeedbackController(StateSpaceMatrices ssmatrices,
                                       std::vector<double> q_taps,
                                       StateSpaceMatrices l_ssmatrices,
                                       size_t l_preview,
                                       size_t period_samples,
                                       SharedVector &measurement_sv,
                                       SharedVector &control_sv,
                                       SharedVector &output_ref_sv,
                                       size_t nu,
                                       double sampling_time_ns,
                                       double rc_gain = 1.0,
                                       bool enable_logging = false,
                                       const std::string &log_prefix = "",
                                       const std::map<std::string, double> &extra_metadata = {},
                                       LoggingMode logging_mode = LoggingMode::LineByLine,
                                       double log_max_duration_s = 120.0);

    virtual ~RepetitiveOutputFeedbackController() = default;

    /// Scale the RC contribution at runtime (0 = off). Use for ramp-in.
    void set_rc_gain(double g) { rc_gain_ = g; }
    double rc_gain() const { return rc_gain_; }

    /// Clear the RC memory (delay line + L states); K0 states untouched.
    /// Call after a reference change or actuator saturation event.
    void reset_rc();

protected:
    bool compute_control() override;
    void log(int i) override;

    // Nominal controller K0
    Eigen::MatrixXd Ad_, Bd_, Cd_, Dd_;
    size_t nx_;
    std::vector<double> x_;
    Eigen::VectorXd x_eigen_;
    Eigen::VectorXd y_eigen_;
    Eigen::VectorXd u_eigen_;
    Eigen::VectorXd yref_eigen_;
    Eigen::VectorXd e_eigen_;

    // Q filter (zero-phase FIR)
    std::vector<double> q_taps_;
    size_t nq_; // (q_taps.size() - 1) / 2

    // Causal part of learning filter L
    Eigen::MatrixXd Af_, Bf_, Cf_, Df_;
    size_t nxL_;
    std::vector<double> xL_;
    Eigen::VectorXd xL_eigen_;
    Eigen::VectorXd urc_eigen_;
    size_t l_preview_;

    // RC internal-model memory: circular buffer of a[k] (dimension ny)
    size_t period_samples_;
    size_t buf_len_; // period_samples + nq
    size_t head_;    // slot where a[k] is written this cycle
    std::vector<Eigen::VectorXd> a_buffer_;
    Eigen::VectorXd vfb_eigen_;  // Q z^-N a          (feedback branch)
    Eigen::VectorXd vout_eigen_; // Q z^-(N-pL) a     (branch into L)

    double rc_gain_;

    SharedVector &output_ref_sv_;

    std::vector<double> yref_work_, xref_nan_, x_log_work_;

    CtrlLogger logger_;
};

#endif
