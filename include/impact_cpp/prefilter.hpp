#ifndef PREFILTER_HPP
#define PREFILTER_HPP

#include <string>
#include <vector>
#include <map>
#include <Eigen/Dense>

#include "controller.hpp"
#include "shared_vector.hpp"
#include "output_feedback_controller.hpp" // StateSpaceMatrices
#include "ctrl_logger.hpp"

/**
 * @brief Reference/measurement prefilter F, wired in front of a feedback
 * controller the same way a disturbance observer is wired behind one.
 *
 * Instead of handing the raw measurement y and reference r to the feedback
 * controller, both are routed through this filter first:
 *
 *      y --.                            .--> y_f --.
 *          +--> [ Prefilter F ] --------+          +--> [ feedback ctrl ] --> u
 *      r --'                            '--> r_f --'
 *
 * so the downstream controller -- which itself is unchanged and still forms
 * its own error internally -- ends up acting on the filtered error
 * r_f - y_f = F*(r - y), as required by a parallel (third-party) control
 * split where one of the parallel controllers must see a shaped error.
 *
 * F is applied to r and to y by two independent copies of the same discrete
 * state space realization (F is LTI, so F*r - F*y == F*(r - y)); keeping them
 * separate means both filtered signals retain their individual meaning for
 * the downstream controller's own logging and for any reference feedforward.
 *
 *      x[k+1] = Ad*x[k] + Bd*s[k]
 *      s_f[k] = Cd*x[k] + Dd*s[k]      for s in {y, r}
 *
 * Like OutputFeedbackController, only the leading Dd.cols() channels of the
 * measurement and reference vectors are read -- any further channels are
 * carried by those SharedVectors for other consumers and are ignored here.
 *
 * This class runs its own realtime loop; it is a Controller whose "control
 * output" is the filtered measurement, with the filtered reference written
 * alongside it in apply_control().
 */
class Prefilter : public Controller
{
public:
    /**
     * @param F_ss                      discrete state space realization of F
     * @param measurement_sv            raw measurement y (input)
     * @param output_ref_sv             raw reference r (input)
     * @param measurement_filtered_sv   filtered measurement y_f (output)
     * @param output_ref_filtered_sv    filtered reference r_f (output)
     */
    Prefilter(StateSpaceMatrices F_ss,
              SharedVector &measurement_sv,
              SharedVector &output_ref_sv,
              SharedVector &measurement_filtered_sv,
              SharedVector &output_ref_filtered_sv,
              double sampling_time_ns,
              bool enable_logging = false,
              const std::string &log_prefix = "",
              const std::map<std::string, double> &extra_metadata = {},
              LoggingMode logging_mode = LoggingMode::LineByLine,
              double log_max_duration_s = 120.0);

    virtual ~Prefilter() = default;

protected:
    // Reads both y (measurement_sv_) and r (output_ref_sv_).
    void read_measurement() override;
    bool compute_control() override;
    // Writes both y_f (control_sv_) and r_f (output_ref_filtered_sv_).
    void apply_control() override;
    void apply_zero_control() override;
    void log(int i) override;

    // Publishes the k=0 (zero-state) filter output at construction time, so a
    // downstream controller cannot sample the filtered pair before this filter
    // has run its first cycle.
    void prime_outputs();

    Eigen::MatrixXd Ad_, Bd_, Cd_, Dd_;

    size_t nx_;    // states of a single filter copy
    size_t nf_in_; // filtered input channels (Dd_.cols())
    size_t nf_;    // filtered output channels (Dd_.rows())

    SharedVector &output_ref_sv_;
    SharedVector &output_ref_filtered_sv_;

    // One filter state per filtered signal, plus a scratch copy so the state
    // update stays allocation-free on the realtime thread.
    Eigen::VectorXd xy_e_, xr_e_, x_next_e_;
    Eigen::VectorXd y_e_, r_e_, yf_e_, rf_e_;

    std::vector<double> yref_, yref_filtered_;

    // Pre-allocated logging workspace: x = [xy; xr], y = [y; r], u = [y_f; r_f].
    std::vector<double> x_log_work_, y_log_work_, u_log_work_, xref_nan_, yref_nan_;

    CtrlLogger logger_;
};

#endif // PREFILTER_HPP
