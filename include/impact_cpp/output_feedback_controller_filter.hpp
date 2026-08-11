#ifndef OUTPUT_FEEDBACK_CONTROLLER_FILTER_HPP
#define OUTPUT_FEEDBACK_CONTROLLER_FILTER_HPP

#include <vector>
#include <Eigen/Dense>

#include "controller.hpp"
#include "shared_vector.hpp"
#include "ctrl_logger.hpp"
#include "output_feedback_controller.hpp" // StateSpaceMatrices

/**
 * @brief SISO Output Feedback Controller realized as a single Direct-Form-II-
 * Transposed digital filter instead of the dense discrete state-space form.
 *
 * At construction time, Ad/Bd/Cd/Dd (from
 * x[k+1] = Ad*x[k] + Bd*(yref[k]-y[k]),  u[k] = Cd*x[k] + Dd*(yref[k]-y[k]) ,
 * with scalar y/u) are converted once to a single transfer function
 * N(z)/D(z) (via the poles of Ad and their residues) and then to
 * Direct-Form-II-Transposed coefficient arrays a_/b_. Online, compute_control()
 * only does the DF-II-T recursion on plain double arrays/scalars: no Eigen
 * types, no heap allocation, ~2*nx multiply-adds per step. This is the
 * minimal-flop realization for a SISO loop, cheaper than both the dense
 * state-space form (O(nx^2)) and a parallel modal realization (~3-4*nx
 * multiply-adds, plus Eigen overhead on tiny per-mode vectors).
 *
 * Only supports a scalar control law (nu == 1 && Dd.cols() == 1) and assumes
 * Ad is diagonalizable (true for essentially every controller obtained from
 * a state-space/transfer-function design with distinct poles). The full
 * measurement vector (ny_) may still be larger than what the control law
 * consumes (Dd.cols()) -- e.g. extra channels carried along only for
 * logging -- since only the leading channel is read.
 *
 * For a genuinely MIMO control law, or where a single high-order transfer
 * function's coefficient sensitivity is a concern, use
 * OutputFeedbackController instead.
 */
class OutputFeedbackControllerFilter : public Controller
{
public:
    OutputFeedbackControllerFilter(StateSpaceMatrices ssmatrices,
                                    SharedVector &measurement_sv,
                                    SharedVector &control_sv,
                                    SharedVector &output_ref_sv,
                                    size_t nu,
                                    double sampling_time_ns,
                                    bool enable_logging = false,
                                    const std::string &log_prefix = "",
                                    const std::map<std::string, double> &extra_metadata = {},
                                    LoggingMode logging_mode = LoggingMode::LineByLine,
                                    double log_max_duration_s = 120.0);

    virtual ~OutputFeedbackControllerFilter() = default;

protected:
#if defined(__GNUC__)
    // Control loop is expected to never see NaN/Inf, so fast-math is safe here.
    __attribute__((optimize("Ofast")))
#endif
    bool
    compute_control() override;
    void log(int i) override;

    // Converts Ad/Bd/Cd/Dd to Direct-Form-II-Transposed coefficients a_/b_.
    void decompose_transfer_function(const Eigen::MatrixXd &Ad, const Eigen::MatrixXd &Bd,
                                      const Eigen::MatrixXd &Cd, double Dd);

    size_t nx_;
    // Number of measurement channels the control law actually consumes (Dd.cols()),
    // always 1 here; may be fewer than ny_ if measurement_sv carries extra
    // logging-only channels.
    size_t ny_ctrl_;
    std::vector<double> a_; // denominator coefficients a_1..a_nx (monic, a_0 == 1 implicit)
    std::vector<double> b_; // numerator coefficients b_0..b_nx
    std::vector<double> w_; // Direct-Form-II-Transposed filter state (not in original x coordinates)
    std::vector<double> yref_buf_; // pre-allocated scalar buffer for output_ref_sv_.read_into()

    SharedVector &output_ref_sv_;

    CtrlLogger logger_;
};

#endif
