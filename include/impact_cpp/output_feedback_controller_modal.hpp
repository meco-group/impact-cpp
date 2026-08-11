#ifndef OUTPUT_FEEDBACK_CONTROLLER_MODAL_HPP
#define OUTPUT_FEEDBACK_CONTROLLER_MODAL_HPP

#include <vector>
#include <Eigen/Dense>

#include "controller.hpp"
#include "shared_vector.hpp"
#include "ctrl_logger.hpp"
#include "output_feedback_controller.hpp" // StateSpaceMatrices

/**
 * @brief Output Feedback Controller using a parallel modal realization instead
 * of the dense discrete state-space form.
 *
 * At construction time, Ad/Bd/Cd/Dd (from
 * x[k+1] = Ad*x[k] + Bd*(yref[k]-y[k]),  u[k] = Cd*x[k] + Dd*(yref[k]-y[k]) )
 * are decomposed once into independent real first-order modes (real poles)
 * and real second-order sections (complex-conjugate pole pairs), via an
 * eigendecomposition of Ad. Online, compute_control() only sums the (cheap,
 * decoupled) contributions of these modes instead of doing the dense
 * matrix-vector products, which is both cheaper and, since it avoids ever
 * forming a high-order characteristic polynomial, better conditioned as the
 * pole count grows. The per-mode updates are independent of one another, so
 * they are straightforward for the compiler to vectorize/unroll.
 *
 * This assumes Ad is diagonalizable (true for essentially every controller
 * obtained from a state-space/transfer-function design with distinct poles).
 * Defective Ad (repeated poles without a full eigenspace) is not supported.
 */
class OutputFeedbackControllerModal : public Controller
{
public:
    OutputFeedbackControllerModal(StateSpaceMatrices ssmatrices,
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

    virtual ~OutputFeedbackControllerModal() = default;

protected:
    // Real pole: z[k+1] = a*z[k] + b.e[k]; contributes c*z[k] to u.
    struct RealMode
    {
        double a = 0.0;
        Eigen::RowVectorXd b; // 1 x ny
        Eigen::VectorXd c;    // nu x 1
        size_t col = 0;       // column of this mode's state in T_/z
        double z = 0.0;
    };

    // Complex-conjugate pole pair a +/- j*w realized as a real second-order
    // section: [z1;z2][k+1] = [[a, w], [-w, a]] * [z1;z2][k] + B*e[k];
    // contributes c.col(0)*z1 + c.col(1)*z2 to u.
    struct ComplexMode
    {
        double a = 0.0, w = 0.0;
        Eigen::MatrixXd b; // 2 x ny
        Eigen::MatrixXd c; // nu x 2
        size_t col = 0;    // first of the two columns of this mode's state in T_/z
        double z1 = 0.0, z2 = 0.0;
    };

#if defined(__GNUC__)
    // Control loop is expected to never see NaN/Inf, so fast-math is safe here.
    __attribute__((optimize("Ofast")))
#endif
    bool
    compute_control() override;
    void log(int i) override;

    void decompose_modal(const Eigen::MatrixXd &Ad, const Eigen::MatrixXd &Bd, const Eigen::MatrixXd &Cd);

    Eigen::MatrixXd Dd_;
    Eigen::MatrixXd T_; // modal similarity transform (x = T_*z), kept only to reconstruct x for logging

    std::vector<RealMode> real_modes_;
    std::vector<ComplexMode> complex_modes_;

    size_t nx_;
    size_t ny_ctrl_; // number of output channels used by the control law (Dd_.cols()); may be
                      // fewer than ny_ if measurement_sv carries extra logging-only channels.
    Eigen::VectorXd y_eigen_;
    Eigen::VectorXd u_eigen_;
    Eigen::VectorXd yref_eigen_;
    Eigen::VectorXd e_eigen_;

    std::vector<double> x_; // reconstructed original-coordinate state, for logging only

    SharedVector &output_ref_sv_;

    CtrlLogger logger_;
};

#endif
