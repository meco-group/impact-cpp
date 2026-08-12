#ifndef OUTPUT_FEEDBACK_CONTROLLER_FILTER_HPP
#define OUTPUT_FEEDBACK_CONTROLLER_FILTER_HPP

#include <vector>
#include <Eigen/Dense>

#include "controller.hpp"
#include "shared_vector.hpp"
#include "ctrl_logger.hpp"
#include "output_feedback_controller.hpp" // StateSpaceMatrices

/**
 * @brief SISO Output Feedback Controller realized as one or more parallel
 * Direct-Form-II-Transposed digital filters instead of the dense discrete
 * state-space form.
 *
 * At construction time, Ad is split into its structurally decoupled blocks
 * (the connected components of Ad's coupling graph: states i, j are grouped
 * together iff Ad(i,j) != 0 or Ad(j,i) != 0). Each block's transfer function
 * is derived from its own (small) Ad/Bd/Cd sub-block via the Faddeev-LeVerrier
 * algorithm -- which computes the exact characteristic/numerator polynomials
 * of a matrix directly, without ever diagonalizing it -- and converted to a
 * Direct-Form-II-Transposed coefficient array. Online, compute_control() runs
 * each block's (independent) recursion on plain double arrays/scalars -- no
 * Eigen types, no heap allocation, no complex numbers -- and sums their
 * outputs plus the shared direct feedthrough Dd.
 *
 * This two-part design (avoid diagonalization; keep each realized polynomial
 * as low-order as the system's actual structure allows) matters because a
 * single high-order Direct-Form realization is numerically fragile in two
 * different ways that a naive "state-space -> one transfer function" approach
 * runs straight into:
 *  - Computing poles/residues via eigendecomposition (V, V^-1) fails outright
 *    for a defective Ad (a repeated eigenvalue without a full eigenspace,
 *    e.g. a discretized double/triple integrator, which is a literal Jordan
 *    block) -- V becomes numerically singular. Faddeev-LeVerrier has no such
 *    requirement: it is valid for any square Ad, diagonalizable or not.
 *  - Even once the polynomial coefficients are computed exactly, a repeated
 *    or near-unit-circle pole represented as a *single* high-order polynomial
 *    is extremely sensitive (its roots move by O(eps^(1/multiplicity)) for an
 *    eps-sized coefficient perturbation): rounding alone can push a
 *    marginally-stable repeated pole (|z|==1) just outside the unit circle,
 *    making the realized filter diverge. Keeping each structurally-decoupled
 *    block's own polynomial low-order (matching that block's actual size, as
 *    found automatically above) avoids this.
 *
 * If Ad has no exploitable block structure (a single, fully-coupled system),
 * this reduces to one block containing the whole system -- still safe against
 * defective Ad, but a large fully-coupled high-order system will still carry
 * some coefficient sensitivity inherent to any single-polynomial realization.
 * For that case, OutputFeedbackController (dense state-space) remains the
 * numerically safest option.
 *
 * Only supports a scalar control law (nu == 1 && Dd.cols() == 1). The full
 * measurement vector (ny_) may still be larger than what the control law
 * consumes (Dd.cols()) -- e.g. extra channels carried along only for
 * logging -- since only the leading channel is read.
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
    // One structurally-decoupled block's Direct-Form-II-Transposed realization.
    // b holds this block's own numerator coefficients b_0..b_n; b_0 is always 0
    // (a dynamic block has no instantaneous feedthrough -- the shared Dd_ is
    // applied once, outside all blocks).
    struct Block
    {
        std::vector<double> a; // denominator coefficients a_1..a_n (monic, a_0 == 1 implicit)
        std::vector<double> b; // numerator coefficients b_0..b_n (b_0 == 0)
        std::vector<double> w; // this block's Direct-Form-II-Transposed state
    };

#if defined(__GNUC__)
    // Control loop is expected to never see NaN/Inf, so fast-math is safe here.
    __attribute__((optimize("Ofast")))
#endif
    bool
    compute_control() override;
    void log(int i) override;

    // Splits Ad into its structurally decoupled blocks and converts each to a
    // Direct-Form-II-Transposed Block via Faddeev-LeVerrier.
    void decompose_blocks(const Eigen::MatrixXd &Ad, const Eigen::MatrixXd &Bd, const Eigen::MatrixXd &Cd);

    // Converts one block's own (small) Ad/Bd/Cd sub-matrices to a Direct-Form-
    // II-Transposed Block via the Faddeev-LeVerrier algorithm; valid for any
    // square Ad_blk, diagonalizable or not.
    Block build_block(const Eigen::MatrixXd &Ad_blk, const Eigen::MatrixXd &Bd_blk,
                       const Eigen::MatrixXd &Cd_blk) const;

    size_t nx_;    // total state count, sum of all blocks' sizes
    double Dd_;    // shared scalar direct feedthrough
    std::vector<Block> blocks_;
    std::vector<double> log_state_; // pre-allocated scratch buffer for log(): concatenated block states

    // Number of measurement channels the control law actually consumes (Dd.cols()),
    // always 1 here; may be fewer than ny_ if measurement_sv carries extra
    // logging-only channels.
    size_t ny_ctrl_;
    std::vector<double> yref_buf_; // pre-allocated scalar buffer for output_ref_sv_.read_into()

    SharedVector &output_ref_sv_;

    CtrlLogger logger_;
};

#endif
