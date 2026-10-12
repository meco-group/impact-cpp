#ifndef OUTPUT_FEEDBACK_CONTROLLER_HPP
#define OUTPUT_FEEDBACK_CONTROLLER_HPP

#include <atomic>

#include <Eigen/Dense>

#include "controller.hpp"
#include "shared_vector.hpp"
#include "ctrl_logger.hpp"

struct StateSpaceMatrices
{
    Eigen::MatrixXd Ad;
    Eigen::MatrixXd Bd;
    Eigen::MatrixXd Cd;
    Eigen::MatrixXd Dd;
};

class OutputFeedbackController : public Controller
{
public:
    /**
     * @brief Construct a new Output Feedback Controller using Discrete State Space
     * x[k+1] = Ad*x[k] + Bd*y[k]
     * u[k]   = Cd*x[k] + Dd*y[k]
     */
    OutputFeedbackController(StateSpaceMatrices ssmatrices,
                             SharedVector &measurement_sv,
                             SharedVector &control_sv,
                             SharedVector &output_ref_sv,
                             size_t nu,
                             double sampling_time_ns,
                             bool enable_logging = false,
                             const std::string &log_prefix = "",
                             const std::map<std::string, double> &extra_metadata = {},
                             LoggingMode logging_mode = LoggingMode::LineByLine,
                             double log_max_duration_s = 120.0,
                             // Last, so the existing callers that pass
                             // logging_mode/log_max_duration_s positionally
                             // keep working.
                             const std::string &log_directory = "");

    virtual ~OutputFeedbackController() = default;

    /**
     * @brief Ask for the controller state to be cleared before the next
     *        computation: x goes back to zero, as if the controller had just
     *        been constructed.
     *
     * For when the loop is restarted around a controller that outlives the
     * restart -- a new run of an experiment, a new realization of an
     * identification, a reference change large enough that the accumulated
     * state is no longer meaningful. A controller with an integrating mode
     * (A = I, no leak) otherwise carries everything it accumulated into
     * whatever comes next, as a constant offset on the control rather than a
     * transient that decays.
     *
     * The reset is *requested* here and performed by the control thread
     * itself, at the top of its next computation. That keeps a single writer
     * of the state: a controller running its own thread holds x there, and
     * clearing it from the caller's thread would be a plain data race. So this
     * is safe to call from any thread, and takes effect within one sampling
     * period -- or, under a SyncLoop, in the compute phase of the tick it was
     * requested in, provided the requester runs before the controller.
     */
    void request_reset() { reset_requested_.store(true, std::memory_order_release); }

protected:
    bool compute_control() override;
    void log(int i) override;

    Eigen::MatrixXd Ad_, Bd_, Cd_, Dd_;

    size_t nx_;
    // Number of measurement channels the control law actually consumes (Dd_.cols()),
    // which may be fewer than the full measurement vector size (ny_) when extra
    // channels are only carried along for logging.
    size_t ny_ctrl_;
    std::vector<double> x_;
    Eigen::VectorXd x_eigen_;
    Eigen::VectorXd y_eigen_;
    Eigen::VectorXd u_eigen_;
    Eigen::VectorXd yref_eigen_;

    SharedVector &output_ref_sv_;

    std::vector<double> yref_work_, xref_nan_; // pre-allocated log/compute workspace

    CtrlLogger logger_;

private:
    std::atomic<bool> reset_requested_{false};
};

#endif
