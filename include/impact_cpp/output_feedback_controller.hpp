#ifndef OUTPUT_FEEDBACK_CONTROLLER_HPP
#define OUTPUT_FEEDBACK_CONTROLLER_HPP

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
};

#endif
