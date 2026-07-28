#ifndef Q_FILTER_DOB_HPP
#define Q_FILTER_DOB_HPP

#include <Eigen/Dense>
#include <string>

#include "disturbance_observer_base.hpp"
#include "output_feedback_controller.hpp" // StateSpaceMatrices
#include "ctrl_logger.hpp"

class QFilterDOB : public DisturbanceObserverBase
{
public:
    QFilterDOB(SharedVector &measurement_sv,
               SharedVector &u_fb_sv,
               SharedVector &u_sv,
               size_t nu,
               StateSpaceMatrices Fu_ss,
               StateSpaceMatrices Fy_ss,
               double sampling_time_ns,
               bool enable_logging = false,
               const std::string &log_prefix = "",
               LoggingMode logging_mode = LoggingMode::LineByLine,
               double log_max_duration_s = 120.0);

    virtual ~QFilterDOB() = default;

protected:
    bool compute_control() override;
    void log(int i) override;

private:
    Eigen::MatrixXd Au_, Bu_, Cu_, Du_;
    Eigen::VectorXd xu_e_;

    Eigen::MatrixXd Ay_, By_, Cy_, Dy_;
    Eigen::VectorXd xy_e_;

    std::vector<double> xu_, xy_;

    // Pre-allocated workspace (avoid per-iteration heap allocations)
    Eigen::VectorXd Fu_out_, Fy_out_, u_total_;
    std::vector<double> x_log_work_, xref_nan_, yref_nan_;

    CtrlLogger logger_;
};

#endif // Q_FILTER_DOB_HPP
