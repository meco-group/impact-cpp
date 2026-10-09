#ifndef OPEN_LOOP_CONTROLLER_HPP
#define OPEN_LOOP_CONTROLLER_HPP

#include "statefeedback_controller.hpp"
#include "estimator_base.hpp"
#include "ctrl_logger.hpp"
#include "shared_vector.hpp"
#include "open_loop_sequence.hpp"

class OpenLoopController : public StateFeedbackController
{
public:
    OpenLoopController(
        const std::vector<double> &u_sequence,
        SharedVector &measurement_sv,
        SharedVector &control_sv,
        EstimatorBase &state_estimator,
        size_t nx,
        size_t nu,
        double sampling_time_ns,
        bool enable_logging = false,
        const std::string &log_prefix = "",
        LoggingMode logging_mode = LoggingMode::LineByLine,
        double log_max_duration_s = 120.0,
        const std::string &log_directory = "");

    ~OpenLoopController() {}

private:
    OpenLoopSequence ol_seq_;
    CtrlLogger logger_;

    std::vector<double> xref_nan_, yref_nan_; // pre-allocated log workspace

    bool compute_control() override;
    void log(int i) override;
};

#endif // OPEN_LOOP_CONTROLLER_HPP
