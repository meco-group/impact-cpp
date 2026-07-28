#ifndef LTI_STATEFEEDBACK_HPP
#define LTI_STATEFEEDBACK_HPP

#include "statefeedback_controller.hpp"
#include "estimator_base.hpp"
#include "ctrl_logger.hpp"
#include "shared_vector.hpp"

class LTIStateFeedback : public StateFeedbackController
{
public:
    LTIStateFeedback(
        std::vector<double> K,
        SharedVector &measurement_sv,
        SharedVector &control_sv,
        SharedVector &state_ref_sv,
        EstimatorBase &state_estimator,
        size_t nx,
        size_t nu,
        double sampling_time_ns,
        bool enable_logging = false,
        const std::string &log_prefix = "",
        std::map<std::string, std::string> metadata = {},
        LoggingMode logging_mode = LoggingMode::LineByLine,
        double log_max_duration_s = 120.0);

    ~LTIStateFeedback() {};

protected:
    std::vector<double> K_;
    SharedVector &state_ref_sv_;

    CtrlLogger logger_;

    std::vector<double> xref_, yref_nan_; // pre-allocated log workspace

    // Override virtual functions
    bool compute_control() override;
    void log(int i) override;
};

#endif // LTI_STATEFEEDBACK_HPP