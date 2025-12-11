#ifndef LTI_STATEFEEDBACK_HPP
#define LTI_STATEFEEDBACK_HPP

#include "controller.hpp"
#include "ctrl_logger.hpp"
#include "shared_vector.hpp"

class LTIStateFeedback : public Controller
{
public:
    LTIStateFeedback(
        std::vector<double> K,
        SharedVector &state_sv,
        SharedVector &control_sv,
        double sampling_time_ns,
        bool enable_logging = false);

    ~LTIStateFeedback() {};

private:
    std::vector<double> K_;
    int nx_, nu_;

    bool enable_logging_;
    CtrlLogger logger_;

    // Override virtual functions
    void read_state() override;
    void compute_control() override; // replaces control_law()
    void apply_control() override;
    void log(int i) override;
};

#endif // LTI_STATEFEEDBACK_HPP