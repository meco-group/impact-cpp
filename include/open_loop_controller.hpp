#ifndef OPEN_LOOP_CONTROLLER_HPP
#define OPEN_LOOP_CONTROLLER_HPP

#include "controller.hpp"
#include "ctrl_logger.hpp"
#include "shared_vector.hpp"
#include "open_loop_sequence.hpp"

class OpenLoopController : public Controller
{
public:
    OpenLoopController(
        const std::vector<double> &u_sequence,
        SharedVector &state_sv,
        SharedVector &control_sv,
        double sampling_time_ns,
        bool enable_logging = false);

    ~OpenLoopController() {}

private:
    OpenLoopSequence seq_;
    bool enable_logging_;
    CtrlLogger logger_;

    void read_state() override;
    void compute_control() override;
    void apply_control() override;
    void log(int i) override;
};

#endif // OPEN_LOOP_CONTROLLER_HPP
