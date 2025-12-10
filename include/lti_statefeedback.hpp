#ifndef LTI_STATEFEEDBACK_HPP
#define LTI_STATEFEEDBACK_HPP

#include <vector>
#include <casadi/casadi.hpp>

#include "realtime_loop.hpp"
#include "shared_vector.hpp"
#include "ctrl_logger.hpp"

class LTIStateFeedback
{
public:
    LTIStateFeedback(
        std::vector<double> K,
        SharedVector &state_sv,
        SharedVector &control_sv,
        double sampling_time_ns,
        bool enable_logging = false);
    ~LTIStateFeedback();
    const std::vector<double> x() const;
    const std::vector<double> u() const;
    const double dt() const;

    void run_ctrl_thread(bool rt_enable = false);
    void stop();

private:
    SharedVector &state_sv_;
    SharedVector &control_sv_;

    std::vector<double> K_; // flattened row-major (nu x nx)
    std::vector<double> x_;
    std::vector<double> u_;
    int nx_, nu_;

    RealtimeLoop rt_loop_;
    bool enable_logging_;
    CtrlLogger logger_;

    void read_state();
    void control_law();
    void apply_control();
};

#endif // LTI_STATEFEEDBACK_HPP