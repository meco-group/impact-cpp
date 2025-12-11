#ifndef CONTROLLER_HPP
#define CONTROLLER_HPP

#include <vector>
#include "realtime_loop.hpp"
#include "shared_vector.hpp"

class Controller
{
public:
    Controller(SharedVector &state_sv,
               SharedVector &control_sv,
               double sampling_time_ns);
    virtual ~Controller();

    const std::vector<double> x() const { return x_; }
    const std::vector<double> u() const { return u_; }
    double dt() const { return rt_loop_.cycle_sec(); }

    void run_ctrl_thread(bool rt_enable = false);
    void stop();

protected:
    SharedVector &state_sv_;
    SharedVector &control_sv_;

    std::vector<double> x_;
    std::vector<double> u_;

    RealtimeLoop rt_loop_;

    virtual void read_state() = 0;
    virtual void compute_control() = 0;
    virtual void apply_control() = 0;

    virtual void log(int i); // default no-op
};

#endif // CONTROLLER_HPP
