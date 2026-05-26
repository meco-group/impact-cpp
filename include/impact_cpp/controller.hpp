#ifndef CONTROLLER_HPP
#define CONTROLLER_HPP

#include <vector>
#include "realtime_loop.hpp"
#include "shared_vector.hpp"
#include "state_estimator.hpp"
#include "utils.hpp"

class Controller
{
public:
    Controller(SharedVector &measurement_sv,
               SharedVector &control_sv,
               double sampling_time_ns);
    virtual ~Controller() = default;

    const std::vector<double> u() const { return u_; }
    double dt() const { return rt_loop_.cycle_sec(); }

    void enable() { ctrl_enabled_ = true; }
    void disable() { ctrl_enabled_ = false; }
    void set_feedforward(SharedVector &u_ff_sv);
    virtual void run_ctrl_thread(bool rt_enable = false);
    void stop();

protected:
    bool ctrl_enabled_;
    SharedVector &measurement_sv_;
    SharedVector &control_sv_;

    size_t ny_;
    size_t nu_;

    std::vector<double> y_;
    std::vector<double> u_;

    SharedVector *u_ff_sv_ptr_ = nullptr;
    std::vector<double> u_ff_;

    RealtimeLoop rt_loop_;

    virtual void read_measurement();
    virtual bool compute_control() = 0;
    virtual void apply_control();
    virtual void apply_emergency_control();
    virtual void apply_zero_control();

    virtual void log(int i);
};

#endif // CONTROLLER_HPP
