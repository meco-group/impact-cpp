#ifndef CONTROLLER_HPP
#define CONTROLLER_HPP

#include <vector>
#include <functional>

#include "realtime_loop.hpp"
#include "shared_vector.hpp"
#include "state_estimator.hpp"
#include "utils.hpp"
#include "cycle_logger.hpp"

class Controller
{
public:
    Controller(SharedVector &measurement_sv,
               SharedVector &control_sv,
               size_t nu,
               double sampling_time_ns);
    virtual ~Controller() = default;

    const std::vector<double> u() const { return u_; }
    double dt() const { return rt_loop_.cycle_sec(); }

    void set_control_mapping(std::vector<std::function<double()>> control_mapping);

    void enable() { ctrl_enabled_ = true; }
    void disable() { ctrl_enabled_ = false; }
    void set_feedforward(SharedVector &u_ff_sv);
    virtual void run_ctrl_thread(bool rt_enable = false,
                                 size_t stack_size = 0,
                                 size_t prefault_bytes = 0);
    void stop();

protected:
    bool ctrl_enabled_;
    bool manual_mapping_enabled_;
    std::vector<std::function<double()>> control_mapping_;

    SharedVector &measurement_sv_;
    SharedVector &control_sv_;

    size_t ny_;
    size_t nu_;
    size_t nu_cmd_;

    std::vector<double> y_;
    std::vector<double> u_;     // model control input
    std::vector<double> u_cmd_; // control input applied to hardware (can be mapped)

    SharedVector *u_ff_sv_ptr_ = nullptr;
    std::vector<double> u_ff_;

    RealtimeLoop rt_loop_;

    /// Optional pointer to a logger for cycle timing (set by subclasses).
    CycleLogger *ctrl_logger_ = nullptr;

    bool pre_thread_checks();
    void map_control();

    virtual void read_measurement();
    virtual bool compute_control() = 0;
    virtual void apply_feedforward();
    virtual void apply_control();
    virtual void apply_emergency_control();
    virtual void apply_zero_control();

    virtual void log(int i);
};

#endif // CONTROLLER_HPP
