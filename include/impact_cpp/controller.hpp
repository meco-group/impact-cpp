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

    void set_saturation_limits(double lower, double upper);
    void set_saturation_limits(std::vector<double> lower, std::vector<double> upper);

    void enable() { ctrl_enabled_ = true; }
    void disable() { ctrl_enabled_ = false; }
    void set_feedforward(SharedVector &u_ff_sv);
    virtual void run_ctrl_thread(bool rt_enable = false,
                                 size_t stack_size = 0,
                                 size_t prefault_bytes = 0);
    void stop();

    // ---- Control cycle, split into phases -------------------------------
    // These three, called back to back, *are* the control cycle.
    // run_ctrl_thread() calls them on this controller's own thread; a
    // SyncLoop calls each phase across every participant in lockstep, so
    // that all controllers read their measurements together, then all
    // compute, then all write their controls.
    //
    // Subclasses customise the cycle by overriding these rather than by
    // reimplementing run_ctrl_thread() -- an override of run_ctrl_thread()
    // would work asynchronously but could not be driven by a SyncLoop.
    //
    // Deliberately prefixed: these are virtual on a widely subclassed base,
    // and plain names like compute() would silently capture an unrelated
    // same-signature member in some downstream controller.
    virtual void ctrl_sense(int k);
    virtual void ctrl_compute(int k);
    virtual void ctrl_actuate(int k);

    /// Zero the control and write it out immediately. Public so an executor
    /// can bring the plant to a safe state while shutting down.
    void zero_control() { apply_zero_control(); }

    /// Set by SyncLoop::add(). A controller driven by a loop must not also
    /// start a thread of its own.
    void set_loop_attached(bool attached) { loop_attached_ = attached; }
    bool loop_attached() const { return loop_attached_; }

protected:
    bool ctrl_enabled_;
    bool manual_mapping_enabled_;
    bool loop_attached_ = false;
    /// Return value of the last compute_control(), consumed by ctrl_actuate().
    bool compute_ok_ = true;
    std::vector<std::function<double()>> control_mapping_;

    SharedVector &measurement_sv_;
    SharedVector &control_sv_;

    size_t ny_;
    size_t nu_;
    size_t nu_cmd_;

    std::vector<double> y_;
    std::vector<double> u_;     // model control input
    std::vector<double> u_cmd_; // control input applied to hardware (can be mapped)
    std::vector<double> u_min_; // saturation limits on u_, -inf/+inf unless set
    std::vector<double> u_max_;

    SharedVector *u_ff_sv_ptr_ = nullptr;
    std::vector<double> u_ff_;

    RealtimeLoop rt_loop_;

    /// Optional pointer to a logger for cycle timing (set by subclasses).
    CycleLogger *ctrl_logger_ = nullptr;

    bool pre_thread_checks();
    /// Clamp u_ to the limits. Part of the control cycle, between the
    /// feedforward and the mapping; a no-op while the limits are infinite.
    virtual void saturate_control();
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
