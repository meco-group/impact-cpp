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
               EstimatorBase &state_estimator,
               size_t nx,
               double sampling_time_ns);
    virtual ~Controller() = default;

    const std::vector<double> x() const { return x_; }
    const std::vector<double> u() const { return u_; }
    double dt() const { return rt_loop_.cycle_sec(); }

    void enable() { ctrl_enabled_ = true; }
    void disable() { ctrl_enabled_ = false; }
    void set_state_bounds(std::vector<double> x_lb, std::vector<double> x_ub);
    void set_deadzone(std::vector<double> x_dz_lb, std::vector<double> x_dz_ub, ConditionMode deadzone_condition_mode);
    void run_ctrl_thread(bool rt_enable = false);
    void stop();

protected:
    bool ctrl_enabled_;
    ConditionMode deadzone_condition_mode_;
    SharedVector &measurement_sv_;
    SharedVector &control_sv_;

    size_t nx_;
    size_t ny_;
    size_t nu_;

    std::vector<double> x_;
    std::vector<double> y_;
    std::vector<double> u_;

    std::vector<double> x_lb_;
    std::vector<double> x_ub_;
    std::vector<double> x_dz_lb_;
    std::vector<double> x_dz_ub_;

    RealtimeLoop rt_loop_;
    EstimatorBase &state_estimator_;

    void check_states();
    bool check_state_bounds();
    bool check_deadzone();

    virtual void read_measurement();
    virtual void update_state_estimate();
    virtual void compute_control() = 0;
    virtual void apply_control();
    virtual void apply_emergency_control();
    virtual void apply_zero_control();

    virtual void log(int i);
};

#endif // CONTROLLER_HPP
