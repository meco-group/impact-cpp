#ifndef CONTROLLER_HPP
#define CONTROLLER_HPP

#include <vector>
#include "realtime_loop.hpp"
#include "shared_vector.hpp"
#include "state_estimator.hpp"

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

    void enable(){ctrl_enabled_ = true;}
    void disable(){ctrl_enabled_ = false;} 
    void set_state_bounds(std::vector<double> x_lb, std::vector<double> x_ub);
    void check_state_bounds();
    void run_ctrl_thread(bool rt_enable = false);
    void stop();

protected:
    bool ctrl_enabled_;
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


    RealtimeLoop rt_loop_;
    EstimatorBase &state_estimator_;

    virtual void read_measurement();
    virtual void update_state_estimate();
    virtual void compute_control() = 0;
    virtual void apply_control();
    virtual void apply_emergency_control();

    virtual void log(int i);
};

#endif // CONTROLLER_HPP
