#ifndef STATEFEEDBACK_CONTROLLER_HPP
#define STATEFEEDBACK_CONTROLLER_HPP

#include <vector>
#include "controller.hpp"
#include "realtime_loop.hpp"
#include "shared_vector.hpp"
#include "state_estimator.hpp"
#include "utils.hpp"

class StateFeedbackController : public Controller
{
public:
    StateFeedbackController(SharedVector &measurement_sv,
                            SharedVector &control_sv,
                            EstimatorBase &state_estimator,
                            size_t nx,
                            size_t nu,
                            double sampling_time_ns);
    virtual ~StateFeedbackController() = default;

    const std::vector<double> x() const { return x_; }

    void allow_self_enable(bool allow = true);
    void emergency_control_on_disable(bool zeros_on_disable = true);
    void set_state_bounds(std::vector<double> x_lb, std::vector<double> x_ub);
    void set_deadzone(std::vector<double> x_dz_lb, std::vector<double> x_dz_ub, ConditionMode deadzone_condition_mode);

    // The cycle is customised through the phase hooks, not by reimplementing
    // run_ctrl_thread(): that keeps a single copy of the sequencing and lets
    // these controllers be driven by a SyncLoop as well as by their own thread.
    void ctrl_sense(int k) override;
    void ctrl_compute(int k) override;
    void ctrl_actuate(int k) override;

protected:
    ConditionMode deadzone_condition_mode_;

    size_t nx_;

    std::vector<double> x_;

    bool allow_self_enable_;
    bool emergency_control_on_disable_;
    std::vector<double> x_lb_;
    std::vector<double> x_ub_;
    std::vector<double> x_dz_lb_;
    std::vector<double> x_dz_ub_;

    EstimatorBase &state_estimator_;

    void check_states();
    bool check_state_bounds();
    bool check_deadzone();

    virtual void update_state_estimate();
};

#endif // STATEFEEDBACK_CONTROLLER_HPP