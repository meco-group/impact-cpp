// The control cycle used to live inside run_ctrl_thread() -- once in
// Controller, and a second, slightly different copy in
// StateFeedbackController. It is now expressed as the three phase hooks
// (ctrl_sense / ctrl_compute / ctrl_actuate) that both the controller's own
// thread and a SyncLoop drive.
//
// These tests pin down the sequence, because the phase split is only safe if
// calling the three in a row behaves exactly as the old loop bodies did --
// including the deliberate difference between the two: the base class ignores
// a failed compute_control() (OnnxNnController and TorchNnController rely on
// that), while StateFeedbackController falls back to emergency control.

#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <string>
#include <vector>

#include "controller.hpp"
#include "fullstatefeedback_estimator.hpp"
#include "shared_vector.hpp"
#include "statefeedback_controller.hpp"

namespace
{

/// Base-class controller whose compute_control() can be made to fail.
class ProbeController : public Controller
{
public:
    ProbeController(SharedVector &meas, SharedVector &ctrl, double dt, std::vector<std::string> &trace)
        : Controller(meas, ctrl, 1, dt), trace_(trace) {}

    bool succeed = true;
    double control_value = 7.0;

    void cycle(int k)
    {
        ctrl_sense(k);
        ctrl_compute(k);
        ctrl_actuate(k);
    }

protected:
    void read_measurement() override
    {
        trace_.push_back("read_measurement");
        Controller::read_measurement();
    }
    bool compute_control() override
    {
        trace_.push_back("compute_control");
        u_[0] = control_value;
        return succeed;
    }
    void apply_control() override
    {
        trace_.push_back("apply_control");
        Controller::apply_control();
    }
    void apply_emergency_control() override
    {
        trace_.push_back("apply_emergency_control");
        Controller::apply_emergency_control();
    }
    void log(int) override { trace_.push_back("log"); }

private:
    std::vector<std::string> &trace_;
};

/// State-feedback controller with the same instrumentation.
class ProbeSFC : public StateFeedbackController
{
public:
    ProbeSFC(SharedVector &meas, SharedVector &ctrl, EstimatorBase &est, double dt,
             std::vector<std::string> &trace)
        : StateFeedbackController(meas, ctrl, est, 1, 1, dt), trace_(trace) {}

    bool succeed = true;
    double control_value = 7.0;
    bool is_enabled() const { return ctrl_enabled_; }

    void cycle(int k)
    {
        ctrl_sense(k);
        ctrl_compute(k);
        ctrl_actuate(k);
    }

protected:
    void read_measurement() override
    {
        trace_.push_back("read_measurement");
        StateFeedbackController::read_measurement();
    }
    void update_state_estimate() override
    {
        trace_.push_back("update_state_estimate");
        StateFeedbackController::update_state_estimate();
    }
    bool compute_control() override
    {
        trace_.push_back("compute_control");
        u_[0] = control_value;
        return succeed;
    }
    void apply_control() override
    {
        trace_.push_back("apply_control");
        StateFeedbackController::apply_control();
    }
    void apply_emergency_control() override
    {
        trace_.push_back("apply_emergency_control");
        StateFeedbackController::apply_emergency_control();
    }
    void log(int) override { trace_.push_back("log"); }

private:
    std::vector<std::string> &trace_;
};

} // namespace

// ---------------------------------------------------------------------
// Base Controller
// ---------------------------------------------------------------------

TEST(ControllerPhases, BaseCycleOrderMatchesTheOldLoopBody)
{
    std::vector<std::string> trace;
    SharedVector meas{0.0}, ctrl{0.0};
    ProbeController c(meas, ctrl, 1e6, trace);

    c.cycle(0);

    const std::vector<std::string> expected{"read_measurement", "compute_control", "apply_control", "log"};
    EXPECT_EQ(trace, expected);
    EXPECT_DOUBLE_EQ(ctrl.read()[0], 7.0);
}

// The compatibility guarantee: OnnxNnController and TorchNnController return
// false on a failed inference, and the base loop has always applied the
// (zeroed-plus-feedforward) control anyway. The phase split must not quietly
// turn that into an emergency stop.
TEST(ControllerPhases, BaseCycleStillIgnoresAFailedComputeControl)
{
    std::vector<std::string> trace;
    SharedVector meas{0.0}, ctrl{0.0};
    ProbeController c(meas, ctrl, 1e6, trace);
    c.succeed = false;

    c.cycle(0);

    const std::vector<std::string> expected{"read_measurement", "compute_control", "apply_control", "log"};
    EXPECT_EQ(trace, expected);
    EXPECT_DOUBLE_EQ(ctrl.read()[0], 7.0);
}

TEST(ControllerPhases, DisabledControllerOnlySensesAndLogs)
{
    std::vector<std::string> trace;
    SharedVector meas{0.0}, ctrl{0.0};
    ProbeController c(meas, ctrl, 1e6, trace);
    c.disable();

    c.cycle(0);

    const std::vector<std::string> expected{"read_measurement", "log"};
    EXPECT_EQ(trace, expected);
    EXPECT_DOUBLE_EQ(ctrl.read()[0], 0.0);
}

// ---------------------------------------------------------------------
// StateFeedbackController
// ---------------------------------------------------------------------

TEST(ControllerPhases, StateFeedbackCycleEstimatesBeforeComputing)
{
    std::vector<std::string> trace;
    SharedVector meas{0.0}, ctrl{0.0};
    FullStateFeedbackEstimator est{1};
    ProbeSFC c(meas, ctrl, est, 1e6, trace);

    c.cycle(0);

    const std::vector<std::string> expected{
        "read_measurement", "update_state_estimate", "compute_control", "apply_control", "log"};
    EXPECT_EQ(trace, expected);
    EXPECT_DOUBLE_EQ(ctrl.read()[0], 7.0);
}

TEST(ControllerPhases, StateFeedbackFallsBackToEmergencyControlOnFailure)
{
    std::vector<std::string> trace;
    SharedVector meas{0.0}, ctrl{0.0};
    FullStateFeedbackEstimator est{1};
    ProbeSFC c(meas, ctrl, est, 1e6, trace);
    c.succeed = false;

    c.cycle(0);

    // apply_emergency_control() reaches the bus through apply_zero_control()
    // -> apply_control(), so the nested call shows up in the trace too.
    const std::vector<std::string> expected{
        "read_measurement", "update_state_estimate", "compute_control",
        "apply_emergency_control", "apply_control", "log"};
    EXPECT_EQ(trace, expected);
    EXPECT_DOUBLE_EQ(ctrl.read()[0], 0.0); // emergency control zeroes the output
}

// check_states() runs in the sense phase and may disable the controller, which
// must suppress the compute and actuate phases of the very same tick.
TEST(ControllerPhases, DeadzoneEntryInSensePhaseSuppressesTheRestOfTheTick)
{
    std::vector<std::string> trace;
    SharedVector meas{0.0}, ctrl{0.0};
    FullStateFeedbackEstimator est{1};
    ProbeSFC c(meas, ctrl, est, 1e6, trace);
    c.set_deadzone({-1.0}, {1.0}, ConditionMode::ALL); // estimate starts at 0 -> inside

    c.cycle(0);

    EXPECT_FALSE(c.is_enabled());
    const std::vector<std::string> expected{"read_measurement", "update_state_estimate", "log"};
    EXPECT_EQ(trace, expected);
}

// Saturation sits in the compute phase, between the feedforward and the
// control mapping, and is a no-op until limits are given. These pin down both
// halves of that: what a controller that was never told about limits does, and
// what the limits do to the value that reaches the bus.
TEST(ControllerPhases, ControlIsUnsaturatedByDefault)
{
    std::vector<std::string> trace;
    SharedVector meas{0.0}, ctrl{0.0};
    ProbeController c(meas, ctrl, 1e6, trace);
    c.control_value = 1e9;

    c.cycle(0);

    EXPECT_DOUBLE_EQ(ctrl.read()[0], 1e9);
}

TEST(ControllerPhases, SaturationLimitsClampWhatReachesTheBus)
{
    std::vector<std::string> trace;
    SharedVector meas{0.0}, ctrl{0.0};
    ProbeController c(meas, ctrl, 1e6, trace);
    c.set_saturation_limits(-2.5, 2.5);

    c.control_value = 7.0;
    c.cycle(0);
    EXPECT_DOUBLE_EQ(ctrl.read()[0], 2.5);

    c.control_value = -7.0;
    c.cycle(1);
    EXPECT_DOUBLE_EQ(ctrl.read()[0], -2.5);

    // Inside the limits nothing is touched.
    c.control_value = 1.25;
    c.cycle(2);
    EXPECT_DOUBLE_EQ(ctrl.read()[0], 1.25);
}

// A NaN is not an out-of-range value, and clamping cannot order it. It is left
// alone deliberately: saturation would hide a controller that has diverged.
TEST(ControllerPhases, SaturationLeavesNaNAlone)
{
    std::vector<std::string> trace;
    SharedVector meas{0.0}, ctrl{0.0};
    ProbeController c(meas, ctrl, 1e6, trace);
    c.set_saturation_limits(-2.5, 2.5);

    c.control_value = std::numeric_limits<double>::quiet_NaN();
    c.cycle(0);

    EXPECT_TRUE(std::isnan(ctrl.read()[0]));
}
