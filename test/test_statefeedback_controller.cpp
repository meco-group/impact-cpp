#include <gtest/gtest.h>
#include <limits>
#include "statefeedback_controller.hpp"
#include "fullstatefeedback_estimator.hpp"
#include "shared_vector.hpp"
#include "utils.hpp"

// Minimal concrete subclass that exposes the protected safety-check methods
class TestSFC : public StateFeedbackController
{
public:
    TestSFC(SharedVector &meas, SharedVector &ctrl, EstimatorBase &est, size_t nx, size_t nu, double dt)
        : StateFeedbackController(meas, ctrl, est, nx, nu, dt) {}

    bool is_enabled() const { return ctrl_enabled_; }

    // Expose protected methods for white-box testing
    using StateFeedbackController::check_deadzone;
    using StateFeedbackController::check_state_bounds;
    using StateFeedbackController::check_states;

protected:
    bool compute_control() override { return true; }
    void log(int) override {}
};

class SFCTest : public ::testing::Test
{
protected:
    SharedVector meas{0.0};
    SharedVector ctrl{0.0};
    FullStateFeedbackEstimator est{1};
    TestSFC controller{meas, ctrl, est, 1, 1, 1000000.0};
};

// -------------------------------------------------------
// check_state_bounds
// -------------------------------------------------------
TEST_F(SFCTest, NoBoundsSet_CheckBoundsReturnsFalse)
{
    est.set_estimate({0.0});
    EXPECT_FALSE(controller.check_state_bounds());
}

TEST_F(SFCTest, StateWithinBounds_NotViolated)
{
    controller.set_state_bounds({-10.0}, {10.0});
    est.set_estimate({5.0});
    EXPECT_FALSE(controller.check_state_bounds());
    EXPECT_TRUE(controller.is_enabled());
}

TEST_F(SFCTest, StateBelowLowerBound_Violated)
{
    controller.set_state_bounds({0.0}, {10.0});
    est.set_estimate({-1.0});
    EXPECT_TRUE(controller.check_state_bounds());
    EXPECT_FALSE(controller.is_enabled());
}

TEST_F(SFCTest, StateAboveUpperBound_Violated)
{
    controller.set_state_bounds({0.0}, {10.0});
    est.set_estimate({11.0});
    EXPECT_TRUE(controller.check_state_bounds());
    EXPECT_FALSE(controller.is_enabled());
}

TEST_F(SFCTest, StateAtExactBound_NotViolated)
{
    controller.set_state_bounds({0.0}, {10.0});
    est.set_estimate({10.0});
    EXPECT_FALSE(controller.check_state_bounds());
    EXPECT_TRUE(controller.is_enabled());
}

// -------------------------------------------------------
// check_deadzone
// -------------------------------------------------------
TEST_F(SFCTest, Deadzone_ALL_AllInsideDeadzone_Disables)
{
    controller.set_deadzone({-1.0}, {1.0}, ConditionMode::ALL);
    est.set_estimate({0.5});
    EXPECT_TRUE(controller.check_deadzone());
    EXPECT_FALSE(controller.is_enabled());
}

TEST_F(SFCTest, Deadzone_ALL_OneOutside_NotDisabled)
{
    SharedVector meas2{0.0, 0.0};
    SharedVector ctrl2{0.0, 0.0};
    FullStateFeedbackEstimator est2(2);
    TestSFC ctrl2d(meas2, ctrl2, est2, 2, 2, 1000000.0);

    ctrl2d.set_deadzone({-1.0, -1.0}, {1.0, 1.0}, ConditionMode::ALL);
    est2.set_estimate({0.5, 5.0}); // second state outside deadzone
    EXPECT_FALSE(ctrl2d.check_deadzone());
    EXPECT_TRUE(ctrl2d.is_enabled());
}

TEST_F(SFCTest, Deadzone_ANY_OneInsideDeadzone_Disables)
{
    SharedVector meas2{0.0, 0.0};
    SharedVector ctrl2{0.0, 0.0};
    FullStateFeedbackEstimator est2(2);
    TestSFC ctrl2d(meas2, ctrl2, est2, 2, 2, 1000000.0);

    ctrl2d.set_deadzone({-1.0, -1.0}, {1.0, 1.0}, ConditionMode::ANY);
    est2.set_estimate({0.5, 5.0}); // first state inside, second outside
    EXPECT_TRUE(ctrl2d.check_deadzone());
    EXPECT_FALSE(ctrl2d.is_enabled());
}

TEST_F(SFCTest, Deadzone_ANY_AllOutside_NotDisabled)
{
    controller.set_deadzone({-1.0}, {1.0}, ConditionMode::ANY);
    est.set_estimate({5.0});
    EXPECT_FALSE(controller.check_deadzone());
    EXPECT_TRUE(controller.is_enabled());
}

// -------------------------------------------------------
// check_states
// -------------------------------------------------------
TEST_F(SFCTest, CheckStates_GoodState_Enables)
{
    controller.allow_self_enable(true);
    controller.set_state_bounds({-10.0}, {10.0});
    controller.set_deadzone({-0.01}, {0.01}, ConditionMode::ALL);
    est.set_estimate({5.0}); // within bounds, outside deadzone
    controller.disable();
    controller.check_states();
    EXPECT_TRUE(controller.is_enabled());
}

TEST_F(SFCTest, CheckStates_BoundsViolation_DisablesBeforeDeadzone)
{
    controller.set_state_bounds({0.0}, {10.0});
    controller.set_deadzone({-100.0}, {100.0}, ConditionMode::ALL);
    est.set_estimate({-1.0}); // violates bounds
    controller.check_states();
    EXPECT_FALSE(controller.is_enabled());
}
