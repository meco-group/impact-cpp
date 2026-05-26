#include <gtest/gtest.h>
#include "lti_statefeedback.hpp"
#include "fullstatefeedback_estimator.hpp"
#include "shared_vector.hpp"

// Expose compute_control and give direct write access to x_
class TestLTI : public LTIStateFeedback
{
public:
    using LTIStateFeedback::LTIStateFeedback;

    bool do_compute() { return compute_control(); }
    void set_x(std::vector<double> x) { x_ = std::move(x); }
};

// -------------------------------------------------------
// SISO: ny=1 meas, nu=1 ctrl, nx=1 state
// -------------------------------------------------------
class LTITest : public ::testing::Test
{
protected:
    SharedVector meas{0.0};
    SharedVector ctrl{0.0};
    SharedVector ref{0.0};
    FullStateFeedbackEstimator est{1};
    // K = {2.0}, nx = 1
    TestLTI controller{{2.0}, meas, ctrl, ref, est, 1, 1, 1000000.0};
};

TEST_F(LTITest, ZeroError_ZeroControl)
{
    ref.write({0.0});
    controller.set_x({0.0});
    controller.do_compute();
    EXPECT_DOUBLE_EQ(controller.u()[0], 0.0);
}

TEST_F(LTITest, PositiveStateZeroRef_NegativeControl)
{
    // u = -K*(x - xref) = -2*(1 - 0) = -2
    ref.write({0.0});
    controller.set_x({1.0});
    controller.do_compute();
    EXPECT_DOUBLE_EQ(controller.u()[0], -2.0);
}

TEST_F(LTITest, NegativeStateZeroRef_PositiveControl)
{
    // u = -K*(x - xref) = -2*(-1 - 0) = 2
    ref.write({0.0});
    controller.set_x({-1.0});
    controller.do_compute();
    EXPECT_DOUBLE_EQ(controller.u()[0], 2.0);
}

TEST_F(LTITest, NonZeroRef_ControlReducedError)
{
    // u = -K*(x - xref) = -2*(3 - 5) = 4
    ref.write({5.0});
    controller.set_x({3.0});
    controller.do_compute();
    EXPECT_DOUBLE_EQ(controller.u()[0], 4.0);
}

TEST_F(LTITest, UnitGain_UnitError_UnitControl)
{
    SharedVector m{0.0}, c{0.0}, r{0.0};
    FullStateFeedbackEstimator e(1);
    TestLTI ctrl{{1.0}, m, c, r, e, 1, 1, 1000000.0};

    ctrl.set_x({1.0});
    r.write({0.0});
    ctrl.do_compute();
    EXPECT_DOUBLE_EQ(ctrl.u()[0], -1.0);
}

// -------------------------------------------------------
// MIMO: 2 states, 2 inputs
// -------------------------------------------------------
TEST(LTIStateFeedbackMultiInput, TwoByTwo)
{
    // K = [1 0; 0 1] (identity gain), nx=2, nu=2
    // u = -K*(x - xref)
    SharedVector meas{0.0, 0.0};
    SharedVector ctrl{0.0, 0.0};
    SharedVector ref{0.0, 0.0};
    FullStateFeedbackEstimator est(2);
    TestLTI controller{{1.0, 0.0, 0.0, 1.0}, meas, ctrl, ref, est, 2, 2, 1000000.0};

    controller.set_x({2.0, 3.0});
    ref.write({0.0, 0.0});
    controller.do_compute();

    EXPECT_DOUBLE_EQ(controller.u()[0], -2.0);
    EXPECT_DOUBLE_EQ(controller.u()[1], -3.0);
}
